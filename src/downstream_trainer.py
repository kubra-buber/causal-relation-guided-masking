"""Reusable downstream trainer, deterministic length-grouped sampler, evaluation, and error analysis.

Supports both Mode A (Frozen encoder MLP probe with verified mention-embedding caching)
and Mode B (End-to-end fine-tuning with exact pair-count-aware gradient accumulation).
Reusable unchanged across M0, M1, M2, M3, and M4 by specifying ``encoder_checkpoint``.
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup

from src.dataset import ParsedDocument
from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import DownstreamCausalityDataset, GoldEventPair
from src.downstream_model import EventCausalityClassifier
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    evaluate_event_level_predictions,
    evaluate_mention_level_predictions,
    select_best_threshold_on_dev,
)


def set_all_seeds(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch CPU/CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def query_gpu_telemetry() -> Dict[str, Optional[float]]:
    """Query current GPU utilization, temperature, power draw, and memory via nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_utilization_pct": float(parts[0]),
            "gpu_temperature_c": float(parts[1]),
            "gpu_power_draw_w": float(parts[2]),
            "gpu_memory_used_mb": float(parts[3]),
            "gpu_memory_total_mb": float(parts[4]),
        }
    except Exception:
        return {
            "gpu_utilization_pct": None,
            "gpu_temperature_c": None,
            "gpu_power_draw_w": None,
            "gpu_memory_used_mb": None,
            "gpu_memory_total_mb": None,
        }


class LengthGroupedBatchSampler(Sampler[List[int]]):
    """Deterministic megabatch length-grouped sampler identical across M0-M4 for paired seeds.

    Depends ONLY on ``(seed, epoch, seq_lengths)`` — never on labels or masking method.
    Reduces padding waste while maintaining stochastic batch order across epochs.
    """

    def __init__(
        self,
        seq_lengths: Sequence[int],
        batch_size: int,
        seed: int = 42,
        pool_multiplier: int = 32,
    ) -> None:
        self.seq_lengths = [int(x) for x in seq_lengths]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.pool_multiplier = int(pool_multiplier)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        n = len(self.seq_lengths)
        rng = random.Random(self.seed * 100003 + self.epoch * 9973 + 17)
        indices = list(range(n))
        rng.shuffle(indices)

        pool_size = max(self.batch_size, self.batch_size * self.pool_multiplier)
        batches: List[List[int]] = []
        for start in range(0, n, pool_size):
            pool = indices[start : start + pool_size]
            # Sort descending by sequence length inside each megabatch
            pool.sort(key=lambda idx: (-self.seq_lengths[idx], idx))
            for b_start in range(0, len(pool), self.batch_size):
                batches.append(pool[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        return math.ceil(len(self.seq_lengths) / self.batch_size)


class SeededShuffleBatchSampler(Sampler[List[int]]):
    """Deterministic ungrouped random batch sampler (for profiling comparison vs length-grouped)."""

    def __init__(self, num_items: int, batch_size: int, seed: int = 42) -> None:
        self.num_items = int(num_items)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed * 100003 + self.epoch * 9973 + 17)
        indices = list(range(self.num_items))
        rng.shuffle(indices)
        for start in range(0, self.num_items, self.batch_size):
            yield indices[start : start + self.batch_size]

    def __len__(self) -> int:
        return math.ceil(self.num_items / self.batch_size)


@dataclass
class DownstreamTrainConfig:
    """Complete reproducible configuration for downstream training (reusable across M0-M4)."""

    condition_name: str = "M0"
    encoder_checkpoint: str = "distilroberta-base"
    mode: str = "finetune"  # "frozen" or "finetune"
    seed: int = 42
    mlp_hidden_size: int = 256
    mlp_dropout: float = 0.1
    pair_representation: str = "concat"
    pair_chunk_size: int = 2048
    pair_head_grad_checkpoint: bool = False
    encoder_gradient_checkpointing: bool = False
    microbatch_size: int = 4
    grad_accum_steps: int = 4
    eval_batch_size: int = 8
    use_length_grouped_batching: bool = True
    lr_encoder: float = 2e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    scheduler: str = "linear"  # "linear" or "cosine"
    max_grad_norm: float = 1.0
    pos_weight: float = 10.0
    fp16: bool = True
    epochs: int = 5
    early_stopping_patience: int = 2
    eval_every_n_epochs: int = 1
    aggregation: str = "mean_logit"
    default_threshold: float = 0.50


def build_optimizer_and_scheduler(
    model: EventCausalityClassifier,
    cfg: DownstreamTrainConfig,
    total_optimizer_steps: int,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Create AdamW optimizer (differential LRs for encoder vs MLP head) and warmup scheduler."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    param_groups = []

    if not cfg.mode == "frozen":
        enc_decay = [
            p for n, p in model.encoder.named_parameters()
            if p.requires_grad and not any(nd in n for nd in no_decay)
        ]
        enc_nodecay = [
            p for n, p in model.encoder.named_parameters()
            if p.requires_grad and any(nd in n for nd in no_decay)
        ]
        if enc_decay:
            param_groups.append({"params": enc_decay, "lr": cfg.lr_encoder, "weight_decay": cfg.weight_decay})
        if enc_nodecay:
            param_groups.append({"params": enc_nodecay, "lr": cfg.lr_encoder, "weight_decay": 0.0})

    head_decay = [
        p for n, p in model.pair_head.named_parameters()
        if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    head_nodecay = [
        p for n, p in model.pair_head.named_parameters()
        if p.requires_grad and any(nd in n for nd in no_decay)
    ]
    if head_decay:
        param_groups.append({"params": head_decay, "lr": cfg.lr_head, "weight_decay": cfg.weight_decay})
    if head_nodecay:
        param_groups.append({"params": head_nodecay, "lr": cfg.lr_head, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    warmup_steps = int(round(total_optimizer_steps * cfg.warmup_ratio))
    if cfg.scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, total_optimizer_steps))
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, max(1, total_optimizer_steps))
    return optimizer, scheduler


def _batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    return {
        k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
    }


@torch.no_grad()
def predict_on_dataset(
    model: EventCausalityClassifier,
    dataset: DownstreamCausalityDataset,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 8,
    fp16: bool = True,
) -> Tuple[List[MentionPairPrediction], float]:
    """Run inference over a DownstreamCausalityDataset and return MentionPairPredictions + runtime."""
    model.eval()
    collator = DownstreamCausalityCollator(
        pad_token_id=pad_token_id,
        include_labels=dataset.include_labels,
        record_metadata=True,
        return_metadata=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    use_amp = bool(fp16 and device.type == "cuda")
    preds: List[MentionPairPrediction] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for raw_batch in loader:
        meta = collator.last_batch_metadata
        assert meta is not None
        batch = _batch_to_device(raw_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                mention_spans=batch["mention_spans"],
                mention_mask=batch["mention_mask"],
                pair_src_idx=batch["pair_src_idx"],
                pair_tgt_idx=batch["pair_tgt_idx"],
                pair_mask=batch["pair_mask"],
                pair_labels=None,
            )
        if out["num_valid_pairs"] == 0:
            continue
        logits_cpu = out["valid_logits"].float().cpu().tolist()
        b_idx_cpu = out["batch_indices"].cpu().tolist()
        p_idx_cpu = out["pair_slot_indices"].cpu().tolist()
        labels_cpu = (
            raw_batch["pair_labels"].tolist() if "pair_labels" in raw_batch else None
        )

        for lg, bi, pi in zip(logits_cpu, b_idx_cpu, p_idx_cpu):
            preds.append(
                MentionPairPrediction(
                    doc_id=meta.doc_ids[bi],
                    src_event_id=meta.pair_src_event_ids[bi][pi],
                    tgt_event_id=meta.pair_tgt_event_ids[bi][pi],
                    logit=float(lg),
                    pair_id=meta.pair_ids[bi][pi],
                    gold_label=int(labels_cpu[bi][pi]) if labels_cpu is not None else None,
                )
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return preds, elapsed


@dataclass
class CachedWindowMentions:
    """Cached contextual mention embeddings for one window (Mode A frozen encoder probe)."""

    window_id: str
    doc_id: str
    mention_repr: torch.Tensor  # (M, H) float32 on CPU
    pair_src_idx: torch.Tensor  # (P,) long
    pair_tgt_idx: torch.Tensor  # (P,) long
    pair_labels: Optional[torch.Tensor]  # (P,) long
    pair_ids: List[str]
    pair_src_event_ids: List[str]
    pair_tgt_event_ids: List[str]


@torch.no_grad()
def build_frozen_mention_cache(
    model: EventCausalityClassifier,
    dataset: DownstreamCausalityDataset,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 16,
    fp16: bool = True,
) -> Tuple[List[CachedWindowMentions], float]:
    """Encode every window ONCE with frozen DistilRoBERTa in eval() mode and cache pooled mentions."""
    model.eval()
    collator = DownstreamCausalityCollator(
        pad_token_id=pad_token_id,
        include_labels=dataset.include_labels,
        record_metadata=True,
        return_metadata=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    use_amp = bool(fp16 and device.type == "cuda")

    cache: List[CachedWindowMentions] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for raw_batch in loader:
        meta = collator.last_batch_metadata
        assert meta is not None
        batch = _batch_to_device(raw_batch, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            m_repr = model.encode_and_pool(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                mention_spans=batch["mention_spans"],
                mention_mask=batch["mention_mask"],
            )
        m_repr_cpu = m_repr.float().cpu()
        for bi in range(len(meta.window_ids)):
            nm = meta.num_mentions[bi]
            npairs = meta.num_pairs[bi]
            lbls = (
                raw_batch["pair_labels"][bi, :npairs].clone()
                if "pair_labels" in raw_batch
                else None
            )
            cache.append(
                CachedWindowMentions(
                    window_id=meta.window_ids[bi],
                    doc_id=meta.doc_ids[bi],
                    mention_repr=m_repr_cpu[bi, :nm].clone(),
                    pair_src_idx=raw_batch["pair_src_idx"][bi, :npairs].clone(),
                    pair_tgt_idx=raw_batch["pair_tgt_idx"][bi, :npairs].clone(),
                    pair_labels=lbls,
                    pair_ids=meta.pair_ids[bi],
                    pair_src_event_ids=meta.pair_src_event_ids[bi],
                    pair_tgt_event_ids=meta.pair_tgt_event_ids[bi],
                )
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    return cache, time.perf_counter() - t0


@torch.no_grad()
def predict_from_mention_cache(
    model: EventCausalityClassifier,
    cache: Sequence[CachedWindowMentions],
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[List[MentionPairPrediction], float]:
    """Score cached frozen mention embeddings through the MLP head cleanly."""
    model.eval()
    preds: List[MentionPairPrediction] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in range(0, len(cache), batch_size):
        chunk = cache[start : start + batch_size]
        h_srcs: List[torch.Tensor] = []
        h_tgts: List[torch.Tensor] = []
        flat_meta: List[Tuple[str, str, str, str, Optional[int]]] = []
        for item in chunk:
            if item.pair_src_idx.numel() == 0:
                continue
            h_srcs.append(item.mention_repr[item.pair_src_idx])
            h_tgts.append(item.mention_repr[item.pair_tgt_idx])
            lbl_list = item.pair_labels.tolist() if item.pair_labels is not None else [None] * len(item.pair_ids)
            for pid, se, te, y in zip(item.pair_ids, item.pair_src_event_ids, item.pair_tgt_event_ids, lbl_list):
                flat_meta.append((item.doc_id, se, te, pid, y))
        if not h_srcs:
            continue
        hs = torch.cat(h_srcs, dim=0).to(device)
        ht = torch.cat(h_tgts, dim=0).to(device)
        logits = model.score_flat_pairs(hs, ht).float().cpu().tolist()
        for lg, (did, se, te, pid, y) in zip(logits, flat_meta):
            preds.append(
                MentionPairPrediction(
                    doc_id=did,
                    src_event_id=se,
                    tgt_event_id=te,
                    logit=float(lg),
                    pair_id=pid,
                    gold_label=y,
                )
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    return preds, time.perf_counter() - t0


def train_frozen_probe_cached(
    train_cache: Sequence[CachedWindowMentions],
    dev_cache: Sequence[CachedWindowMentions],
    dev_gold_pairs: Sequence[GoldEventPair],
    cfg: DownstreamTrainConfig,
    device: torch.device,
    checkpoint_dir: Optional[Path] = None,
) -> Dict:
    """Train Mode A frozen-encoder MLP probe over verified cached contextual mentions."""
    assert cfg.mode == "frozen"
    set_all_seeds(cfg.seed)

    model = EventCausalityClassifier(
        encoder_checkpoint=cfg.encoder_checkpoint,
        mlp_hidden_size=cfg.mlp_hidden_size,
        mlp_dropout=cfg.mlp_dropout,
        freeze_encoder=True,
        pair_chunk_size=cfg.pair_chunk_size,
        pair_head_grad_checkpoint=False,
        pair_representation=cfg.pair_representation,
    ).to(device)

    steps_per_epoch = math.ceil(len(train_cache) / cfg.microbatch_size)
    total_steps = steps_per_epoch * cfg.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, total_steps)
    pw_tensor = torch.tensor([float(cfg.pos_weight)], device=device, dtype=torch.float32)

    history: List[Dict] = []
    best_dev_f1 = -1.0
    best_epoch = 0
    best_threshold = cfg.default_threshold
    best_dev_preds: List[MentionPairPrediction] = []
    best_eval_default: Dict = {}
    best_eval_tuned: Dict = {}
    no_improve = 0

    t_train0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        rng = random.Random(cfg.seed * 100003 + epoch * 9973)
        order = list(range(len(train_cache)))
        rng.shuffle(order)

        total_loss_sum = 0.0
        total_pairs = 0
        opt_steps_done = 0

        for start in range(0, len(order), cfg.microbatch_size):
            idxs = order[start : start + cfg.microbatch_size]
            h_srcs, h_tgts, ys = [], [], []
            for idx in idxs:
                item = train_cache[idx]
                if item.pair_src_idx.numel() == 0:
                    continue
                h_srcs.append(item.mention_repr[item.pair_src_idx])
                h_tgts.append(item.mention_repr[item.pair_tgt_idx])
                assert item.pair_labels is not None
                ys.append(item.pair_labels)
            if not h_srcs:
                continue

            hs = torch.cat(h_srcs, dim=0).to(device)
            ht = torch.cat(h_tgts, dim=0).to(device)
            y_t = torch.cat(ys, dim=0).to(device).float()

            optimizer.zero_grad(set_to_none=True)
            logits = model.score_flat_pairs(hs, ht).float()
            loss_sum = F.binary_cross_entropy_with_logits(
                logits, y_t, pos_weight=pw_tensor, reduction="sum"
            )
            loss = loss_sum / float(y_t.numel())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in frozen probe epoch {epoch}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.pair_head.parameters(), cfg.max_grad_norm)
            optimizer.step()
            scheduler.step()
            opt_steps_done += 1

            total_loss_sum += float(loss_sum.item())
            total_pairs += int(y_t.numel())

        train_loss = total_loss_sum / max(1, total_pairs)
        dev_preds, eval_sec = predict_from_mention_cache(model, dev_cache, device=device)
        eval_def = evaluate_event_level_predictions(
            dev_preds, dev_gold_pairs, threshold=cfg.default_threshold, aggregation=cfg.aggregation
        )
        thr_sel = select_best_threshold_on_dev(
            dev_preds, dev_gold_pairs, split_name="internal_dev", aggregation=cfg.aggregation
        )
        eval_tuned = evaluate_event_level_predictions(
            dev_preds, dev_gold_pairs, threshold=thr_sel["best_threshold"], aggregation=cfg.aggregation
        )
        ep_sec = time.perf_counter() - ep_t0

        sel_f1 = eval_tuned["end_to_end"]["f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_pairs": total_pairs,
                "optimizer_steps": opt_steps_done,
                "dev_e2e_f1_thr05": eval_def["end_to_end"]["f1"],
                "dev_e2e_prec_thr05": eval_def["end_to_end"]["precision"],
                "dev_e2e_rec_thr05": eval_def["end_to_end"]["recall"],
                "dev_e2e_ap": eval_def["end_to_end"]["pr_auc_ap"],
                "dev_best_threshold": thr_sel["best_threshold"],
                "dev_e2e_f1_tuned": sel_f1,
                "dev_e2e_prec_tuned": eval_tuned["end_to_end"]["precision"],
                "dev_e2e_rec_tuned": eval_tuned["end_to_end"]["recall"],
                "dev_cand_f1_tuned": eval_tuned["candidate_restricted"]["f1"],
                "epoch_seconds": round(ep_sec, 3),
                "eval_seconds": round(eval_sec, 3),
            }
        )

        if sel_f1 > best_dev_f1 + 1e-6:
            best_dev_f1 = sel_f1
            best_epoch = epoch
            best_threshold = thr_sel["best_threshold"]
            best_dev_preds = dev_preds
            best_eval_default = eval_def
            best_eval_tuned = eval_tuned
            no_improve = 0
            if checkpoint_dir is not None:
                model.save_checkpoint(
                    checkpoint_dir,
                    extra_metadata={
                        "train_config": asdict(cfg),
                        "best_epoch": best_epoch,
                        "best_threshold": best_threshold,
                        "best_dev_e2e_f1_tuned": best_dev_f1,
                    },
                )
        else:
            no_improve += 1
            if no_improve >= cfg.early_stopping_patience:
                break

    total_sec = time.perf_counter() - t_train0
    return {
        "model": model,
        "config": asdict(cfg),
        "history": history,
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "best_dev_e2e_f1_tuned": best_dev_f1,
        "best_eval_default": best_eval_default,
        "best_eval_tuned": best_eval_tuned,
        "best_dev_mention_eval_default": evaluate_mention_level_predictions(best_dev_preds, threshold=cfg.default_threshold),
        "best_dev_mention_eval_tuned": evaluate_mention_level_predictions(best_dev_preds, threshold=best_threshold),
        "best_dev_predictions": best_dev_preds,
        "total_train_seconds": round(total_sec, 3),
    }


def train_end_to_end(
    train_dataset: DownstreamCausalityDataset,
    dev_dataset: DownstreamCausalityDataset,
    dev_gold_pairs: Sequence[GoldEventPair],
    pad_token_id: int,
    cfg: DownstreamTrainConfig,
    device: torch.device,
    checkpoint_dir: Optional[Path] = None,
) -> Dict:
    """Train Mode B end-to-end DistilRoBERTa + pair MLP with exact pair-weighted grad accumulation."""
    assert cfg.mode == "finetune"
    set_all_seeds(cfg.seed)

    model = EventCausalityClassifier(
        encoder_checkpoint=cfg.encoder_checkpoint,
        mlp_hidden_size=cfg.mlp_hidden_size,
        mlp_dropout=cfg.mlp_dropout,
        freeze_encoder=False,
        pair_chunk_size=cfg.pair_chunk_size,
        pair_head_grad_checkpoint=cfg.pair_head_grad_checkpoint,
        encoder_gradient_checkpointing=cfg.encoder_gradient_checkpointing,
        pair_representation=cfg.pair_representation,
    ).to(device)

    collator = DownstreamCausalityCollator(
        pad_token_id=pad_token_id,
        include_labels=True,
        record_metadata=False,
        return_metadata=False,
    )
    seq_lengths = [len(item["input_ids"]) for item in train_dataset.items]
    if cfg.use_length_grouped_batching:
        sampler: Sampler[List[int]] = LengthGroupedBatchSampler(
            seq_lengths=seq_lengths,
            batch_size=cfg.microbatch_size,
            seed=cfg.seed,
        )
    else:
        sampler = SeededShuffleBatchSampler(
            num_items=len(train_dataset),
            batch_size=cfg.microbatch_size,
            seed=cfg.seed,
        )

    num_microbatches_per_epoch = len(sampler)
    opt_steps_per_epoch = math.ceil(num_microbatches_per_epoch / cfg.grad_accum_steps)
    total_opt_steps = opt_steps_per_epoch * cfg.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, total_opt_steps)

    use_amp = bool(cfg.fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history: List[Dict] = []
    best_dev_f1 = -1.0
    best_epoch = 0
    best_threshold = cfg.default_threshold
    best_dev_preds: List[MentionPairPrediction] = []
    best_eval_default: Dict = {}
    best_eval_tuned: Dict = {}
    no_improve = 0
    nonfinite_skips = 0

    t_train0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        loader = DataLoader(train_dataset, batch_sampler=sampler, collate_fn=collator)

        model.train()
        ep_t0 = time.perf_counter()
        total_loss_sum = 0.0
        total_pairs = 0
        opt_steps_done = 0

        # Consume loader in accumulation groups so V_total across the group is exact!
        accum_group: List[Dict[str, object]] = []

        def _run_accum_group(group: List[Dict[str, object]]) -> None:
            nonlocal total_loss_sum, total_pairs, opt_steps_done, nonfinite_skips
            v_total = sum(int(mb["pair_mask"].sum().item()) for mb in group)
            if v_total <= 0:
                return
            optimizer.zero_grad(set_to_none=True)
            for raw_mb in group:
                v_m = int(raw_mb["pair_mask"].sum().item())
                if v_m <= 0:
                    continue
                mb = _batch_to_device(raw_mb, device)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    out = model(
                        input_ids=mb["input_ids"],
                        attention_mask=mb["attention_mask"],
                        mention_spans=mb["mention_spans"],
                        mention_mask=mb["mention_mask"],
                        pair_src_idx=mb["pair_src_idx"],
                        pair_tgt_idx=mb["pair_tgt_idx"],
                        pair_mask=mb["pair_mask"],
                        pair_labels=mb["pair_labels"],
                        pos_weight=cfg.pos_weight,
                    )
                loss_sum = out["loss_sum"]
                assert loss_sum is not None
                # Exact pair-weighted gradient accumulation: scale sum by 1 / V_total
                scaled_loss = loss_sum / float(v_total)
                if not torch.isfinite(scaled_loss):
                    nonfinite_skips += 1
                    optimizer.zero_grad(set_to_none=True)
                    return
                scaler.scale(scaled_loss).backward()
                total_loss_sum += float(loss_sum.item())
                total_pairs += v_m

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= prev_scale:
                scheduler.step()
            opt_steps_done += 1

        for mb in loader:
            accum_group.append(mb)
            if len(accum_group) == cfg.grad_accum_steps:
                _run_accum_group(accum_group)
                accum_group = []
        if accum_group:
            _run_accum_group(accum_group)

        if device.type == "cuda":
            torch.cuda.synchronize()
        train_ep_sec = time.perf_counter() - ep_t0
        train_loss = total_loss_sum / max(1, total_pairs)

        eval_freq = max(1, int(cfg.eval_every_n_epochs))
        should_eval = (epoch % eval_freq == 0) or (epoch == cfg.epochs)
        if not should_eval:
            peak_alloc_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
                if device.type == "cuda"
                else 0.0
            )
            peak_res_mb = (
                round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
                if device.type == "cuda"
                else 0.0
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_pairs": total_pairs,
                    "optimizer_steps": opt_steps_done,
                    "evaluated": False,
                    "train_epoch_seconds": round(train_ep_sec, 2),
                    "peak_allocated_mb": peak_alloc_mb,
                    "peak_reserved_mb": peak_res_mb,
                }
            )
            continue

        # Evaluate on internal_dev (NEVER held_out_eval)
        dev_preds, eval_sec = predict_on_dataset(
            model=model,
            dataset=dev_dataset,
            pad_token_id=pad_token_id,
            device=device,
            batch_size=cfg.eval_batch_size,
            fp16=cfg.fp16,
        )
        eval_def = evaluate_event_level_predictions(
            dev_preds, dev_gold_pairs, threshold=cfg.default_threshold, aggregation=cfg.aggregation
        )
        thr_sel = select_best_threshold_on_dev(
            dev_preds, dev_gold_pairs, split_name="internal_dev", aggregation=cfg.aggregation
        )
        eval_tuned = evaluate_event_level_predictions(
            dev_preds, dev_gold_pairs, threshold=thr_sel["best_threshold"], aggregation=cfg.aggregation
        )

        telem = query_gpu_telemetry()
        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
        peak_res_mb = (
            round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )

        sel_f1 = eval_tuned["end_to_end"]["f1"]
        ep_row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_pairs": total_pairs,
            "optimizer_steps": opt_steps_done,
            "dev_e2e_f1_thr05": eval_def["end_to_end"]["f1"],
            "dev_e2e_prec_thr05": eval_def["end_to_end"]["precision"],
            "dev_e2e_rec_thr05": eval_def["end_to_end"]["recall"],
            "dev_e2e_ap": eval_def["end_to_end"]["pr_auc_ap"],
            "dev_best_threshold": thr_sel["best_threshold"],
            "dev_e2e_f1_tuned": sel_f1,
            "dev_e2e_prec_tuned": eval_tuned["end_to_end"]["precision"],
            "dev_e2e_rec_tuned": eval_tuned["end_to_end"]["recall"],
            "dev_cand_f1_tuned": eval_tuned["candidate_restricted"]["f1"],
            "train_epoch_seconds": round(train_ep_sec, 2),
            "eval_seconds": round(eval_sec, 2),
            "peak_allocated_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            "gpu_temp_c": telem["gpu_temperature_c"],
            "gpu_power_w": telem["gpu_power_draw_w"],
        }
        history.append(ep_row)
        print(
            f"[train_e2e:{cfg.condition_name}] ep={epoch}/{cfg.epochs} loss={train_loss:.4f} | "
            f"dev_AP={eval_def['end_to_end']['pr_auc_ap']*100:.2f}% "
            f"dev_F1(0.5)={eval_def['end_to_end']['f1']*100:.2f}% "
            f"dev_F1(thr={thr_sel['best_threshold']:.2f})={sel_f1*100:.2f}% "
            f"(P={eval_tuned['end_to_end']['precision']*100:.1f}%, R={eval_tuned['end_to_end']['recall']*100:.1f}%) | "
            f"train={train_ep_sec:.1f}s eval={eval_sec:.1f}s VRAM={peak_alloc_mb:.0f}/{peak_res_mb:.0f}MB temp={telem['gpu_temperature_c']}C"
        )

        if sel_f1 > best_dev_f1 + 1e-6:
            best_dev_f1 = sel_f1
            best_epoch = epoch
            best_threshold = thr_sel["best_threshold"]
            best_dev_preds = dev_preds
            best_eval_default = eval_def
            best_eval_tuned = eval_tuned
            no_improve = 0
            if checkpoint_dir is not None:
                model.save_checkpoint(
                    checkpoint_dir,
                    extra_metadata={
                        "train_config": asdict(cfg),
                        "best_epoch": best_epoch,
                        "best_threshold": best_threshold,
                        "best_dev_e2e_f1_tuned": best_dev_f1,
                    },
                )
        else:
            no_improve += 1
            if no_improve >= cfg.early_stopping_patience:
                print(f"[train_e2e:{cfg.condition_name}] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    total_sec = time.perf_counter() - t_train0
    return {
        "model": model,
        "config": asdict(cfg),
        "history": history,
        "best_epoch": best_epoch,
        "best_threshold": best_threshold,
        "best_dev_e2e_f1_tuned": best_dev_f1,
        "best_eval_default": best_eval_default,
        "best_eval_tuned": best_eval_tuned,
        "best_dev_mention_eval_default": evaluate_mention_level_predictions(best_dev_preds, threshold=cfg.default_threshold),
        "best_dev_mention_eval_tuned": evaluate_mention_level_predictions(best_dev_preds, threshold=best_threshold),
        "best_dev_predictions": best_dev_preds,
        "nonfinite_skips": nonfinite_skips,
        "peak_allocated_mb": max((h["peak_allocated_mb"] for h in history), default=0.0),
        "peak_reserved_mb": max((h["peak_reserved_mb"] for h in history), default=0.0),
        "total_train_seconds": round(total_sec, 3),
    }


def save_predictions_jsonl(preds: Sequence[MentionPairPrediction], path: Path) -> None:
    """Save mention-level predictions cleanly for later paired M0-M4 bootstrap comparisons."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(
                json.dumps(
                    {
                        "doc_id": p.doc_id,
                        "src_event_id": p.src_event_id,
                        "tgt_event_id": p.tgt_event_id,
                        "logit": p.logit,
                        "pair_id": p.pair_id,
                        "gold_label": p.gold_label,
                    }
                )
                + "\n"
            )


def load_predictions_jsonl(path: Path) -> List[MentionPairPrediction]:
    """Load saved MentionPairPredictions from JSONL."""
    preds: List[MentionPairPrediction] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                d = json.loads(stripped)
                preds.append(MentionPairPrediction(**d))
    return preds


def compute_direction_stratified_recall_and_error_analysis(
    mention_predictions: Sequence[MentionPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    threshold: float,
    aggregation: str = "mean_logit",
    sample_size: int = 12,
) -> Dict:
    """Compute forward/backward textual-order recall and categorized FP/FN error analysis on internal_dev."""
    agg = aggregate_mention_predictions_to_event_pairs(mention_predictions, aggregation=aggregation)
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_map = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id): gp for gp in gold_event_pairs}

    # Determine textual order (forward vs backward) for each gold event pair from earliest mention offsets
    dir_stats = {
        "forward_order": {"total": 0, "reachable": 0, "tp": 0},
        "backward_order": {"total": 0, "reachable": 0, "tp": 0},
    }
    fn_categories: Counter = Counter()
    fp_categories: Counter = Counter()
    fn_examples: List[Dict] = []
    fp_examples: List[Dict] = []

    for key, gp in sorted(gold_map.items()):
        doc = doc_by_id[gp.doc_id]
        src_ev = doc.events[gp.src_event_id]
        tgt_ev = doc.events[gp.tgt_event_id]
        src_first = min(m.doc_word_offset[0] for m in src_ev.mentions)
        tgt_first = min(m.doc_word_offset[0] for m in tgt_ev.mentions)
        dkey = "forward_order" if src_first < tgt_first else "backward_order"

        dir_stats[dkey]["total"] += 1
        ep_pred = agg.get(key)
        is_reach = ep_pred is not None
        is_tp = is_reach and (ep_pred.probability >= threshold)
        if is_reach:
            dir_stats[dkey]["reachable"] += 1
        if is_tp:
            dir_stats[dkey]["tp"] += 1
        else:
            # Categorize FN
            if not is_reach:
                cat = "unreachable_cross_window"
            elif dkey == "backward_order":
                cat = "backward_order_fn"
            elif gp.is_multi_mention_pair:
                cat = "multi_mention_coref_fn"
            elif gp.min_sentence_distance >= 3:
                cat = "long_distance_cross_sentence_fn"
            elif not gp.is_within_sentence:
                cat = "short_cross_sentence_fn"
            else:
                cat = "within_sentence_fn"
            fn_categories[cat] += 1

            rev_pred = agg.get((gp.doc_id, gp.tgt_event_id, gp.src_event_id))
            fn_examples.append(
                {
                    "error_type": "false_negative",
                    "category": cat,
                    "doc_id": gp.doc_id,
                    "title": doc.title,
                    "src_event_id": gp.src_event_id,
                    "src_triggers": [m.trigger_word for m in src_ev.mentions],
                    "tgt_event_id": gp.tgt_event_id,
                    "tgt_triggers": [m.trigger_word for m in tgt_ev.mentions],
                    "gold_relation_types": list(gp.relation_types),
                    "text_order": dkey,
                    "min_sentence_distance": gp.min_sentence_distance,
                    "min_subword_distance": gp.min_subword_distance,
                    "is_reachable": is_reach,
                    "predicted_prob": round(ep_pred.probability, 4) if ep_pred else None,
                    "reverse_predicted_prob": round(rev_pred.probability, 4) if rev_pred else None,
                    "context_excerpt": (
                        doc.sentences_text[src_ev.mentions[0].sent_id]
                        if src_ev.mentions[0].sent_id == tgt_ev.mentions[0].sent_id
                        else f"[S{src_ev.mentions[0].sent_id}] {doc.sentences_text[src_ev.mentions[0].sent_id]} ... "
                        f"[S{tgt_ev.mentions[0].sent_id}] {doc.sentences_text[tgt_ev.mentions[0].sent_id]}"
                    ),
                }
            )

    # Categorize FPs (ordered by highest confidence first for informative inspection)
    for key, ep_pred in sorted(agg.items(), key=lambda kv: (-kv[1].probability, kv[0])):
        if key in gold_map or ep_pred.probability < threshold:
            continue
        did, src_eid, tgt_eid = key
        doc = doc_by_id[did]
        src_ev = doc.events[src_eid]
        tgt_ev = doc.events[tgt_eid]
        rev_is_gold = (did, tgt_eid, src_eid) in gold_map
        both_causal_part = src_ev.is_causal_participant and tgt_ev.is_causal_participant
        one_causal_part = src_ev.is_causal_participant or tgt_ev.is_causal_participant

        if rev_is_gold:
            cat = "reversed_direction_fp"
        elif both_causal_part:
            cat = "both_causal_participants_no_direct_edge_fp"
        elif one_causal_part:
            cat = "one_causal_participant_fp"
        else:
            cat = "neither_causal_participant_fp"
        fp_categories[cat] += 1

        if len(fp_examples) < 40:
            s_sent = src_ev.mentions[0].sent_id
            t_sent = tgt_ev.mentions[0].sent_id
            fp_examples.append(
                {
                    "error_type": "false_positive",
                    "category": cat,
                    "doc_id": did,
                    "title": doc.title,
                    "src_event_id": src_eid,
                    "src_triggers": [m.trigger_word for m in src_ev.mentions],
                    "tgt_event_id": tgt_eid,
                    "tgt_triggers": [m.trigger_word for m in tgt_ev.mentions],
                    "reverse_is_gold_causal": rev_is_gold,
                    "src_is_causal_participant": src_ev.is_causal_participant,
                    "tgt_is_causal_participant": tgt_ev.is_causal_participant,
                    "predicted_prob": round(ep_pred.probability, 4),
                    "sentence_distance": t_sent - s_sent,
                    "context_excerpt": (
                        doc.sentences_text[s_sent]
                        if s_sent == t_sent
                        else f"[S{s_sent}] {doc.sentences_text[s_sent]} ... [S{t_sent}] {doc.sentences_text[t_sent]}"
                    ),
                }
            )

    # Deterministic balanced sample across categories for human inspection
    sampled_fns: List[Dict] = []
    fn_by_cat: Dict[str, List[Dict]] = defaultdict(list)
    for ex in fn_examples:
        fn_by_cat[ex["category"]].append(ex)
    for cat in sorted(fn_by_cat.keys()):
        sampled_fns.extend(fn_by_cat[cat][:2])
    sampled_fns = sampled_fns[:sample_size]

    sampled_fps: List[Dict] = []
    fp_by_cat: Dict[str, List[Dict]] = defaultdict(list)
    for ex in fp_examples:
        fp_by_cat[ex["category"]].append(ex)
    for cat in sorted(fp_by_cat.keys()):
        sampled_fps.extend(fp_by_cat[cat][:3])
    sampled_fps = sampled_fps[:sample_size]

    dir_summary = {}
    for dk, dv in dir_stats.items():
        dir_summary[dk] = {
            "total_gold": dv["total"],
            "reachable_gold": dv["reachable"],
            "tp": dv["tp"],
            "coverage": dv["reachable"] / dv["total"] if dv["total"] else 0.0,
            "end_to_end_recall": dv["tp"] / dv["total"] if dv["total"] else 0.0,
            "candidate_restricted_recall": dv["tp"] / dv["reachable"] if dv["reachable"] else 0.0,
        }

    return {
        "direction_stratified_recall": dir_summary,
        "false_negative_category_counts": dict(fn_categories),
        "false_positive_category_counts": dict(fp_categories),
        "sampled_false_negatives": sampled_fns,
        "sampled_false_positives": sampled_fps,
    }
