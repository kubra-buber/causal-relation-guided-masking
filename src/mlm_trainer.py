"""Controlled intermediate MLM pre-training pipeline for M1-M4 on DistilRoBERTa-base.

Design guarantees:
- Independent initialization from the exact same pretrained ``distilroberta-base`` weights
  (verified via SHA-256 state-dict hashes).
- Reuses Stage 2's validated masking policies (``src/masking.py``) and dynamic collator
  (``src/collator.py``) unchanged; causal/event annotations never enter the Transformer.
- Independent RNG streams for data order, mask selection, M4 shuffling, corruption, and
  model dropout so masking policy differences never perturb data order or dropout.
- Exact target-count-aware gradient accumulation (``sum(CE) / T_total`` across an
  accumulation group) with explicit tracking of attempted vs. successful vs. AMP-skipped
  optimizer updates.
- Real-time training-time fairness audit (exposure order hash, event quota hash, shared
  non-event target hash, dynamic mask change rate across repeated exposures, zero violations).
- Common fixed internal-development MLM validation at steps 0, 100, ..., 500 with optional
  post-hoc stratification by target category (true causal, other event, non-event).
- Full Hugging Face checkpoint export compatible with Stage 4's ``EventCausalityClassifier``
  plus deterministic resumption state (weights, optimizer, scheduler, scaler, exposure cursor).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForMaskedLM,
    PreTrainedTokenizerBase,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from src.collator import BatchDiagnostics, CausalGuidedMLMCollator, FixedEvalMLMCollator
from src.dataset import load_parsed_documents
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    LengthGroupedBatchSampler,
    SeededShuffleBatchSampler,
    query_gpu_telemetry,
    set_all_seeds,
)
from src.masking import (
    MAIN_METHODS,
    WindowMaskInput,
    build_shuffled_map_from_parsed_docs,
    derive_seed,
    normalize_window_input,
)
from src.tokenization import align_documents
from src.windowing import build_corpus_windows


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_state_dict_sha256(module: nn.Module) -> str:
    """Compute deterministic SHA-256 over sorted tensor names, shapes, dtypes, and bytes."""
    h = hashlib.sha256()
    sd = module.state_dict()
    for name in sorted(sd.keys()):
        tensor = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def load_train_windows_jsonl(path: Path) -> List[WindowMaskInput]:
    """Load frozen Stage 1 training windows JSONL into WindowMaskInput records."""
    windows: List[WindowMaskInput] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                windows.append(normalize_window_input(json.loads(stripped)))
    return windows


def build_dev_target_strata_lookup(
    dev_parsed_jsonl: Path,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    overlap_fraction: float = 0.0,
) -> Dict[str, Dict[str, Set[int]]]:
    """Map internal_dev window_ids to causal/other-event/partial token sets for post-hoc eval diagnostics.

    Used strictly after model inference on the fixed internal_dev MLM masks to stratify
    cross-entropy and accuracy by target category; never exposed to the model.
    """
    dev_docs = load_parsed_documents(dev_parsed_jsonl)
    aligned = align_documents(dev_docs, tokenizer)
    res = build_corpus_windows(
        aligned, tokenizer, max_length=max_length, overlap_fraction=overlap_fraction
    )
    wins = res[0] if isinstance(res, tuple) else res
    lookup: Dict[str, Dict[str, Set[int]]] = {}
    for w in wins:
        all_ev = set(w.all_event_positions)
        lookup[w.window_id] = {
            "true_causal": set(w.causal_event_positions),
            "other_event": set(w.other_event_positions),
            "partial_event": set(w.partial_event_positions) - all_ev,
        }
    return lookup


def verify_mlm_model_initialization(
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    expected_vocab_size: Optional[int] = 50265,
    expected_hidden_size: Optional[int] = None,
    max_length: int = 512,
) -> Dict[str, object]:
    """Verify DistilRoBERTa-base AutoModelForMaskedLM architecture, vocab, limits, and weight tying."""
    cfg = model.config
    in_emb = model.get_input_embeddings().weight
    out_emb = model.get_output_embeddings().weight
    weights_tied = bool(in_emb.data_ptr() == out_emb.data_ptr())

    vocab_size = int(cfg.vocab_size)
    tok_vocab_size = int(tokenizer.vocab_size)
    hidden_size = int(cfg.hidden_size)
    max_pos = int(cfg.max_position_embeddings)

    if expected_vocab_size is not None and (
        vocab_size != expected_vocab_size or tok_vocab_size != expected_vocab_size
    ):
        raise ValueError(
            f"Vocab mismatch: model={vocab_size}, tokenizer={tok_vocab_size}, expected={expected_vocab_size}"
        )
    if expected_hidden_size is not None and hidden_size != expected_hidden_size:
        raise ValueError(f"Hidden size mismatch: model={hidden_size}, expected={expected_hidden_size}")
    # RoBERTa reserves positions 0 and 1 (padding_idx=1), so 512 tokens require >= 514
    if max_pos < max_length + 2:
        raise ValueError(f"max_position_embeddings={max_pos} too small for max_length={max_length}")

    total_params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.roberta.parameters()) if hasattr(model, "roberta") else 0
    lm_head_untied_params = (
        sum(p.numel() for p in model.lm_head.parameters() if p.data_ptr() != in_emb.data_ptr())
        if hasattr(model, "lm_head")
        else 0
    )

    return {
        "model_class": type(model).__name__,
        "vocab_size": vocab_size,
        "tokenizer_vocab_size": tok_vocab_size,
        "hidden_size": hidden_size,
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "max_position_embeddings": max_pos,
        "tie_word_embeddings_config": bool(getattr(cfg, "tie_word_embeddings", True)),
        "weights_tied_runtime": weights_tied,
        "total_params": int(total_params),
        "encoder_params": int(encoder_params),
        "lm_head_untied_params": int(lm_head_untied_params),
        "full_state_sha256": compute_state_dict_sha256(model),
        "encoder_state_sha256": (
            compute_state_dict_sha256(model.roberta) if hasattr(model, "roberta") else ""
        ),
    }


@dataclass
class MLMTrainConfig:
    """Complete reproducible configuration for matched-budget intermediate MLM pre-training."""

    method: str = "M3"
    base_checkpoint: str = "distilroberta-base"
    seed: int = 42
    max_length: int = 512
    mlm_rate: float = 0.15
    event_budget_cap: float = 0.25
    share_non_event_samples: bool = True
    mask_prob: float = 0.80
    random_prob: float = 0.10
    keep_prob: float = 0.10
    microbatch_size: int = 8
    grad_accum_steps: int = 4
    eval_batch_size: int = 16
    use_length_grouped_batching: bool = True
    length_group_pool_multiplier: int = 32
    lr: float = 5.0e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    scheduler: str = "linear"
    max_grad_norm: float = 1.0
    fp16: bool = True
    amp_init_scale: float = 1024.0
    gradient_checkpointing: bool = False
    max_updates: int = 500
    eval_interval: int = 100
    save_milestones: bool = False
    max_skipped_updates_allowed: int = 10
    log_interval: int = 50


def build_matched_microbatch_stream(
    seq_lengths: Sequence[int],
    microbatch_size: int,
    seed: int,
    num_microbatches_needed: int,
    use_length_grouped: bool = True,
    pool_multiplier: int = 32,
) -> List[Tuple[int, List[int]]]:
    """Build deterministic ordered ``(exposure_epoch, window_indices)`` microbatch stream.

    Uses an isolated RNG stream seeded solely from ``(seed, "mlm_data_order")`` and
    ``seq_lengths`` so all masking conditions M1-M4 receive identical window order,
    batch composition, and padding lengths.
    """
    data_seed = derive_seed(seed, "mlm_data_order") % (2**31 - 1)
    if use_length_grouped:
        sampler = LengthGroupedBatchSampler(
            seq_lengths=seq_lengths,
            batch_size=microbatch_size,
            seed=data_seed,
            pool_multiplier=pool_multiplier,
        )
    else:
        sampler = SeededShuffleBatchSampler(
            num_items=len(seq_lengths),
            batch_size=microbatch_size,
            seed=data_seed,
        )

    stream: List[Tuple[int, List[int]]] = []
    epoch = 0
    while len(stream) < num_microbatches_needed:
        sampler.set_epoch(epoch)
        for batch_indices in sampler:
            stream.append((epoch, list(batch_indices)))
            if len(stream) >= num_microbatches_needed:
                break
        epoch += 1
    return stream


def build_mlm_optimizer_and_scheduler(
    model: nn.Module,
    cfg: MLMTrainConfig,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    """Create standard AdamW (no decay on bias/LayerNorm) and linear/cosine warmup scheduler."""
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight", "layer_norm.bias")
    decay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    nodecay_params = [
        p for n, p in model.named_parameters()
        if p.requires_grad and any(nd in n for nd in no_decay)
    ]
    param_groups = []
    if decay_params:
        param_groups.append({"params": decay_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay})
    if nodecay_params:
        param_groups.append({"params": nodecay_params, "lr": cfg.lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups)
    warmup_steps = int(round(cfg.max_updates * cfg.warmup_ratio))
    if cfg.scheduler == "cosine":
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, max(1, cfg.max_updates))
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, max(1, cfg.max_updates))
    return optimizer, scheduler


def compute_mlm_loss_sum(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
) -> Tuple[torch.Tensor, int]:
    """Compute exact FP32 summed cross-entropy over active MLM targets (labels != -100).

    Indexes active target positions before casting logits to FP32, avoiding a full
    ``(B * L, V)`` FP32 tensor allocation while remaining mathematically exact.
    """
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits  # (B, L, V)
    active_mask = labels != -100
    num_targets = int(active_mask.sum().item())
    if num_targets <= 0:
        return logits.sum() * 0.0, 0
    active_logits = logits[active_mask].float()  # (T, V)
    active_labels = labels[active_mask]          # (T,)
    loss_sum = F.cross_entropy(active_logits, active_labels, reduction="sum")
    return loss_sum, num_targets


@torch.no_grad()
def evaluate_fixed_mlm_masks(
    model: nn.Module,
    fixed_eval_records: Sequence[Dict],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 16,
    fp16: bool = True,
    dev_strata_lookup: Optional[Dict[str, Dict[str, Set[int]]]] = None,
) -> Dict[str, object]:
    """Evaluate an MLM checkpoint on the common fixed internal_dev validation masks (dropout off)."""
    was_training = model.training
    model.eval()

    collator = FixedEvalMLMCollator(pad_token_id=pad_token_id)
    use_amp = bool(fp16 and device.type == "cuda")

    total_loss_sum = 0.0
    total_correct = 0
    total_targets = 0

    strata_names = ("true_causal_trigger", "other_event_trigger", "non_event")
    strata_loss = {s: 0.0 for s in strata_names}
    strata_correct = {s: 0 for s in strata_names}
    strata_count = {s: 0 for s in strata_names}

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start in range(0, len(fixed_eval_records), batch_size):
        chunk = fixed_eval_records[start : start + batch_size]
        raw_batch = collator(chunk)
        input_ids = raw_batch["input_ids"].to(device, non_blocking=True)
        attention_mask = raw_batch["attention_mask"].to(device, non_blocking=True)
        labels = raw_batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

        active_mask = labels != -100
        if not bool(active_mask.any().item()):
            continue

        b_idx, pos_idx = torch.nonzero(active_mask, as_tuple=True)
        active_logits = logits[b_idx, pos_idx].float()
        active_labels = labels[b_idx, pos_idx]
        per_tok_ce = F.cross_entropy(active_logits, active_labels, reduction="none")
        preds = active_logits.argmax(dim=-1)
        correct_flags = (preds == active_labels)

        total_loss_sum += float(per_tok_ce.sum().item())
        total_correct += int(correct_flags.sum().item())
        total_targets += int(active_labels.numel())

        if dev_strata_lookup is not None:
            b_list = b_idx.cpu().tolist()
            p_list = pos_idx.cpu().tolist()
            ce_list = per_tok_ce.cpu().tolist()
            ok_list = correct_flags.cpu().tolist()
            for bi, pi, ce_val, is_ok in zip(b_list, p_list, ce_list, ok_list):
                wid = chunk[bi]["window_id"]
                w_strata = dev_strata_lookup.get(wid)
                if w_strata is None:
                    sname = "non_event"
                elif pi in w_strata["true_causal"]:
                    sname = "true_causal_trigger"
                elif pi in w_strata["other_event"]:
                    sname = "other_event_trigger"
                else:
                    sname = "non_event"
                strata_loss[sname] += float(ce_val)
                strata_correct[sname] += int(is_ok)
                strata_count[sname] += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    if was_training:
        model.train()

    mean_ce = total_loss_sum / max(1, total_targets)
    acc = total_correct / max(1, total_targets)
    masked_ppl = math.exp(min(mean_ce, 50.0)) if total_targets > 0 else float("nan")

    strata_summary: Dict[str, Dict[str, float | int]] = {}
    if dev_strata_lookup is not None:
        for sname in strata_names:
            cnt = strata_count[sname]
            s_ce = strata_loss[sname] / max(1, cnt)
            s_acc = strata_correct[sname] / max(1, cnt)
            strata_summary[sname] = {
                "num_targets": cnt,
                "mean_ce": s_ce,
                "accuracy": s_acc,
                "masked_token_perplexity": math.exp(min(s_ce, 50.0)) if cnt > 0 else float("nan"),
            }

    return {
        "num_windows": len(fixed_eval_records),
        "num_targets": total_targets,
        "mean_ce": mean_ce,
        "accuracy": acc,
        "masked_token_perplexity": masked_ppl,
        "eval_seconds": round(elapsed, 3),
        "stratified": strata_summary,
    }


class TrainingMaskingAuditAccumulator:
    """Real-time out-of-band fairness and masking audit during actual MLM training."""

    def __init__(self, method: str) -> None:
        self.method = method
        self.total_microbatches = 0
        self.total_windows = 0
        self.total_padded_tokens = 0
        self.total_input_tokens = 0
        self.total_eligible_tokens = 0
        self.total_mlm_targets = 0
        self.total_event_targets = 0
        self.total_true_causal_tokens = 0
        self.total_other_event_tokens = 0
        self.total_partial_event_tokens = 0
        self.total_non_event_tokens = 0
        self.total_shuffled_participant_tokens = 0
        self.total_masked_corrupted = 0
        self.total_random_corrupted = 0
        self.total_kept_unchanged = 0
        self.total_complete_triggers_selected = 0

        # Strict violation counters (all must remain 0)
        self.special_token_violations = 0
        self.padding_violations = 0
        self.duplicate_position_violations = 0
        self.budget_violations = 0
        self.partial_trigger_violations = 0
        self.schema_leakage_violations = 0

        # Cryptographic parity hashers
        self._exposure_order_hasher = hashlib.sha256()
        self._event_quota_hasher = hashlib.sha256()
        self._non_event_positions_hasher = hashlib.sha256()

        # Dynamic masking check across repeated exposures of the same window
        self._window_exposure_masks: Dict[str, List[Tuple[int, ...]]] = defaultdict(list)
        self._epochs_seen: Set[int] = set()
        self._unique_windows_seen: Set[str] = set()

    def record_microbatch(
        self,
        batch: Dict[str, object],
        diag: BatchDiagnostics,
        windows: Sequence[WindowMaskInput],
        exposure_epoch: int,
    ) -> None:
        if set(batch.keys()) != {"input_ids", "attention_mask", "labels"}:
            self.schema_leakage_violations += 1

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(attention_mask, torch.Tensor)
        assert isinstance(labels, torch.Tensor)

        self.total_microbatches += 1
        self.total_windows += int(input_ids.shape[0])
        self.total_padded_tokens += int(input_ids.numel())
        self.total_input_tokens += int(attention_mask.sum().item())
        self._epochs_seen.add(int(exposure_epoch))

        # Check padding positions always have label == -100
        pad_mask = attention_mask == 0
        if bool((labels[pad_mask] != -100).any().item()):
            self.padding_violations += int((labels[pad_mask] != -100).sum().item())

        for bi, (w, sel, corr) in enumerate(zip(windows, diag.selections, diag.corruptions)):
            self._unique_windows_seen.add(w.window_id)
            self._exposure_order_hasher.update(
                f"{self.total_microbatches}:{bi}:{exposure_epoch}:{w.window_id}\n".encode("utf-8")
            )
            self._event_quota_hasher.update(
                f"{w.window_id}:{exposure_epoch}:{sel.common_event_quota_E}:{len(sel.selected_event_positions)}\n".encode("utf-8")
            )
            self._non_event_positions_hasher.update(
                f"{w.window_id}:{exposure_epoch}:{sel.selected_non_event_positions}\n".encode("utf-8")
            )

            self.total_eligible_tokens += sel.num_eligible
            n_sel = len(sel.selected_positions)
            self.total_mlm_targets += n_sel
            self.total_event_targets += sel.num_true_causal_tokens + sel.num_other_event_tokens
            self.total_true_causal_tokens += sel.num_true_causal_tokens
            self.total_other_event_tokens += sel.num_other_event_tokens
            self.total_partial_event_tokens += sel.num_partial_event_tokens
            self.total_non_event_tokens += sel.num_non_event_tokens
            self.total_shuffled_participant_tokens += sel.num_shuffled_participant_tokens
            self.total_masked_corrupted += corr.num_masked
            self.total_random_corrupted += corr.num_random
            self.total_kept_unchanged += corr.num_kept
            self.total_complete_triggers_selected += sel.num_complete_triggers_selected

            if len(set(sel.selected_positions)) != n_sel:
                self.duplicate_position_violations += 1
            if n_sel != sel.total_budget_B:
                self.budget_violations += 1
            if self.method in ("M2", "M3", "M4") and sel.num_partial_trigger_selections > 0:
                self.partial_trigger_violations += sel.num_partial_trigger_selections
            # Check no special token was selected
            for p in sel.selected_positions:
                if w.special_tokens_mask[p] != 0:
                    self.special_token_violations += 1

            # Store up to first 6 exposures per window for dynamic-masking verification
            if len(self._window_exposure_masks[w.window_id]) < 6:
                self._window_exposure_masks[w.window_id].append(sel.selected_positions)

    def summarize(self) -> Dict[str, object]:
        t = max(1, self.total_mlm_targets)
        c_tot = max(1, self.total_masked_corrupted + self.total_random_corrupted + self.total_kept_unchanged)

        # Compute dynamic masking change rate across repeated exposures of the same window
        repeated_pairs = 0
        changed_pairs = 0
        jaccard_sum = 0.0
        for masks in self._window_exposure_masks.values():
            if len(masks) < 2:
                continue
            for m0, m1 in zip(masks[:-1], masks[1:]):
                s0, s1 = set(m0), set(m1)
                if not s0 and not s1:
                    continue
                repeated_pairs += 1
                if s0 != s1:
                    changed_pairs += 1
                union = len(s0 | s1)
                jaccard_sum += (len(s0 & s1) / union) if union > 0 else 1.0

        return {
            "method": self.method,
            "total_microbatches": self.total_microbatches,
            "total_windows": self.total_windows,
            "unique_windows_seen": len(self._unique_windows_seen),
            "epochs_touched": sorted(self._epochs_seen),
            "total_padded_tokens": self.total_padded_tokens,
            "total_input_tokens": self.total_input_tokens,
            "padding_overhead_pct": round(
                100.0 * (1.0 - self.total_input_tokens / max(1, self.total_padded_tokens)), 4
            ),
            "total_eligible_tokens": self.total_eligible_tokens,
            "total_mlm_targets": self.total_mlm_targets,
            "realized_mlm_rate_pct": round(100.0 * self.total_mlm_targets / max(1, self.total_eligible_tokens), 4),
            "total_event_targets": self.total_event_targets,
            "event_target_share_pct": round(100.0 * self.total_event_targets / t, 4),
            "total_true_causal_tokens": self.total_true_causal_tokens,
            "true_causal_target_share_pct": round(100.0 * self.total_true_causal_tokens / t, 4),
            "total_other_event_tokens": self.total_other_event_tokens,
            "other_event_target_share_pct": round(100.0 * self.total_other_event_tokens / t, 4),
            "total_partial_event_tokens": self.total_partial_event_tokens,
            "total_non_event_tokens": self.total_non_event_tokens,
            "non_event_target_share_pct": round(100.0 * self.total_non_event_tokens / t, 4),
            "total_shuffled_participant_tokens": self.total_shuffled_participant_tokens,
            "shuffled_participant_target_share_pct": round(
                100.0 * self.total_shuffled_participant_tokens / t, 4
            ),
            "corruption_mask_pct": round(100.0 * self.total_masked_corrupted / c_tot, 4),
            "corruption_random_pct": round(100.0 * self.total_random_corrupted / c_tot, 4),
            "corruption_keep_pct": round(100.0 * self.total_kept_unchanged / c_tot, 4),
            "total_complete_triggers_selected": self.total_complete_triggers_selected,
            "special_token_violations": self.special_token_violations,
            "padding_violations": self.padding_violations,
            "duplicate_position_violations": self.duplicate_position_violations,
            "budget_violations": self.budget_violations,
            "partial_trigger_violations": self.partial_trigger_violations,
            "schema_leakage_violations": self.schema_leakage_violations,
            "repeated_exposure_pairs_checked": repeated_pairs,
            "dynamic_mask_changed_pct": round(100.0 * changed_pairs / max(1, repeated_pairs), 4),
            "dynamic_mask_mean_jaccard": round(jaccard_sum / max(1, repeated_pairs), 4),
            "exposure_order_sha256": self._exposure_order_hasher.hexdigest(),
            "event_quota_sha256": self._event_quota_hasher.hexdigest(),
            "non_event_positions_sha256": self._non_event_positions_hasher.hexdigest(),
        }


def save_mlm_checkpoint(
    save_dir: Path,
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    metadata: Dict[str, object],
    training_state: Optional[Dict[str, object]] = None,
) -> float:
    """Save HF-compatible intermediate MLM checkpoint, metadata JSON, and optional resume state."""
    t0 = time.perf_counter()
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    meta_out = dict(metadata)
    meta_out["saved_full_state_sha256"] = compute_state_dict_sha256(model)
    meta_out["saved_encoder_state_sha256"] = (
        compute_state_dict_sha256(model.roberta) if hasattr(model, "roberta") else ""
    )
    (save_dir / "mlm_checkpoint_meta.json").write_text(
        json.dumps(meta_out, indent=2), encoding="utf-8"
    )
    if training_state is not None:
        torch.save(training_state, save_dir / "training_state.pt")
    return round(time.perf_counter() - t0, 3)


def train_intermediate_mlm(
    cfg: MLMTrainConfig,
    train_windows: Sequence[WindowMaskInput],
    tokenizer: PreTrainedTokenizerBase,
    fixed_eval_records: Sequence[Dict],
    device: torch.device,
    shuffled_causal_map: Optional[Dict[str, Set[str]]] = None,
    dev_strata_lookup: Optional[Dict[str, Dict[str, Set[int]]]] = None,
    checkpoint_dir: Optional[Path] = None,
    dataset_hashes: Optional[Dict[str, str]] = None,
    resume_from_dir: Optional[Path] = None,
    stop_at_update: Optional[int] = None,
    save_resume_state: bool = True,
) -> Dict[str, object]:
    """Run one matched-budget intermediate MLM training run for M1, M2, M3, or M4."""
    if cfg.method not in MAIN_METHODS:
        raise ValueError(f"Unsupported MLM condition {cfg.method!r}; expected one of {MAIN_METHODS}")
    if cfg.method == "M4" and shuffled_causal_map is None:
        raise ValueError("Condition M4 requires a document-level shuffled_causal_map.")

    # Isolate model initialization and dropout RNG strictly per condition
    set_all_seeds(cfg.seed)

    if resume_from_dir is not None:
        model = AutoModelForMaskedLM.from_pretrained(str(resume_from_dir))
    else:
        model = AutoModelForMaskedLM.from_pretrained(cfg.base_checkpoint)

    init_verification = verify_mlm_model_initialization(
        model=model,
        tokenizer=tokenizer,
        expected_hidden_size=(768 if cfg.base_checkpoint == "distilroberta-base" else None),
        max_length=cfg.max_length,
    )

    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    optimizer, scheduler = build_mlm_optimizer_and_scheduler(model, cfg)
    use_amp = bool(cfg.fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=float(cfg.amp_init_scale), enabled=use_amp)

    collator = CausalGuidedMLMCollator(
        tokenizer=tokenizer,
        method=cfg.method,
        mlm_rate=cfg.mlm_rate,
        event_budget_cap=cfg.event_budget_cap,
        base_seed=cfg.seed,
        exposure_id=0,
        shuffled_causal_map=shuffled_causal_map,
        share_non_event_samples=cfg.share_non_event_samples,
        mask_prob=cfg.mask_prob,
        random_prob=cfg.random_prob,
        keep_prob=cfg.keep_prob,
        record_diagnostics=True,
        return_diagnostics=False,
    )

    # Pre-plan enough microbatches for max_updates + buffer for any rare AMP skip
    max_groups = cfg.max_updates + cfg.max_skipped_updates_allowed + 2
    seq_lengths = [len(w.input_ids) for w in train_windows]
    mb_stream = build_matched_microbatch_stream(
        seq_lengths=seq_lengths,
        microbatch_size=cfg.microbatch_size,
        seed=cfg.seed,
        num_microbatches_needed=max_groups * cfg.grad_accum_steps,
        use_length_grouped=cfg.use_length_grouped_batching,
        pool_multiplier=cfg.length_group_pool_multiplier,
    )

    successful_updates = 0
    attempted_updates = 0
    skipped_updates = 0
    mb_cursor = 0
    validation_history: List[Dict[str, object]] = []
    train_step_history: List[Dict[str, object]] = []
    total_val_seconds = 0.0
    total_ckpt_seconds = 0.0

    if resume_from_dir is not None:
        state_path = resume_from_dir / "training_state.pt"
        if not state_path.exists():
            raise FileNotFoundError(f"Resume state missing: {state_path}")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_amp and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        successful_updates = int(state["successful_updates"])
        attempted_updates = int(state["attempted_updates"])
        skipped_updates = int(state["skipped_updates"])
        mb_cursor = int(state["mb_cursor"])
        validation_history = list(state.get("validation_history", []))
        train_step_history = list(state.get("train_step_history", []))
        # Restore exact RNG states for bit-reproducible continuation
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in state and state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device=device)

    audit = TrainingMaskingAuditAccumulator(method=cfg.method)

    # Step-0 common fixed validation (only when starting fresh)
    if successful_updates == 0 and fixed_eval_records:
        val0 = evaluate_fixed_mlm_masks(
            model=model,
            fixed_eval_records=fixed_eval_records,
            pad_token_id=int(tokenizer.pad_token_id),
            device=device,
            batch_size=cfg.eval_batch_size,
            fp16=cfg.fp16,
            dev_strata_lookup=dev_strata_lookup,
        )
        total_val_seconds += float(val0["eval_seconds"])
        val0_row = {"method": cfg.method, "update": 0, **val0}
        validation_history.append(val0_row)
        print(
            f"[mlm:{cfg.method}] update=  0/{cfg.max_updates} | "
            f"dev_CE={val0['mean_ce']:.4f} dev_acc={val0['accuracy']*100:.2f}% "
            f"dev_ppl={val0['masked_token_perplexity']:.2f} ({val0['eval_seconds']:.2f}s)"
        )

    target_stop_update = cfg.max_updates if stop_at_update is None else min(cfg.max_updates, int(stop_at_update))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_train_start = time.perf_counter()
    peak_temp_c: Optional[float] = None
    peak_power_w: Optional[float] = None
    update_durations: List[float] = []

    # Reset model/dropout RNG deterministically immediately before the training loop (fresh runs)
    if resume_from_dir is None:
        set_all_seeds(cfg.seed)

    model.train()
    while successful_updates < target_stop_update:
        if skipped_updates > cfg.max_skipped_updates_allowed:
            raise RuntimeError(
                f"[{cfg.method}] Exceeded max_skipped_updates_allowed={cfg.max_skipped_updates_allowed} "
                f"(skipped={skipped_updates}, successful={successful_updates})."
            )

        if mb_cursor + cfg.grad_accum_steps > len(mb_stream):
            raise RuntimeError("Exhausted pre-built microbatch stream unexpectedly.")

        t_step0 = time.perf_counter()
        # Collate all microbatches in this accumulation group first so T_total is exact
        group_batches: List[Tuple[Dict[str, object], int]] = []
        t_total = 0
        for g in range(cfg.grad_accum_steps):
            ep, win_indices = mb_stream[mb_cursor + g]
            mb_windows = [train_windows[idx] for idx in win_indices]
            collator.set_epoch(ep)
            raw_mb = collator(mb_windows)
            diag = collator.last_batch_diagnostics
            assert diag is not None
            audit.record_microbatch(raw_mb, diag, mb_windows, exposure_epoch=ep)
            n_t = int((raw_mb["labels"] != -100).sum().item())
            t_total += n_t
            group_batches.append((raw_mb, n_t))
        mb_cursor += cfg.grad_accum_steps

        if t_total <= 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        group_loss_sum = 0.0
        nonfinite_loss = False

        for raw_mb, n_t in group_batches:
            if n_t <= 0:
                continue
            input_ids = raw_mb["input_ids"].to(device, non_blocking=True)
            attention_mask = raw_mb["attention_mask"].to(device, non_blocking=True)
            labels = raw_mb["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss_sum, actual_t = compute_mlm_loss_sum(model, input_ids, attention_mask, labels)
            assert actual_t == n_t
            scaled_loss = loss_sum / float(t_total)
            if not torch.isfinite(scaled_loss):
                nonfinite_loss = True
                break
            scaler.scale(scaled_loss).backward()
            group_loss_sum += float(loss_sum.item())

        attempted_updates += 1
        if nonfinite_loss:
            skipped_updates += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
        prev_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()

        step_succeeded = (not use_amp) or (scaler.get_scale() >= prev_scale)
        if not step_succeeded:
            skipped_updates += 1
            continue

        scheduler.step()
        successful_updates += 1

        if device.type == "cuda":
            torch.cuda.synchronize()
        step_sec = time.perf_counter() - t_step0
        update_durations.append(step_sec)

        mean_step_loss = group_loss_sum / float(t_total)
        lr_now = float(scheduler.get_last_lr()[0])
        train_step_history.append(
            {
                "method": cfg.method,
                "update": successful_updates,
                "attempted_updates": attempted_updates,
                "skipped_updates": skipped_updates,
                "train_loss": round(mean_step_loss, 6),
                "step_targets": t_total,
                "lr": lr_now,
                "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else None,
                "step_seconds": round(step_sec, 4),
            }
        )

        if successful_updates % cfg.log_interval == 0 or successful_updates == target_stop_update:
            telem = query_gpu_telemetry()
            if telem["gpu_temperature_c"] is not None:
                peak_temp_c = max(peak_temp_c or 0.0, float(telem["gpu_temperature_c"]))
            if telem["gpu_power_draw_w"] is not None:
                peak_power_w = max(peak_power_w or 0.0, float(telem["gpu_power_draw_w"]))
            peak_a = (
                round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
                if device.type == "cuda"
                else 0.0
            )
            peak_r = (
                round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
                if device.type == "cuda"
                else 0.0
            )
            print(
                f"[mlm:{cfg.method}] update={successful_updates:3d}/{cfg.max_updates} "
                f"loss={mean_step_loss:.4f} lr={lr_now:.2e} gnorm={grad_norm:.2f} "
                f"targets={t_total} ({step_sec*1000:.1f}ms) VRAM={peak_a:.0f}/{peak_r:.0f}MB "
                f"temp={telem['gpu_temperature_c']}C"
            )

        if (
            fixed_eval_records
            and cfg.eval_interval > 0
            and (successful_updates % cfg.eval_interval == 0 or successful_updates == target_stop_update)
        ):
            val_res = evaluate_fixed_mlm_masks(
                model=model,
                fixed_eval_records=fixed_eval_records,
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
                batch_size=cfg.eval_batch_size,
                fp16=cfg.fp16,
                dev_strata_lookup=dev_strata_lookup,
            )
            total_val_seconds += float(val_res["eval_seconds"])
            val_row = {"method": cfg.method, "update": successful_updates, **val_res}
            validation_history.append(val_row)
            print(
                f"[mlm:{cfg.method}] EVAL@{successful_updates:3d} | "
                f"dev_CE={val_res['mean_ce']:.4f} dev_acc={val_res['accuracy']*100:.2f}% "
                f"dev_ppl={val_res['masked_token_perplexity']:.2f} ({val_res['eval_seconds']:.2f}s)"
            )
            model.train()

            if cfg.save_milestones and checkpoint_dir is not None and successful_updates < target_stop_update:
                ms_dir = checkpoint_dir / f"step_{successful_updates:04d}"
                total_ckpt_seconds += save_mlm_checkpoint(
                    save_dir=ms_dir,
                    model=model,
                    tokenizer=tokenizer,
                    metadata={
                        "method": cfg.method,
                        "seed": cfg.seed,
                        "update": successful_updates,
                        "config": asdict(cfg),
                        "init_verification": init_verification,
                        "dataset_hashes": dataset_hashes or {},
                    },
                    training_state=None,
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_wall_seconds = time.perf_counter() - t_train_start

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

    audit_summary = audit.summarize()
    passes_over_corpus = round(audit_summary["total_windows"] / max(1, len(train_windows)), 4)

    compute_summary = {
        "method": cfg.method,
        "seed": cfg.seed,
        "attempted_updates": attempted_updates,
        "successful_updates": successful_updates,
        "skipped_updates": skipped_updates,
        "microbatch_cursor": mb_cursor,
        "total_windows_seen": audit_summary["total_windows"],
        "passes_over_train_windows": passes_over_corpus,
        "total_input_tokens": audit_summary["total_input_tokens"],
        "total_eligible_tokens": audit_summary["total_eligible_tokens"],
        "total_mlm_targets": audit_summary["total_mlm_targets"],
        "total_event_targets": audit_summary["total_event_targets"],
        "exposure_order_sha256": audit_summary["exposure_order_sha256"],
        "event_quota_sha256": audit_summary["event_quota_sha256"],
        "non_event_positions_sha256": audit_summary["non_event_positions_sha256"],
        "total_wall_seconds": round(total_wall_seconds, 3),
        "train_only_seconds": round(max(0.0, total_wall_seconds - total_val_seconds - total_ckpt_seconds), 3),
        "validation_seconds": round(total_val_seconds, 3),
        "mean_ms_per_update": round(1000.0 * float(np.mean(update_durations)), 2) if update_durations else 0.0,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "peak_gpu_temp_c": peak_temp_c,
        "peak_gpu_power_w": peak_power_w,
    }

    ckpt_save_sec = 0.0
    if checkpoint_dir is not None:
        training_state = (
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_amp else None,
                "successful_updates": successful_updates,
                "attempted_updates": attempted_updates,
                "skipped_updates": skipped_updates,
                "mb_cursor": mb_cursor,
                "validation_history": validation_history,
                "train_step_history": train_step_history,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None
                ),
            }
            if save_resume_state
            else None
        )
        ckpt_save_sec = save_mlm_checkpoint(
            save_dir=checkpoint_dir,
            model=model,
            tokenizer=tokenizer,
            metadata={
                "method": cfg.method,
                "seed": cfg.seed,
                "base_checkpoint": cfg.base_checkpoint,
                "config": asdict(cfg),
                "init_verification": init_verification,
                "dataset_hashes": dataset_hashes or {},
                "compute_summary": compute_summary,
                "masking_audit": audit_summary,
                "final_validation": validation_history[-1] if validation_history else None,
            },
            training_state=training_state,
        )
    compute_summary["checkpoint_save_seconds"] = round(total_ckpt_seconds + ckpt_save_sec, 3)

    return {
        "model": model,
        "config": asdict(cfg),
        "init_verification": init_verification,
        "compute_summary": compute_summary,
        "masking_audit": audit_summary,
        "validation_history": validation_history,
        "train_step_history": train_step_history,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
    }


@torch.no_grad()
def verify_checkpoint_and_downstream_transfer(
    checkpoint_dir: Path,
    sample_records: Sequence[Dict],
    pad_token_id: int,
    device: torch.device,
) -> Dict[str, object]:
    """Verify saved MLM checkpoint reload fidelity and exact encoder transfer into Stage 4 classifier."""
    meta = json.loads((checkpoint_dir / "mlm_checkpoint_meta.json").read_text(encoding="utf-8"))
    reloaded_mlm = AutoModelForMaskedLM.from_pretrained(str(checkpoint_dir)).to(device)
    reloaded_mlm.eval()

    reloaded_full_sha = compute_state_dict_sha256(reloaded_mlm)
    reloaded_enc_sha = compute_state_dict_sha256(reloaded_mlm.roberta)
    full_sha_match = bool(reloaded_full_sha == meta["saved_full_state_sha256"])
    enc_sha_match = bool(reloaded_enc_sha == meta["saved_encoder_state_sha256"])

    # Instantiate Stage 4 EventCausalityClassifier directly from this Stage 5 MLM checkpoint
    set_all_seeds(12345)
    downstream_clf = EventCausalityClassifier(
        encoder_checkpoint=str(checkpoint_dir),
        mlp_hidden_size=256,
        mlp_dropout=0.1,
        freeze_encoder=False,
        pretrained=True,
    ).to(device)
    downstream_clf.eval()

    # Verify MLM head is discarded and pair_head is freshly initialized
    has_lm_head = hasattr(downstream_clf, "lm_head") or any(
        "lm_head" in n for n, _ in downstream_clf.named_parameters()
    )
    pair_head_params = sum(p.numel() for p in downstream_clf.pair_head.parameters())

    # Compare contextual hidden states on identical real windows
    collator = FixedEvalMLMCollator(pad_token_id=pad_token_id)
    batch = collator(sample_records[:4])
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    mlm_hidden = reloaded_mlm.roberta(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    clf_hidden = downstream_clf.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    max_abs_hidden_diff = float((mlm_hidden - clf_hidden).abs().max().item())

    # Also check encoder actually moved away from initial distilroberta-base weights
    init_enc_sha = meta.get("init_verification", {}).get("encoder_state_sha256", "")
    encoder_updated_from_m0 = bool(reloaded_enc_sha != init_enc_sha)

    return {
        "checkpoint_dir": str(checkpoint_dir),
        "full_state_sha256_match": full_sha_match,
        "encoder_state_sha256_match": enc_sha_match,
        "encoder_updated_from_m0": encoder_updated_from_m0,
        "downstream_has_lm_head": has_lm_head,
        "downstream_pair_head_params": int(pair_head_params),
        "encoder_transfer_max_abs_hidden_diff": max_abs_hidden_diff,
        "reloaded_encoder_state_sha256": reloaded_enc_sha,
    }
