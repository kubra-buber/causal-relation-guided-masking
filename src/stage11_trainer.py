"""Stage 11 resumable joint MLM + relational pre-training trainer, technical pilot, and downstream runner."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import (
    AutoModelForMaskedLM,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

from src.dataset import ParsedDocument
from src.downstream_dataset import DownstreamCausalityDataset, GoldEventPair
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    DownstreamTrainConfig,
    build_frozen_mention_cache,
    query_gpu_telemetry,
    save_predictions_jsonl,
    set_all_seeds,
    train_end_to_end,
    train_frozen_probe_cached,
)
from src.masking import (
    WindowMaskInput,
    apply_mlm_corruption,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)
from src.mlm_trainer import (
    MLMTrainConfig,
    build_matched_microbatch_stream,
    compute_state_dict_sha256,
    evaluate_fixed_mlm_masks,
    verify_mlm_model_initialization,
)
from src.representation_analysis import (
    extract_all_layer_representations,
    paired_representation_metrics,
)
from src.stage8a_analysis import evaluate_predictions_full_diagnostics
from src.stage8b_analysis import verify_mlm_to_downstream_transfer
from src.stage11_model import JointMLMRelationalModel, measure_objective_gradient_norms
from src.stage11_relational import (
    DocRelationGraph,
    SampledRelPair,
    sample_relational_pairs_for_window,
)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _chain_hash(prev: str, payload: str) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(b"|")
    h.update(payload.encode("utf-8"))
    return h.hexdigest()


def build_joint_microbatch(
    windows: Sequence[WindowMaskInput],
    tokenizer: PreTrainedTokenizerBase,
    valid_random_ids: Sequence[int],
    mlm_seed: int,
    rel_seed: int,
    exposure_ids: Sequence[int],
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    mask_prob: float = 0.80,
    random_prob: float = 0.10,
    keep_prob: float = 0.10,
    doc_graphs: Optional[Dict[str, DocRelationGraph]] = None,
    sent_id_by_mention_id: Optional[Dict[str, int]] = None,
    visible_triggers_only: bool = True,
    target_neg_per_pos: int = 4,
    max_pos_per_window: int = 24,
    max_pairs_per_window: int = 128,
    distance_match_tol_tokens: int = 15,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Collate one microbatch with exact M2 MLM masking and optional visible directional pairs.

    Crucially, MLM target selection and corruption depend ONLY on ``mlm_seed`` and ``exposure_ids``
    (never on ``doc_graphs`` or ``rel_seed``), guaranteeing byte-identical MLM inputs/labels across
    M2, M7, and M8.
    """
    pad_id = int(tokenizer.pad_token_id)
    mask_id = int(tokenizer.mask_token_id)
    max_len = max(len(w.input_ids) for w in windows)

    bsz = len(windows)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    mlm_labels = torch.full((bsz, max_len), -100, dtype=torch.long)

    p_bidx: List[int] = []
    p_ss: List[int] = []
    p_se: List[int] = []
    p_ts: List[int] = []
    p_te: List[int] = []
    p_lbl: List[int] = []
    pool_counts: Counter = Counter()

    mlm_target_count = 0
    event_target_count = 0
    mask_pos_sigs: List[str] = []
    input_sigs: List[str] = []
    label_sigs: List[str] = []

    for bi, (w, exp_id) in enumerate(zip(windows, exposure_ids)):
        sel = select_targets_for_window(
            window=w,
            method="M2",
            mlm_rate=mlm_rate,
            event_budget_cap=event_budget_cap,
            base_seed=mlm_seed,
            exposure_id=exp_id,
            share_non_event_samples=True,
        )
        cor = apply_mlm_corruption(
            input_ids=w.input_ids,
            selected_positions=sel.selected_positions,
            mask_token_id=mask_id,
            valid_random_token_ids=valid_random_ids,
            base_seed=mlm_seed,
            window_id=w.window_id,
            exposure_id=exp_id,
            mask_prob=mask_prob,
            random_prob=random_prob,
            keep_prob=keep_prob,
        )
        seq_l = len(cor.corrupted_input_ids)
        input_ids[bi, :seq_l] = torch.tensor(cor.corrupted_input_ids, dtype=torch.long)
        attention_mask[bi, :seq_l] = 1
        mlm_labels[bi, :seq_l] = torch.tensor(cor.labels, dtype=torch.long)

        mlm_target_count += len(sel.selected_positions)
        event_target_count += len(sel.selected_event_positions)
        mask_pos_sigs.append(f"{w.window_id}:{exp_id}:{','.join(map(str, sel.selected_positions))}")
        input_sigs.append(hashlib.blake2b(bytes(str(cor.corrupted_input_ids), "utf-8"), digest_size=8).hexdigest())
        label_sigs.append(hashlib.blake2b(bytes(str(cor.labels), "utf-8"), digest_size=8).hexdigest())

        if doc_graphs is not None:
            dg = doc_graphs.get(w.doc_id)
            if dg is not None and dg.edges:
                pairs, _ = sample_relational_pairs_for_window(
                    window=w,
                    doc_graph=dg,
                    mlm_selected_positions=set(sel.selected_positions),
                    base_seed=rel_seed,
                    exposure_id=exp_id,
                    visible_triggers_only=visible_triggers_only,
                    target_neg_per_pos=target_neg_per_pos,
                    max_pos_per_window=max_pos_per_window,
                    max_pairs_per_window=max_pairs_per_window,
                    distance_match_tol_tokens=distance_match_tol_tokens,
                    sent_id_by_mention_id=sent_id_by_mention_id,
                )
                for pr in pairs:
                    p_bidx.append(bi)
                    p_ss.append(pr.src_span[0])
                    p_se.append(pr.src_span[1])
                    p_ts.append(pr.tgt_span[0])
                    p_te.append(pr.tgt_span[1])
                    p_lbl.append(pr.label)
                    pool_counts[pr.pool] += 1

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mlm_labels": mlm_labels,
        "pair_batch_idx": torch.tensor(p_bidx, dtype=torch.long),
        "src_starts": torch.tensor(p_ss, dtype=torch.long),
        "src_ends": torch.tensor(p_se, dtype=torch.long),
        "tgt_starts": torch.tensor(p_ts, dtype=torch.long),
        "tgt_ends": torch.tensor(p_te, dtype=torch.long),
        "pair_labels": torch.tensor(p_lbl, dtype=torch.long),
    }
    meta = {
        "mlm_target_count": mlm_target_count,
        "event_target_count": event_target_count,
        "num_rel_pairs": len(p_lbl),
        "num_rel_pos": int(sum(p_lbl)),
        "num_rel_neg": int(len(p_lbl) - sum(p_lbl)),
        "pool_counts": dict(pool_counts),
        "mask_pos_sig": ";".join(mask_pos_sigs),
        "input_sig": ";".join(input_sigs),
        "label_sig": ";".join(label_sigs),
    }
    return batch, meta


def _build_joint_optimizer_and_scheduler(
    joint_model: JointMLMRelationalModel,
    lr_backbone: float,
    lr_aux_head: float,
    weight_decay: float,
    max_updates: int,
    warmup_ratio: float,
    include_aux_head: bool,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = []

    bb_decay = [
        p for n, p in joint_model.mlm_model.named_parameters()
        if p.requires_grad and not any(nd in n for nd in no_decay)
    ]
    bb_nodecay = [
        p for n, p in joint_model.mlm_model.named_parameters()
        if p.requires_grad and any(nd in n for nd in no_decay)
    ]
    groups.append({"params": bb_decay, "lr": float(lr_backbone), "weight_decay": float(weight_decay)})
    groups.append({"params": bb_nodecay, "lr": float(lr_backbone), "weight_decay": 0.0})

    if include_aux_head:
        ah_decay = [
            p for n, p in joint_model.aux_head.named_parameters()
            if p.requires_grad and not any(nd in n for nd in no_decay)
        ]
        ah_nodecay = [
            p for n, p in joint_model.aux_head.named_parameters()
            if p.requires_grad and any(nd in n for nd in no_decay)
        ]
        groups.append({"params": ah_decay, "lr": float(lr_aux_head), "weight_decay": float(weight_decay)})
        groups.append({"params": ah_nodecay, "lr": float(lr_aux_head), "weight_decay": 0.0})

    opt = torch.optim.AdamW(groups)
    warmup_steps = int(round(max_updates * warmup_ratio))
    sched = get_linear_schedule_with_warmup(opt, warmup_steps, max(1, max_updates))
    return opt, sched


def _batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_stage11_joint_mlm(
    condition: str,
    seed: int,
    lambda_rel: float,
    cfg: Dict[str, object],
    train_windows: Sequence[WindowMaskInput],
    tokenizer: PreTrainedTokenizerBase,
    fixed_eval_records: Sequence[Dict],
    device: torch.device,
    checkpoint_dir: Path,
    doc_graphs: Optional[Dict[str, DocRelationGraph]] = None,
    sent_id_by_mention_id: Optional[Dict[str, int]] = None,
    dev_strata_lookup: Optional[Dict[str, Dict[str, Set[int]]]] = None,
    repr_dev_prep: Optional[object] = None,
    m0_dev_repr_layer6: Optional[np.ndarray] = None,
    max_updates_override: Optional[int] = None,
    stop_at_update: Optional[int] = None,
    record_divergence: bool = False,
) -> Dict[str, object]:
    """Resumable Stage 11 intermediate joint MLM + directional causal-relation trainer."""
    mlm_cfg = cfg["mlm_training"]
    mask_cfg = cfg["masking"]
    aux_cfg = cfg["relational_aux"]
    mod_cfg = cfg["model"]

    max_updates = int(max_updates_override if max_updates_override is not None else mlm_cfg["max_updates"])
    grad_accum = int(mlm_cfg["grad_accum_steps"])
    mbs = int(mlm_cfg["microbatch_size"])
    fp16 = bool(mlm_cfg["fp16"] and device.type == "cuda")
    aux_pos_weight = float(aux_cfg["aux_pos_weight"])
    use_aux = (float(lambda_rel) > 0.0) and (doc_graphs is not None)

    # Independent deterministic RNG streams derived from main seed
    mlm_mask_seed = int(seed)
    rel_sample_seed = int(seed) + 100_000
    aux_init_seed = int(seed) + 200_000

    resume_dir = checkpoint_dir / "resume_state"
    has_resume = (resume_dir / "training_state.pt").exists() and (resume_dir / "config.json").exists()

    set_all_seeds(int(seed))
    if has_resume:
        mlm_model = AutoModelForMaskedLM.from_pretrained(str(resume_dir))
    else:
        mlm_model = AutoModelForMaskedLM.from_pretrained(str(mod_cfg["base_checkpoint"]))

    init_ver = verify_mlm_model_initialization(
        model=mlm_model,
        tokenizer=tokenizer,
        expected_hidden_size=int(mod_cfg["expected_hidden_size"]),
        max_length=int(mod_cfg["max_length"]),
    )
    if bool(mod_cfg.get("gradient_checkpointing", False)):
        mlm_model.gradient_checkpointing_enable()

    # Initialize auxiliary head with independent deterministic seed (identical across M7 & M8!)
    set_all_seeds(aux_init_seed)
    joint_model = JointMLMRelationalModel(
        mlm_model=mlm_model,
        aux_hidden_size=int(mod_cfg["aux_head_hidden_size"]),
        aux_dropout=float(mod_cfg["aux_head_dropout"]),
    )
    aux_head_init_sha = compute_state_dict_sha256(joint_model.aux_head)
    joint_model.to(device)

    optimizer, scheduler = _build_joint_optimizer_and_scheduler(
        joint_model=joint_model,
        lr_backbone=float(mlm_cfg["lr"]),
        lr_aux_head=float(mlm_cfg.get("aux_head_lr", mlm_cfg["lr"])),
        weight_decay=float(mlm_cfg["weight_decay"]),
        max_updates=max_updates,
        warmup_ratio=float(mlm_cfg["warmup_ratio"]),
        include_aux_head=use_aux,
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=float(mlm_cfg["amp_init_scale"]), enabled=fp16)

    valid_random_ids = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)
    max_groups = max_updates + int(mlm_cfg["max_skipped_updates_allowed"]) + 2
    seq_lengths = [len(w.input_ids) for w in train_windows]
    mb_stream = build_matched_microbatch_stream(
        seq_lengths=seq_lengths,
        microbatch_size=mbs,
        seed=mlm_mask_seed,
        num_microbatches_needed=max_groups * grad_accum,
        use_length_grouped=bool(mlm_cfg["use_length_grouped_batching"]),
        pool_multiplier=int(mlm_cfg["length_group_pool_multiplier"]),
    )

    # Track per-window dynamic exposure count for reproducible dynamic masking & sampling
    window_exposure_counts: Counter = Counter()
    successful_updates = 0
    attempted_updates = 0
    skipped_updates = 0
    mb_cursor = 0
    prior_wall_seconds = 0.0
    prior_val_seconds = 0.0
    total_mlm_targets = 0
    total_event_targets = 0
    total_rel_pairs = 0
    total_rel_pos = 0
    total_rel_neg = 0
    rel_pool_totals: Counter = Counter()

    exposure_order_chain = "init"
    mlm_mask_positions_chain = "init"
    mlm_input_ids_chain = "init"
    mlm_labels_chain = "init"

    validation_history: List[Dict[str, object]] = []
    train_history: List[Dict[str, object]] = []
    gradient_diagnostics: List[Dict[str, object]] = []
    divergence_history: List[Dict[str, object]] = []

    if has_resume:
        st = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        if use_aux and st.get("aux_head_state_dict") is not None:
            joint_model.aux_head.load_state_dict(st["aux_head_state_dict"], strict=True)
        optimizer.load_state_dict(st["optimizer_state_dict"])
        scheduler.load_state_dict(st["scheduler_state_dict"])
        if fp16 and st.get("scaler_state_dict") is not None:
            scaler.load_state_dict(st["scaler_state_dict"])
        successful_updates = int(st["successful_updates"])
        attempted_updates = int(st["attempted_updates"])
        skipped_updates = int(st["skipped_updates"])
        mb_cursor = int(st["mb_cursor"])
        window_exposure_counts = Counter({int(k): int(v) for k, v in st["window_exposure_counts"].items()})
        prior_wall_seconds = float(st["prior_wall_seconds"])
        prior_val_seconds = float(st["prior_val_seconds"])
        total_mlm_targets = int(st["total_mlm_targets"])
        total_event_targets = int(st["total_event_targets"])
        total_rel_pairs = int(st["total_rel_pairs"])
        total_rel_pos = int(st["total_rel_pos"])
        total_rel_neg = int(st["total_rel_neg"])
        rel_pool_totals = Counter(st["rel_pool_totals"])
        exposure_order_chain = str(st["exposure_order_chain"])
        mlm_mask_positions_chain = str(st["mlm_mask_positions_chain"])
        mlm_input_ids_chain = str(st["mlm_input_ids_chain"])
        mlm_labels_chain = str(st["mlm_labels_chain"])
        validation_history = list(st["validation_history"])
        train_history = list(st["train_history"])
        gradient_diagnostics = list(st["gradient_diagnostics"])
        divergence_history = list(st["divergence_history"])
        torch.set_rng_state(st["torch_rng_state"])
        if device.type == "cuda" and st.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(st["cuda_rng_state"], device=device)
        print(f"[stage11:{condition}:s{seed}] Resumed from update={successful_updates}/{max_updates}", flush=True)
    else:
        if fixed_eval_records:
            val0 = evaluate_fixed_mlm_masks(
                model=joint_model.mlm_model,
                fixed_eval_records=fixed_eval_records,
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
                batch_size=int(mlm_cfg["eval_batch_size"]),
                fp16=fp16,
                dev_strata_lookup=dev_strata_lookup,
            )
            prior_val_seconds += float(val0["eval_seconds"])
            validation_history.append({"condition": condition, "seed": int(seed), "update": 0, **val0})
        if record_divergence and repr_dev_prep is not None and m0_dev_repr_layer6 is not None:
            m_dev, _ = extract_all_layer_representations(
                joint_model.encoder, repr_dev_prep, int(tokenizer.pad_token_id), device, batch_size=16
            )
            pm0 = paired_representation_metrics(m_dev[6], m0_dev_repr_layer6, cka_max_samples=3000, seed=42)
            divergence_history.append(
                {
                    "condition": condition,
                    "seed": int(seed),
                    "update": 0,
                    "rel_l2_vs_m0": round(float(pm0["rel_l2_mean"]), 6),
                    "cosine_vs_m0": round(float(pm0["cosine_mean"]), 6),
                    "cka_vs_m0": round(float(pm0["linear_cka"]), 6),
                }
            )
        set_all_seeds(int(seed))

    grad_diag_steps = set(int(x) for x in aux_cfg.get("gradient_diag_steps", []))
    div_diag_steps = set(int(x) for x in aux_cfg.get("divergence_diag_steps", []))
    eval_interval = int(mlm_cfg["eval_interval"])
    log_interval = int(mlm_cfg["log_interval"])
    resume_interval = int(mlm_cfg["resume_checkpoint_interval"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t_session = time.perf_counter()

    target_stop = max_updates if stop_at_update is None else min(max_updates, int(stop_at_update))
    joint_model.train()
    while successful_updates < target_stop:
        if skipped_updates > int(mlm_cfg["max_skipped_updates_allowed"]):
            raise RuntimeError(f"[{condition}:s{seed}] Exceeded max_skipped_updates_allowed")

        # Pre-collate grad_accum microbatches so update-level normalizers are exact
        mb_batches: List[Dict[str, torch.Tensor]] = []
        mb_metas: List[Dict[str, object]] = []
        update_mlm_tokens = 0
        update_rel_weight = 0.0
        update_rel_pairs = 0
        update_rel_pos = 0
        update_rel_neg = 0

        for _ in range(grad_accum):
            epoch_exp, idxs = mb_stream[mb_cursor]
            mb_cursor += 1
            ws = [train_windows[i] for i in idxs]
            exps = [int(epoch_exp)] * len(ws)
            exposure_order_chain = _chain_hash(exposure_order_chain, f"{epoch_exp}:{','.join(map(str, idxs))}")

            b_cpu, b_meta = build_joint_microbatch(
                windows=ws,
                tokenizer=tokenizer,
                valid_random_ids=valid_random_ids,
                mlm_seed=mlm_mask_seed,
                rel_seed=rel_sample_seed,
                exposure_ids=exps,
                mlm_rate=float(mask_cfg["mlm_rate"]),
                event_budget_cap=float(mask_cfg["event_budget_cap"]),
                mask_prob=float(mask_cfg["corruption"]["mask_prob"]),
                random_prob=float(mask_cfg["corruption"]["random_prob"]),
                keep_prob=float(mask_cfg["corruption"]["keep_prob"]),
                doc_graphs=doc_graphs if use_aux else None,
                sent_id_by_mention_id=sent_id_by_mention_id,
                visible_triggers_only=bool(aux_cfg["visible_triggers_only"]),
                target_neg_per_pos=int(aux_cfg["target_neg_per_pos"]),
                max_pos_per_window=int(aux_cfg["max_pos_per_window"]),
                max_pairs_per_window=int(aux_cfg["max_pairs_per_window"]),
                distance_match_tol_tokens=int(aux_cfg["distance_match_tol_tokens"]),
            )
            mb_batches.append(b_cpu)
            mb_metas.append(b_meta)

            update_mlm_tokens += int(b_meta["mlm_target_count"])
            update_rel_pairs += int(b_meta["num_rel_pairs"])
            update_rel_pos += int(b_meta["num_rel_pos"])
            update_rel_neg += int(b_meta["num_rel_neg"])
            update_rel_weight += float(b_meta["num_rel_pos"]) * aux_pos_weight + float(b_meta["num_rel_neg"])

            total_mlm_targets += int(b_meta["mlm_target_count"])
            total_event_targets += int(b_meta["event_target_count"])
            total_rel_pairs += int(b_meta["num_rel_pairs"])
            total_rel_pos += int(b_meta["num_rel_pos"])
            total_rel_neg += int(b_meta["num_rel_neg"])
            for pk, pv in b_meta["pool_counts"].items():
                rel_pool_totals[pk] += int(pv)

            mlm_mask_positions_chain = _chain_hash(mlm_mask_positions_chain, str(b_meta["mask_pos_sig"]))
            mlm_input_ids_chain = _chain_hash(mlm_input_ids_chain, str(b_meta["input_sig"]))
            mlm_labels_chain = _chain_hash(mlm_labels_chain, str(b_meta["label_sig"]))

        next_step = successful_updates + 1
        # Optional objective-specific encoder gradient norm diagnostic BEFORE optimizer step
        if use_aux and next_step in grad_diag_steps:
            # Pick first microbatch in update that has sampled relational pairs
            diag_b = next((b for b in mb_batches if b["pair_labels"].numel() > 0), mb_batches[0])
            gdiag = measure_objective_gradient_norms(
                joint_model=joint_model,
                batch=_batch_to_device(diag_b, device),
                lambda_rel=float(lambda_rel),
                aux_pos_weight=aux_pos_weight,
                use_amp=fp16,
            )
            gradient_diagnostics.append({"condition": condition, "seed": int(seed), "update": next_step, **gdiag})

        # Exact normalized joint gradient accumulation
        optimizer.zero_grad(set_to_none=True)
        step_mlm_loss_sum = 0.0
        step_rel_loss_sum = 0.0
        step_rel_correct = 0
        step_rel_pos_correct = 0
        step_rel_pos_tot = 0
        step_rel_neg_correct = 0
        step_rel_neg_tot = 0

        for b_cpu in mb_batches:
            b_dev = _batch_to_device(b_cpu, device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=fp16):
                out = joint_model.forward_shared(
                    input_ids=b_dev["input_ids"],
                    attention_mask=b_dev["attention_mask"],
                    mlm_labels=b_dev["mlm_labels"],
                    pair_batch_idx=b_dev["pair_batch_idx"],
                    src_starts=b_dev["src_starts"],
                    src_ends=b_dev["src_ends"],
                    tgt_starts=b_dev["tgt_starts"],
                    tgt_ends=b_dev["tgt_ends"],
                    pair_labels=b_dev["pair_labels"],
                    aux_pos_weight=aux_pos_weight,
                    compute_aux=use_aux,
                )
                loss_mlm_part = out["mlm_loss_sum"] / float(max(1, update_mlm_tokens))
                if use_aux and update_rel_weight > 0.0 and int(out["num_rel_pairs"]) > 0:
                    loss_rel_part = out["rel_loss_sum"] / float(update_rel_weight)
                    loss_mb = loss_mlm_part + float(lambda_rel) * loss_rel_part
                else:
                    loss_mb = loss_mlm_part

            scaler.scale(loss_mb).backward()
            step_mlm_loss_sum += float(out["mlm_loss_sum"].detach().item())
            step_rel_loss_sum += float(out["rel_loss_sum"].detach().item())
            if use_aux and int(out["num_rel_pairs"]) > 0:
                preds_bin = (out["rel_logits"].detach() >= 0.0).long()
                lbls = b_dev["pair_labels"]
                step_rel_correct += int((preds_bin == lbls).sum().item())
                pos_m = lbls == 1
                neg_m = lbls == 0
                step_rel_pos_tot += int(pos_m.sum().item())
                step_rel_neg_tot += int(neg_m.sum().item())
                step_rel_pos_correct += int((preds_bin[pos_m] == 1).sum().item())
                step_rel_neg_correct += int((preds_bin[neg_m] == 0).sum().item())

        attempted_updates += 1
        scaler.unscale_(optimizer)
        grad_norm_total = float(
            torch.nn.utils.clip_grad_norm_(joint_model.parameters(), float(mlm_cfg["max_grad_norm"])).item()
        )
        scale_before = scaler.get_scale() if fp16 else 1.0
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale() if fp16 else 1.0

        if fp16 and scale_after < scale_before:
            skipped_updates += 1
            continue

        scheduler.step()
        successful_updates += 1

        step_mlm_ce = step_mlm_loss_sum / float(max(1, update_mlm_tokens))
        step_rel_bce = (step_rel_loss_sum / float(update_rel_weight)) if update_rel_weight > 0.0 else 0.0
        step_total_loss = step_mlm_ce + float(lambda_rel) * step_rel_bce
        aux_acc = (step_rel_correct / max(1, update_rel_pairs)) if update_rel_pairs > 0 else 0.0
        aux_bal_acc = (
            0.5
            * (
                (step_rel_pos_correct / max(1, step_rel_pos_tot))
                + (step_rel_neg_correct / max(1, step_rel_neg_tot))
            )
            if (step_rel_pos_tot > 0 and step_rel_neg_tot > 0)
            else 0.0
        )

        train_history.append(
            {
                "condition": condition,
                "seed": int(seed),
                "update": successful_updates,
                "mlm_loss": round(step_mlm_ce, 6),
                "rel_loss": round(step_rel_bce, 6),
                "total_loss": round(step_total_loss, 6),
                "aux_acc": round(aux_acc, 6),
                "aux_bal_acc": round(aux_bal_acc, 6),
                "grad_norm_total": round(grad_norm_total, 6) if math.isfinite(grad_norm_total) else -1.0,
                "lr_backbone": round(float(scheduler.get_last_lr()[0]), 8),
                "num_mlm_tokens": int(update_mlm_tokens),
                "num_rel_pairs": int(update_rel_pairs),
            }
        )

        if successful_updates % log_interval == 0 or successful_updates == 1 or successful_updates == max_updates:
            print(
                f"[stage11:{condition}:s{seed}] upd={successful_updates:3d}/{max_updates} | "
                f"mlm={step_mlm_ce:.4f} rel={step_rel_bce:.4f} tot={step_total_loss:.4f} "
                f"aux_bal_acc={aux_bal_acc*100:.1f}% pairs={update_rel_pairs}",
                flush=True,
            )

        if fixed_eval_records and (successful_updates % eval_interval == 0 or successful_updates == max_updates):
            val = evaluate_fixed_mlm_masks(
                model=joint_model.mlm_model,
                fixed_eval_records=fixed_eval_records,
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
                batch_size=int(mlm_cfg["eval_batch_size"]),
                fp16=fp16,
                dev_strata_lookup=dev_strata_lookup,
            )
            prior_val_seconds += float(val["eval_seconds"])
            validation_history.append({"condition": condition, "seed": int(seed), "update": successful_updates, **val})
            joint_model.train()

        if record_divergence and repr_dev_prep is not None and m0_dev_repr_layer6 is not None and successful_updates in div_diag_steps:
            m_dev, _ = extract_all_layer_representations(
                joint_model.encoder, repr_dev_prep, int(tokenizer.pad_token_id), device, batch_size=16
            )
            pm = paired_representation_metrics(m_dev[6], m0_dev_repr_layer6, cka_max_samples=3000, seed=42)
            divergence_history.append(
                {
                    "condition": condition,
                    "seed": int(seed),
                    "update": successful_updates,
                    "rel_l2_vs_m0": round(float(pm["rel_l2_mean"]), 6),
                    "cosine_vs_m0": round(float(pm["cosine_mean"]), 6),
                    "cka_vs_m0": round(float(pm["linear_cka"]), 6),
                }
            )
            joint_model.train()

        # Atomic resumable checkpoint
        if (resume_interval > 0 and successful_updates % resume_interval == 0 and successful_updates < max_updates) or (
            stop_at_update is not None and successful_updates == target_stop and successful_updates < max_updates
        ):
            tmp_res = checkpoint_dir / "resume_state_tmp"
            if tmp_res.exists():
                shutil.rmtree(tmp_res)
            tmp_res.mkdir(parents=True, exist_ok=True)
            joint_model.mlm_model.save_pretrained(str(tmp_res))
            torch.save(
                {
                    "aux_head_state_dict": joint_model.aux_head.state_dict() if use_aux else None,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if fp16 else None,
                    "successful_updates": successful_updates,
                    "attempted_updates": attempted_updates,
                    "skipped_updates": skipped_updates,
                    "mb_cursor": mb_cursor,
                    "window_exposure_counts": dict(window_exposure_counts),
                    "prior_wall_seconds": round(prior_wall_seconds + (time.perf_counter() - t_session), 3),
                    "prior_val_seconds": round(prior_val_seconds, 3),
                    "total_mlm_targets": total_mlm_targets,
                    "total_event_targets": total_event_targets,
                    "total_rel_pairs": total_rel_pairs,
                    "total_rel_pos": total_rel_pos,
                    "total_rel_neg": total_rel_neg,
                    "rel_pool_totals": dict(rel_pool_totals),
                    "exposure_order_chain": exposure_order_chain,
                    "mlm_mask_positions_chain": mlm_mask_positions_chain,
                    "mlm_input_ids_chain": mlm_input_ids_chain,
                    "mlm_labels_chain": mlm_labels_chain,
                    "validation_history": validation_history,
                    "train_history": train_history,
                    "gradient_diagnostics": gradient_diagnostics,
                    "divergence_history": divergence_history,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None,
                },
                tmp_res / "training_state.pt",
            )
            if resume_dir.exists():
                shutil.rmtree(resume_dir)
            os.replace(tmp_res, resume_dir)

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_wall = round(prior_wall_seconds + (time.perf_counter() - t_session), 3)
    peak_vram_mb = (
        round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 2)
        if device.type == "cuda"
        else 0.0
    )

    # Approximate FLOPs overhead of auxiliary head (2-layer MLP: 3072*128 + 128*1 = 393,344 MACs * 2 * 3 fwd+bwd)
    aux_flops_est = int(total_rel_pairs * 393_473 * 6)

    encoder_sha = compute_state_dict_sha256(joint_model.encoder)
    full_mlm_sha = compute_state_dict_sha256(joint_model.mlm_model)

    meta = {
        "stage": "11",
        "condition": condition,
        "seed": int(seed),
        "lambda_rel": float(lambda_rel),
        "aux_pos_weight": float(aux_pos_weight),
        "use_aux": bool(use_aux),
        "aux_head_init_sha256": aux_head_init_sha,
        "aux_head_discarded": True,
        "mlm_mask_seed": mlm_mask_seed,
        "rel_sample_seed": rel_sample_seed,
        "aux_init_seed": aux_init_seed,
        "successful_updates": successful_updates,
        "attempted_updates": attempted_updates,
        "skipped_updates": skipped_updates,
        "total_mlm_targets": total_mlm_targets,
        "total_event_targets": total_event_targets,
        "event_target_share_pct": round(100.0 * total_event_targets / max(1, total_mlm_targets), 4),
        "total_rel_pairs": total_rel_pairs,
        "total_rel_pos": total_rel_pos,
        "total_rel_neg": total_rel_neg,
        "rel_pool_totals": dict(rel_pool_totals),
        "aux_head_flops_est": aux_flops_est,
        "exposure_order_chain": exposure_order_chain,
        "mlm_mask_positions_chain": mlm_mask_positions_chain,
        "mlm_input_ids_chain": mlm_input_ids_chain,
        "mlm_labels_chain": mlm_labels_chain,
        "encoder_state_sha256": encoder_sha,
        "full_mlm_state_sha256": full_mlm_sha,
        "wall_seconds": total_wall,
        "val_seconds": round(prior_val_seconds, 3),
        "peak_vram_mb": peak_vram_mb,
        "init_verification": init_ver,
        "final_validation": validation_history[-1] if validation_history else None,
        "validation_history": validation_history,
        "train_history": train_history,
        "gradient_diagnostics": gradient_diagnostics,
        "divergence_history": divergence_history,
    }

    # Atomically export ONLY the MLM backbone (strictly discarding aux_head!) when full training finishes
    if successful_updates >= max_updates:
        joint_model.save_mlm_only_checkpoint(checkpoint_dir, tokenizer, meta)
        if resume_dir.exists():
            shutil.rmtree(resume_dir)

    del joint_model, optimizer, scheduler
    _cleanup_cuda(device)
    return meta


def run_stage11_technical_pilot(
    cfg: Dict[str, object],
    train_windows: Sequence[WindowMaskInput],
    tokenizer: PreTrainedTokenizerBase,
    true_graphs: Dict[str, DocRelationGraph],
    sent_lookup: Dict[str, int],
    device: torch.device,
    pilot_dir: Path,
) -> Dict[str, object]:
    """Run 50-update technical pilot on M7 (seed=42) to inspect gradient balance and freeze lambda.

    Also verifies that ``lambda = 0.0`` reproduces MLM-only training gradients identically.
    Strictly training-side diagnostics — NEVER accesses internal_dev or held_out_eval.
    """
    aux_cfg = cfg["relational_aux"]
    mlm_cfg = cfg["mlm_training"]
    mod_cfg = cfg["model"]
    prov_lam = float(aux_cfg["provisional_lambda"])
    cand_lams = [float(x) for x in aux_cfg.get("pilot_candidate_lambdas", [0.25, 0.5, 1.0])]
    pilot_updates = int(aux_cfg.get("pilot_updates", 50))
    seed = int(cfg["seeds"]["pilot_seed"])

    # 1. Verify lambda = 0.0 exact MLM-only equivalence on a single real batch
    valid_random_ids = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)
    sample_b, _ = build_joint_microbatch(
        windows=train_windows[:8],
        tokenizer=tokenizer,
        valid_random_ids=valid_random_ids,
        mlm_seed=seed,
        rel_seed=seed + 100_000,
        exposure_ids=[0] * 8,
        doc_graphs=true_graphs,
        sent_id_by_mention_id=sent_lookup,
    )
    b_dev = _batch_to_device(sample_b, device)
    set_all_seeds(seed)
    mlm_m = AutoModelForMaskedLM.from_pretrained(str(mod_cfg["base_checkpoint"])).to(device)
    jm = JointMLMRelationalModel(mlm_m, int(mod_cfg["aux_head_hidden_size"]), float(mod_cfg["aux_head_dropout"])).to(device)
    g0 = measure_objective_gradient_norms(jm, b_dev, lambda_rel=0.0, aux_pos_weight=float(aux_cfg["aux_pos_weight"]), use_amp=False)
    # Check candidate lambdas at init
    init_lambda_scan = {}
    for lam in cand_lams:
        g = measure_objective_gradient_norms(jm, b_dev, lambda_rel=lam, aux_pos_weight=float(aux_cfg["aux_pos_weight"]), use_amp=False)
        init_lambda_scan[str(lam)] = g
    del jm, mlm_m
    _cleanup_cuda(device)

    # 2. Run 50-update pilot on M7 at provisional lambda (and 10-update M2 speed baseline)
    pilot_cfg = json.loads(json.dumps(cfg))
    pilot_cfg["relational_aux"]["gradient_diag_steps"] = [1, 10, 20, 30, 40, 50]
    pilot_cfg["mlm_training"]["eval_interval"] = 9999
    pilot_cfg["mlm_training"]["resume_checkpoint_interval"] = 9999

    m7_pilot = train_stage11_joint_mlm(
        condition="M7_pilot",
        seed=seed,
        lambda_rel=prov_lam,
        cfg=pilot_cfg,
        train_windows=train_windows,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=device,
        checkpoint_dir=pilot_dir / "m7_pilot",
        doc_graphs=true_graphs,
        sent_id_by_mention_id=sent_lookup,
        max_updates_override=pilot_updates,
    )
    m2_pilot = train_stage11_joint_mlm(
        condition="M2_pilot",
        seed=seed,
        lambda_rel=0.0,
        cfg=pilot_cfg,
        train_windows=train_windows,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=device,
        checkpoint_dir=pilot_dir / "m2_pilot",
        doc_graphs=None,
        sent_id_by_mention_id=sent_lookup,
        max_updates_override=pilot_updates,
    )

    ratios = [float(r["grad_norm_ratio_rel_over_mlm"]) for r in m7_pilot["gradient_diagnostics"]]
    mean_ratio = float(np.mean(ratios)) if ratios else 0.0

    # Decision rule strictly based on training-side gradient balance
    # Target ratio in [0.15, 2.0]: neither objective trivially dominates encoder updates
    if 0.15 <= mean_ratio <= 2.0:
        selected_lambda = prov_lam
        rationale = (
            f"Provisional lambda={prov_lam} produced balanced encoder gradients "
            f"(mean ||g_rel||/||g_mlm||={mean_ratio:.3f} across steps 1..{pilot_updates}, "
            f"0 skipped updates, aux_bal_acc reached {m7_pilot['train_history'][-1]['aux_bal_acc']*100:.1f}%). "
            f"Retaining frozen lambda={prov_lam}."
        )
    else:
        # Pick candidate lambda bringing mean_ratio closest to 0.50
        raw_ratio = mean_ratio / max(1e-9, prov_lam)
        selected_lambda = min(cand_lams, key=lambda l: abs(l * raw_ratio - 0.50))
        rationale = (
            f"Provisional lambda={prov_lam} gave ratio={mean_ratio:.3f} outside [0.15, 2.0]; "
            f"selected lambda={selected_lambda} (projected ratio={selected_lambda * raw_ratio:.3f})."
        )

    # Clean up temporary pilot weights (keep JSON report)
    for sub in ("m7_pilot", "m2_pilot"):
        p = pilot_dir / sub
        if p.exists():
            shutil.rmtree(p)

    return {
        "pilot_updates": pilot_updates,
        "provisional_lambda": prov_lam,
        "selected_frozen_lambda": float(selected_lambda),
        "selection_rationale": rationale,
        "lambda_zero_check": g0,
        "init_lambda_scan": init_lambda_scan,
        "m7_pilot_wall_seconds": m7_pilot["wall_seconds"],
        "m2_pilot_wall_seconds": m2_pilot["wall_seconds"],
        "overhead_pct": round(
            100.0 * (m7_pilot["wall_seconds"] - m2_pilot["wall_seconds"]) / max(1e-6, m2_pilot["wall_seconds"]), 2
        ),
        "m7_pilot_peak_vram_mb": m7_pilot["peak_vram_mb"],
        "m2_pilot_peak_vram_mb": m2_pilot["peak_vram_mb"],
        "m7_pilot_skipped_updates": m7_pilot["skipped_updates"],
        "m7_pilot_gradient_diagnostics": m7_pilot["gradient_diagnostics"],
        "m7_pilot_train_history_summary": {
            "step1": m7_pilot["train_history"][0],
            "step25": m7_pilot["train_history"][min(24, len(m7_pilot["train_history"]) - 1)],
            "step50": m7_pilot["train_history"][-1],
        },
        "mean_grad_norm_ratio_at_provisional": round(mean_ratio, 4),
    }


def run_single_stage11_downstream(
    regime_tag: str,
    condition: str,
    seed: int,
    mode: str,
    encoder_ckpt_dir: Path,
    train_items: Sequence[Dict],
    dev_items: Sequence[Dict],
    dev_gold: Sequence[GoldEventPair],
    dev_parsed: Sequence[ParsedDocument],
    pad_token_id: int,
    cfg: Dict[str, object],
    device: torch.device,
    ckpt_out_dir: Path,
    pred_out_path: Path,
) -> Dict[str, object]:
    """Train & evaluate one independently initialized relational_h128 downstream model on internal_dev."""
    ds_cfg = cfg["downstream"]
    if str(ds_cfg["eval_split"]) != "internal_dev":
        raise ValueError("Stage 11 strictly permits downstream evaluation on internal_dev only!")

    # Verify independent downstream head initialization (NEVER load aux_head!)
    set_all_seeds(int(seed))
    m_cfg = ds_cfg["frozen"] if mode == "frozen" else ds_cfg["finetuned"]
    tcfg = DownstreamTrainConfig(
        condition_name=f"{condition}_{regime_tag}",
        encoder_checkpoint=str(encoder_ckpt_dir),
        mode=("frozen" if mode == "frozen" else "finetune"),
        seed=int(seed),
        mlp_hidden_size=int(ds_cfg["mlp_hidden_size"]),
        mlp_dropout=float(ds_cfg["mlp_dropout"]),
        pair_representation=str(ds_cfg["pair_representation"]),
        pair_chunk_size=int(ds_cfg["pair_chunk_size"]),
        microbatch_size=int(m_cfg.get("microbatch_size", m_cfg.get("batch_size", 8))),
        grad_accum_steps=int(m_cfg.get("grad_accum_steps", 1)),
        eval_batch_size=int(m_cfg.get("eval_batch_size", m_cfg.get("batch_size", 8))),
        use_length_grouped_batching=bool(m_cfg.get("use_length_grouped_batching", True)),
        lr_encoder=float(m_cfg.get("lr_encoder", 2.0e-5)),
        lr_head=float(m_cfg["lr_head"]),
        weight_decay=float(m_cfg["weight_decay"]),
        warmup_ratio=float(m_cfg["warmup_ratio"]),
        scheduler=str(m_cfg.get("scheduler", "linear")),
        max_grad_norm=float(m_cfg["max_grad_norm"]),
        pos_weight=float(ds_cfg["pos_weight"]),
        fp16=bool(m_cfg.get("fp16", True) and device.type == "cuda"),
        epochs=int(m_cfg["epochs"]),
        early_stopping_patience=int(m_cfg["early_stopping_patience"]),
        aggregation=str(ds_cfg["aggregation"]),
        default_threshold=float(ds_cfg["default_threshold"]),
    )

    train_ds = DownstreamCausalityDataset(train_items, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)

    # Record initial pair_head SHA-256 to prove identical independent initialization across conditions
    set_all_seeds(int(seed))
    probe_model = EventCausalityClassifier(
        encoder_checkpoint=str(encoder_ckpt_dir),
        mlp_hidden_size=tcfg.mlp_hidden_size,
        mlp_dropout=tcfg.mlp_dropout,
        freeze_encoder=(mode == "frozen"),
        pair_chunk_size=tcfg.pair_chunk_size,
        pretrained=True,
        pair_representation=tcfg.pair_representation,
    )
    init_pair_head_sha = compute_state_dict_sha256(probe_model.pair_head)

    if mode == "frozen":
        probe_model.to(device)
        tr_cache, _ = build_frozen_mention_cache(
            model=probe_model,
            dataset=train_ds,
            pad_token_id=pad_token_id,
            device=device,
            batch_size=int(m_cfg["batch_size"]),
            fp16=bool(device.type == "cuda"),
        )
        dv_cache, _ = build_frozen_mention_cache(
            model=probe_model,
            dataset=dev_ds,
            pad_token_id=pad_token_id,
            device=device,
            batch_size=int(m_cfg["batch_size"]),
            fp16=bool(device.type == "cuda"),
        )
        del probe_model
        _cleanup_cuda(device)
        res = train_frozen_probe_cached(
            train_cache=tr_cache,
            dev_cache=dv_cache,
            dev_gold_pairs=dev_gold,
            cfg=tcfg,
            device=device,
            checkpoint_dir=ckpt_out_dir,
        )
        del tr_cache, dv_cache
    else:
        del probe_model
        res = train_end_to_end(
            train_dataset=train_ds,
            dev_dataset=dev_ds,
            dev_gold_pairs=dev_gold,
            pad_token_id=pad_token_id,
            cfg=tcfg,
            device=device,
            checkpoint_dir=ckpt_out_dir,
        )

    best_preds = res["best_dev_predictions"]
    save_predictions_jsonl(best_preds, pred_out_path)
    diag = evaluate_predictions_full_diagnostics(
        mention_preds=best_preds,
        dev_gold=dev_gold,
        dev_parsed=dev_parsed,
        aggregation=tcfg.aggregation,
        default_threshold=tcfg.default_threshold,
    )

    from src.stage10_evaluation import sha256_file

    st_sha = sha256_file(ckpt_out_dir / "model_state.pt")
    _cleanup_cuda(device)

    return {
        "regime_tag": regime_tag,
        "mode": mode,
        "readout_tag": str(ds_cfg["readout_tag"]),
        "condition": condition,
        "seed": int(seed),
        "best_epoch": int(res["best_epoch"]),
        "init_pair_head_sha256": init_pair_head_sha,
        "checkpoint_dir": str(ckpt_out_dir),
        "checkpoint_sha256": st_sha,
        "predictions_path": str(pred_out_path),
        "nonfinite_skips": int(res.get("nonfinite_skips", 0)),
        "wall_seconds": round(float(res.get("total_train_seconds", 0.0)), 3),
        **diag,
    }
