"""Stage 9A core engine: resumable 3,000-update milestone MLM training, exposure & proximity diagnostics,
Layer-6 representation/parameter distances, Probe A/B/C, and training-budget interaction analysis."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, PreTrainedTokenizerBase

from src.causal_pair_masking import (
    CausalPairMLMCollator,
    MatchedShuffledGraph,
    WindowCausalGraph,
    build_partner_visibility_mlm_diagnostic,
)
from src.collator import CausalGuidedMLMCollator, FixedEvalMLMCollator
from src.dataset import ParsedDocument, load_parsed_documents
from src.diagnostic_probes import (
    _aggregate_event_level_embeddings,
    _best_f1_and_at_05,
    _build_pair_subset_indices,
    _exact_auroc,
    _extract_split_layer_mention_embeddings,
    _materialize_pair_features,
    fit_l2_logistic_regression,
)
from src.downstream_dataset import GoldEventPair, load_downstream_jsonl_items, load_gold_event_pairs
from src.downstream_trainer import query_gpu_telemetry, set_all_seeds
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
)
from src.masking import (
    WindowMaskInput,
    apply_mlm_corruption,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)
from src.causal_pair_masking import select_causal_pair_targets_for_window
from src.mlm_trainer import (
    MLMTrainConfig,
    build_matched_microbatch_stream,
    build_mlm_optimizer_and_scheduler,
    compute_mlm_loss_sum,
    compute_state_dict_sha256,
    evaluate_fixed_mlm_masks,
    verify_mlm_model_initialization,
)
from src.representation_analysis import (
    _load_encoder_only,
    extract_all_layer_representations,
    paired_representation_metrics,
    prepare_unmasked_windows_for_repr,
)
from src.stage8b_analysis import verify_mlm_to_downstream_transfer
from src.stage8b_audit import _evaluate_partner_visibility_single


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def atomic_save_mlm_checkpoint(
    save_dir: Path,
    model: nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    metadata: Dict[str, object],
    training_state: Optional[Dict[str, object]] = None,
) -> Tuple[float, str, str]:
    """Atomically save HF MLM checkpoint, SHA-256 verified metadata JSON, and optional resume state."""
    t0 = time.perf_counter()
    save_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = save_dir.parent / f".tmp_{save_dir.name}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(tmp_dir)
    tokenizer.save_pretrained(tmp_dir)
    full_sha = compute_state_dict_sha256(model)
    enc_sha = compute_state_dict_sha256(model.roberta) if hasattr(model, "roberta") else ""
    meta_out = dict(metadata)
    meta_out["saved_full_state_sha256"] = full_sha
    meta_out["saved_encoder_state_sha256"] = enc_sha
    (tmp_dir / "mlm_checkpoint_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    if training_state is not None:
        torch.save(training_state, tmp_dir / "training_state.pt")

    if save_dir.exists():
        backup_dir = save_dir.parent / f".old_{save_dir.name}_{os.getpid()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.rename(save_dir, backup_dir)
        os.rename(tmp_dir, save_dir)
        shutil.rmtree(backup_dir)
    else:
        os.rename(tmp_dir, save_dir)

    return round(time.perf_counter() - t0, 3), full_sha, enc_sha


class ResumableAuditState:
    """Lightweight serializable training-time parity & masking audit state for exact resumption."""

    def __init__(self, method: str) -> None:
        self.method = method
        self.counters: Dict[str, int] = {
            "total_microbatches": 0,
            "total_windows": 0,
            "total_padded_tokens": 0,
            "total_input_tokens": 0,
            "total_eligible_tokens": 0,
            "total_mlm_targets": 0,
            "total_event_targets": 0,
            "total_true_causal_tokens": 0,
            "total_other_event_tokens": 0,
            "total_partial_event_tokens": 0,
            "total_non_event_tokens": 0,
            "total_shuffled_participant_tokens": 0,
            "total_masked_corrupted": 0,
            "total_random_corrupted": 0,
            "total_kept_unchanged": 0,
            "total_complete_triggers_selected": 0,
            "special_token_violations": 0,
            "padding_violations": 0,
            "duplicate_position_violations": 0,
            "budget_violations": 0,
            "partial_trigger_violations": 0,
            "schema_leakage_violations": 0,
            "coordinated_pairs": 0,
            "protected_positions": 0,
            "protection_blocks": 0,
            "lookahead_blocks": 0,
            "unbanned_causal_fb_tokens": 0,
            "g1_fallback_pairs": 0,
        }
        # Chained SHA-256 digests updated per microbatch so exact state serializes cleanly to JSON/pt!
        self.exposure_order_chain = "0" * 64
        self.event_quota_chain = "0" * 64
        self.non_event_chain = "0" * 64

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "counters": dict(self.counters),
            "exposure_order_chain": self.exposure_order_chain,
            "event_quota_chain": self.event_quota_chain,
            "non_event_chain": self.non_event_chain,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "ResumableAuditState":
        obj = cls(str(data["method"]))
        obj.counters.update({k: int(v) for k, v in data["counters"].items()})  # type: ignore[union-attr]
        obj.exposure_order_chain = str(data["exposure_order_chain"])
        obj.event_quota_chain = str(data["event_quota_chain"])
        obj.non_event_chain = str(data["non_event_chain"])
        return obj

    def record_microbatch(
        self,
        batch: Dict[str, object],
        diag,
        windows: Sequence[WindowMaskInput],
        exposure_epoch: int,
        pair_diags=None,
    ) -> None:
        if set(batch.keys()) != {"input_ids", "attention_mask", "labels"}:
            self.counters["schema_leakage_violations"] += 1
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = batch["labels"]
        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(attention_mask, torch.Tensor)
        assert isinstance(labels, torch.Tensor)

        self.counters["total_microbatches"] += 1
        self.counters["total_windows"] += int(input_ids.shape[0])
        self.counters["total_padded_tokens"] += int(input_ids.numel())
        self.counters["total_input_tokens"] += int(attention_mask.sum().item())

        pad_mask = attention_mask == 0
        if bool((labels[pad_mask] != -100).any().item()):
            self.counters["padding_violations"] += int((labels[pad_mask] != -100).sum().item())

        h_ord = hashlib.sha256(self.exposure_order_chain.encode("utf-8"))
        h_eq = hashlib.sha256(self.event_quota_chain.encode("utf-8"))
        h_ne = hashlib.sha256(self.non_event_chain.encode("utf-8"))

        mb_id = self.counters["total_microbatches"]
        for bi, (w, sel, corr) in enumerate(zip(windows, diag.selections, diag.corruptions)):
            h_ord.update(f"{mb_id}:{bi}:{exposure_epoch}:{w.window_id}\n".encode("utf-8"))
            h_eq.update(f"{w.window_id}:{exposure_epoch}:{sel.common_event_quota_E}:{len(sel.selected_event_positions)}\n".encode("utf-8"))
            h_ne.update(f"{w.window_id}:{exposure_epoch}:{sel.selected_non_event_positions}\n".encode("utf-8"))

            n_sel = len(sel.selected_positions)
            self.counters["total_eligible_tokens"] += sel.num_eligible
            self.counters["total_mlm_targets"] += n_sel
            self.counters["total_event_targets"] += sel.num_true_causal_tokens + sel.num_other_event_tokens
            self.counters["total_true_causal_tokens"] += sel.num_true_causal_tokens
            self.counters["total_other_event_tokens"] += sel.num_other_event_tokens
            self.counters["total_partial_event_tokens"] += sel.num_partial_event_tokens
            self.counters["total_non_event_tokens"] += sel.num_non_event_tokens
            self.counters["total_shuffled_participant_tokens"] += sel.num_shuffled_participant_tokens
            self.counters["total_masked_corrupted"] += corr.num_masked
            self.counters["total_random_corrupted"] += corr.num_random
            self.counters["total_kept_unchanged"] += corr.num_kept
            self.counters["total_complete_triggers_selected"] += sel.num_complete_triggers_selected

            if len(set(sel.selected_positions)) != n_sel:
                self.counters["duplicate_position_violations"] += 1
            if n_sel != sel.total_budget_B:
                self.counters["budget_violations"] += 1
            if self.method in ("M2", "M3", "M4", "M5", "M6") and sel.num_partial_trigger_selections > 0:
                self.counters["partial_trigger_violations"] += sel.num_partial_trigger_selections
            for p in sel.selected_positions:
                if w.special_tokens_mask[p] != 0:
                    self.counters["special_token_violations"] += 1

        if pair_diags is not None:
            for pd in pair_diags:
                self.counters["coordinated_pairs"] += len(pd.coordinated_pairs)
                self.counters["protected_positions"] += len(pd.protected_positions)
                self.counters["protection_blocks"] += pd.num_protection_blocks
                self.counters["lookahead_blocks"] += pd.num_quota_lookahead_blocks
                self.counters["unbanned_causal_fb_tokens"] += pd.num_unbanned_causal_fill_tokens
                self.counters["g1_fallback_pairs"] += pd.g1_fallback_pairs_selected

        self.exposure_order_chain = h_ord.hexdigest()
        self.event_quota_chain = h_eq.hexdigest()
        self.non_event_chain = h_ne.hexdigest()

    def summarize(self, num_train_windows: int) -> Dict[str, object]:
        c = self.counters
        t = max(1, c["total_mlm_targets"])
        ct = max(1, c["total_masked_corrupted"] + c["total_random_corrupted"] + c["total_kept_unchanged"])
        return {
            "method": self.method,
            **c,
            "passes_over_train_windows": round(c["total_windows"] / max(1, num_train_windows), 4),
            "padding_overhead_pct": round(100.0 * (1.0 - c["total_input_tokens"] / max(1, c["total_padded_tokens"])), 4),
            "realized_mlm_rate_pct": round(100.0 * c["total_mlm_targets"] / max(1, c["total_eligible_tokens"]), 4),
            "event_target_share_pct": round(100.0 * c["total_event_targets"] / t, 4),
            "true_causal_target_share_pct": round(100.0 * c["total_true_causal_tokens"] / t, 4),
            "other_event_target_share_pct": round(100.0 * c["total_other_event_tokens"] / t, 4),
            "non_event_target_share_pct": round(100.0 * c["total_non_event_tokens"] / t, 4),
            "shuffled_participant_target_share_pct": round(100.0 * c["total_shuffled_participant_tokens"] / t, 4),
            "corruption_mask_pct": round(100.0 * c["total_masked_corrupted"] / ct, 4),
            "corruption_random_pct": round(100.0 * c["total_random_corrupted"] / ct, 4),
            "corruption_keep_pct": round(100.0 * c["total_kept_unchanged"] / ct, 4),
            "exposure_order_chain": self.exposure_order_chain,
            "event_quota_chain": self.event_quota_chain,
            "non_event_chain": self.non_event_chain,
        }


def train_stage9a_trajectory(
    cfg: MLMTrainConfig,
    milestones: Sequence[int],
    resume_interval: int,
    train_windows: Sequence[WindowMaskInput],
    tokenizer: PreTrainedTokenizerBase,
    fixed_eval_records: Sequence[Dict],
    device: torch.device,
    method_ckpt_root: Path,
    shuffled_causal_map: Optional[Dict[str, Set[str]]] = None,
    graphs_by_wid: Optional[Dict[str, WindowCausalGraph]] = None,
    matched_shuffled_graphs: Optional[Dict[str, MatchedShuffledGraph]] = None,
    dev_strata_lookup: Optional[Dict[str, Dict[str, Set[int]]]] = None,
    dataset_hashes: Optional[Dict[str, str]] = None,
    stop_at_update: Optional[int] = None,
) -> Dict[str, object]:
    """Train one Stage 9A condition (M1–M6) along a common 3,000-update trajectory with atomic resumption."""
    method = cfg.method
    milestones_set = set(int(m) for m in milestones)
    method_ckpt_root.mkdir(parents=True, exist_ok=True)
    resume_dir = method_ckpt_root / "_resume_latest"

    # Determine if final target is already completed
    target_stop = cfg.max_updates if stop_at_update is None else min(cfg.max_updates, int(stop_at_update))
    final_ms_dir = method_ckpt_root / f"step_{target_stop:04d}"
    summary_path = method_ckpt_root / "trajectory_record.json"
    if stop_at_update is None and summary_path.exists() and all(
        (method_ckpt_root / f"step_{m:04d}" / "mlm_checkpoint_meta.json").exists() for m in milestones
    ):
        print(f"[mlm9a:{method}] Full trajectory (milestones {list(milestones)}) already verified; reusing.", flush=True)
        return json.loads(summary_path.read_text(encoding="utf-8"))

    # Check for existing resumable state (either _resume_latest or latest saved milestone with training_state.pt)
    resume_from: Optional[Path] = None
    if (resume_dir / "training_state.pt").exists() and (resume_dir / "mlm_checkpoint_meta.json").exists():
        resume_from = resume_dir
    else:
        for m in sorted(milestones, reverse=True):
            cand = method_ckpt_root / f"step_{m:04d}"
            if (cand / "training_state.pt").exists() and (cand / "mlm_checkpoint_meta.json").exists():
                resume_from = cand
                break

    set_all_seeds(cfg.seed)
    if resume_from is not None:
        model = AutoModelForMaskedLM.from_pretrained(str(resume_from))
        meta_prev = json.loads((resume_from / "mlm_checkpoint_meta.json").read_text(encoding="utf-8"))
        init_verification = meta_prev["init_verification"]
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

    if method in ("M1", "M2", "M3", "M4"):
        collator = CausalGuidedMLMCollator(
            tokenizer=tokenizer,
            method=method,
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
    else:
        assert graphs_by_wid is not None
        collator = CausalPairMLMCollator(
            tokenizer=tokenizer,
            graphs_by_wid=graphs_by_wid,
            method=method,
            mlm_rate=cfg.mlm_rate,
            event_budget_cap=cfg.event_budget_cap,
            base_seed=cfg.seed,
            exposure_id=0,
            matched_shuffled_graphs=matched_shuffled_graphs,
            share_non_event_samples=cfg.share_non_event_samples,
            mask_prob=cfg.mask_prob,
            random_prob=cfg.random_prob,
            keep_prob=cfg.keep_prob,
            record_diagnostics=True,
            return_diagnostics=False,
        )

    max_groups = cfg.max_updates + cfg.max_skipped_updates_allowed + 4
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
    milestone_records: Dict[str, Dict[str, object]] = {}
    audit = ResumableAuditState(method=method)
    elapsed_prior_seconds = 0.0
    total_val_seconds = 0.0
    total_ckpt_seconds = 0.0

    if resume_from is not None:
        state = torch.load(resume_from / "training_state.pt", map_location="cpu", weights_only=False)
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
        milestone_records = dict(state.get("milestone_records", {}))
        elapsed_prior_seconds = float(state.get("elapsed_seconds", 0.0))
        total_val_seconds = float(state.get("total_val_seconds", 0.0))
        total_ckpt_seconds = float(state.get("total_ckpt_seconds", 0.0))
        audit = ResumableAuditState.from_dict(state["audit_state"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device=device)
        print(
            f"[mlm9a:{method}] Resumed from {resume_from} at update={successful_updates}/{target_stop} "
            f"(mb_cursor={mb_cursor}, skips={skipped_updates})",
            flush=True,
        )

    # Step-0 fixed dev validation (only when starting fresh)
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
        validation_history.append({"method": method, "update": 0, "lr": 0.0, **val0})
        print(
            f"[mlm9a:{method}] update=   0/{cfg.max_updates} | "
            f"dev_CE={val0['mean_ce']:.4f} dev_acc={val0['accuracy']*100:.2f}% "
            f"ppl={val0['masked_token_perplexity']:.2f}",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_run_start = time.perf_counter()
    peak_temp_c: Optional[float] = None
    peak_power_w: Optional[float] = None
    if resume_from is None:
        set_all_seeds(cfg.seed)

    def _build_resume_state_dict() -> Dict[str, object]:
        return {
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "successful_updates": successful_updates,
            "attempted_updates": attempted_updates,
            "skipped_updates": skipped_updates,
            "mb_cursor": mb_cursor,
            "validation_history": validation_history,
            "train_step_history": train_step_history,
            "milestone_records": milestone_records,
            "elapsed_seconds": elapsed_prior_seconds + (time.perf_counter() - t_run_start),
            "total_val_seconds": total_val_seconds,
            "total_ckpt_seconds": total_ckpt_seconds,
            "audit_state": audit.to_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": (torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None),
        }

    model.train()
    while successful_updates < target_stop:
        model.train()
        if skipped_updates > cfg.max_skipped_updates_allowed:
            raise RuntimeError(f"[{method}] Exceeded max_skipped_updates_allowed={cfg.max_skipped_updates_allowed}")

        t_step0 = time.perf_counter()
        group_batches: List[Tuple[Dict[str, object], int]] = []
        t_total = 0
        for g_idx in range(cfg.grad_accum_steps):
            ep, win_indices = mb_stream[mb_cursor + g_idx]
            mb_windows = [train_windows[idx] for idx in win_indices]
            collator.set_epoch(ep)
            raw_mb = collator(mb_windows)
            diag = collator.last_batch_diagnostics
            pdiags = getattr(collator, "last_pair_diagnostics", None)
            assert diag is not None
            audit.record_microbatch(raw_mb, diag, mb_windows, exposure_epoch=ep, pair_diags=pdiags)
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
                loss_sum, _ = compute_mlm_loss_sum(model, input_ids, attention_mask, labels)
                scaled_loss = loss_sum / float(t_total)
            if not bool(torch.isfinite(loss_sum).item()):
                nonfinite_loss = True
                break
            group_loss_sum += float(loss_sum.detach().item())
            if use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        attempted_updates += 1
        step_succeeded = False
        grad_norm_val = float("nan")

        if nonfinite_loss:
            optimizer.zero_grad(set_to_none=True)
            skipped_updates += 1
        elif use_amp:
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            grad_norm_val = float(grad_norm.item()) if torch.isfinite(grad_norm) else float("nan")
            scale_before = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            scale_after = float(scaler.get_scale())
            if scale_after < scale_before:
                skipped_updates += 1
            else:
                scheduler.step()
                step_succeeded = True
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            grad_norm_val = float(grad_norm.item()) if torch.isfinite(grad_norm) else float("nan")
            optimizer.step()
            scheduler.step()
            step_succeeded = True

        if step_succeeded:
            successful_updates += 1
            mean_train_loss = group_loss_sum / max(1, t_total)
            lr_now = float(scheduler.get_last_lr()[0])
            dt_step = time.perf_counter() - t_step0
            train_step_history.append(
                {
                    "method": method,
                    "update": successful_updates,
                    "train_loss": round(mean_train_loss, 6),
                    "lr": lr_now,
                    "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
                    "targets_in_update": t_total,
                    "step_seconds": round(dt_step, 4),
                }
            )
            if successful_updates % cfg.log_interval == 0 or successful_updates in milestones_set:
                telem = query_gpu_telemetry()
                if telem.get("gpu_temperature_c") is not None:
                    tc = float(telem["gpu_temperature_c"])
                    peak_temp_c = tc if peak_temp_c is None else max(peak_temp_c, tc)
                if telem.get("gpu_power_draw_w") is not None:
                    pw = float(telem["gpu_power_draw_w"])
                    peak_power_w = pw if peak_power_w is None else max(peak_power_w, pw)
                print(
                    f"[mlm9a:{method}] upd={successful_updates:4d}/{cfg.max_updates} | "
                    f"train_CE={mean_train_loss:.4f} lr={lr_now:.2e} gn={grad_norm_val:.2f} "
                    f"({dt_step:.2f}s/upd)",
                    flush=True,
                )

            # Fixed dev evaluation every eval_interval (250) and at milestones
            if fixed_eval_records and (
                successful_updates % cfg.eval_interval == 0 or successful_updates in milestones_set
            ):
                val = evaluate_fixed_mlm_masks(
                    model=model,
                    fixed_eval_records=fixed_eval_records,
                    pad_token_id=int(tokenizer.pad_token_id),
                    device=device,
                    batch_size=cfg.eval_batch_size,
                    fp16=cfg.fp16,
                    dev_strata_lookup=dev_strata_lookup,
                )
                model.train()
                total_val_seconds += float(val["eval_seconds"])
                val_row = {"method": method, "update": successful_updates, "lr": lr_now, **val}
                validation_history.append(val_row)
                c_acc = val["stratified"]["true_causal_trigger"]["accuracy"] * 100.0 if val["stratified"] else 0.0
                o_acc = val["stratified"]["other_event_trigger"]["accuracy"] * 100.0 if val["stratified"] else 0.0
                print(
                    f"[mlm9a:{method}] EVAL upd={successful_updates:4d} | "
                    f"dev_CE={val['mean_ce']:.4f} acc={val['accuracy']*100:.2f}% "
                    f"causal={c_acc:.2f}% other={o_acc:.2f}%",
                    flush=True,
                )

            # Atomic milestone checkpoint save (500, 1500, 3000)
            if successful_updates in milestones_set:
                ms_dir = method_ckpt_root / f"step_{successful_updates:04d}"
                audit_snap = audit.summarize(len(train_windows))
                ms_meta = {
                    "stage": "9A",
                    "method": method,
                    "seed": cfg.seed,
                    "milestone_update": successful_updates,
                    "max_updates": cfg.max_updates,
                    "base_checkpoint": cfg.base_checkpoint,
                    "successful_updates": successful_updates,
                    "attempted_updates": attempted_updates,
                    "skipped_updates": skipped_updates,
                    "lr_at_milestone": lr_now,
                    "config": asdict(cfg),
                    "init_verification": init_verification,
                    "dataset_hashes": dataset_hashes or {},
                    "training_audit": audit_snap,
                    "validation_at_milestone": validation_history[-1] if validation_history else None,
                }
                # Include resume state on milestones when training continues, or always at target_stop
                save_sec, f_sha, e_sha = atomic_save_mlm_checkpoint(
                    ms_dir, model, tokenizer, ms_meta, training_state=None
                )
                total_ckpt_seconds += save_sec
                milestone_records[str(successful_updates)] = {
                    "checkpoint_dir": str(ms_dir),
                    "milestone_update": successful_updates,
                    "successful_updates": successful_updates,
                    "skipped_updates": skipped_updates,
                    "lr_at_milestone": lr_now,
                    "saved_full_state_sha256": f_sha,
                    "saved_encoder_state_sha256": e_sha,
                    "training_audit": audit_snap,
                    "validation_at_milestone": validation_history[-1] if validation_history else None,
                }
                print(f"[mlm9a:{method}] Saved atomic milestone step_{successful_updates:04d} (enc_sha={e_sha[:12]})", flush=True)

            # Atomic safety resume checkpoint every resume_interval (or at target_stop if stopping early in test)
            if (successful_updates % resume_interval == 0 or successful_updates == target_stop) and successful_updates < cfg.max_updates:
                r_meta = {
                    "stage": "9A",
                    "method": method,
                    "seed": cfg.seed,
                    "resume_update": successful_updates,
                    "init_verification": init_verification,
                }
                save_sec, _, _ = atomic_save_mlm_checkpoint(
                    resume_dir, model, tokenizer, r_meta, training_state=_build_resume_state_dict()
                )
                total_ckpt_seconds += save_sec

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_wall = elapsed_prior_seconds + (time.perf_counter() - t_run_start)
    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    # Clean up temporary _resume_latest once full max_updates trajectory finishes cleanly
    if successful_updates >= cfg.max_updates and resume_dir.exists():
        shutil.rmtree(resume_dir)

    del model, optimizer, scheduler, scaler
    _cleanup_cuda(device)

    # Verify reload & bit-exact encoder transfer for every saved milestone
    if stop_at_update is None:
        for ms_key, mrec in milestone_records.items():
            tver = verify_mlm_to_downstream_transfer(
                Path(mrec["checkpoint_dir"]),
                init_verification["encoder_state_sha256"],
                device,
            )
            assert tver["full_state_sha256_match"], f"Reload SHA mismatch at {method} step {ms_key}"
            assert tver["encoder_state_sha256_match"], f"Encoder SHA mismatch at {method} step {ms_key}"
            assert tver["encoder_transfer_max_abs_hidden_diff"] == 0.0
            mrec["transfer_verification"] = tver

    record = {
        "method": method,
        "seed": cfg.seed,
        "max_updates": cfg.max_updates,
        "successful_updates": successful_updates,
        "attempted_updates": attempted_updates,
        "skipped_updates": skipped_updates,
        "total_wall_seconds": round(total_wall, 3),
        "total_val_seconds": round(total_val_seconds, 3),
        "total_ckpt_seconds": round(total_ckpt_seconds, 3),
        "peak_gpu_allocated_mb": peak_mem_mb,
        "peak_gpu_temp_c": peak_temp_c,
        "peak_gpu_power_w": peak_power_w,
        "init_verification": init_verification,
        "final_audit": audit.summarize(len(train_windows)),
        "milestones": milestone_records,
        "validation_history": validation_history,
        "train_step_history": train_step_history,
    }
    if stop_at_update is None:
        summary_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def run_masking_exposure_trajectory_audit(
    methods: Sequence[str],
    milestones: Sequence[int],
    train_windows: Sequence[WindowMaskInput],
    docs_by_id: Dict[str, ParsedDocument],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    shuffled_causal_map: Dict[str, Set[str]],
    matched_shuffled_graphs: Dict[str, MatchedShuffledGraph],
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 42,
    microbatch_size: int = 8,
    grad_accum_steps: int = 4,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
) -> List[Dict[str, object]]:
    """Section 8: Replay exact training exposure stream at milestones 500, 1500, 3000 for M1–M6."""
    max_ms = max(milestones)
    ms_set = set(milestones)
    seq_lengths = [len(w.input_ids) for w in train_windows]
    mb_stream = build_matched_microbatch_stream(
        seq_lengths=seq_lengths,
        microbatch_size=microbatch_size,
        seed=seed,
        num_microbatches_needed=max_ms * grad_accum_steps,
        use_length_grouped=True,
        pool_multiplier=32,
    )
    mask_id = int(tokenizer.mask_token_id)
    valid_vocab = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)

    # Precompute corpus causal positions, event degree, and trigger lexical frequency for concentration analysis
    all_causal_pos: Set[Tuple[str, int]] = set()
    pos_to_deg: Dict[Tuple[str, int], int] = {}
    pos_to_word: Dict[Tuple[str, int], str] = {}
    word_freq: Counter[str] = Counter()

    for w in train_windows:
        doc = docs_by_id[w.doc_id]
        mlook = {m.mention_id: m.trigger_word.lower() for m in doc.mentions}
        g = graphs_by_wid[w.window_id]
        deg = Counter()
        for e in g.true_edges:
            deg[e.source_event_id] += 1
            deg[e.target_event_id] += 1
        for m in w.complete_mentions:
            tw = mlook.get(m.mention_id, "")
            if m.is_true_causal:
                word_freq[tw] += 1
                for p in m.positions:
                    key = (w.window_id, p)
                    all_causal_pos.add(key)
                    pos_to_deg[key] = max(pos_to_deg.get(key, 0), deg[m.event_id])
                    pos_to_word[key] = tw

    total_unique_causal = len(all_causal_pos)
    # High-degree causal positions: deg >= 3; frequent triggers: corpus count >= 20
    high_deg_keys = {k for k, d in pos_to_deg.items() if d >= 3}
    freq_word_keys = {k for k, tw in pos_to_word.items() if word_freq[tw] >= 20}
    high_deg_base_share = len(high_deg_keys) / max(1, total_unique_causal)
    freq_word_base_share = len(freq_word_keys) / max(1, total_unique_causal)

    rows: List[Dict[str, object]] = []
    for method in methods:
        hit_counts: Counter[Tuple[str, int]] = Counter()
        win_seen_counts: Counter[str] = Counter()
        tot_targets = tot_event = tot_causal = 0
        vis_acc: Counter[str] = Counter()
        coord_sum = prot_sum = unbanned_fb_toks = g1_fb_pairs = 0

        for upd in range(1, max_ms + 1):
            base_mb = (upd - 1) * grad_accum_steps
            for g_i in range(grad_accum_steps):
                ep, win_indices = mb_stream[base_mb + g_i]
                for wi in win_indices:
                    w = train_windows[wi]
                    g = graphs_by_wid[w.window_id]
                    win_seen_counts[w.window_id] += 1
                    if method in ("M1", "M2", "M3", "M4"):
                        shuf_eids = shuffled_causal_map.get(w.doc_id, set()) if method == "M4" else None
                        sel = select_targets_for_window(
                            w, method, base_seed=seed, exposure_id=ep,
                            mlm_rate=mlm_rate, event_budget_cap=event_budget_cap,
                            shuffled_causal_event_ids=shuf_eids, share_non_event_samples=True,
                        )
                        pdiag = None
                    else:
                        shuf_g = matched_shuffled_graphs[w.window_id] if method == "M6" else None
                        pdiag = select_causal_pair_targets_for_window(
                            w, g, method, base_seed=seed, exposure_id=ep,
                            mlm_rate=mlm_rate, event_budget_cap=event_budget_cap,
                            matched_shuffled_graph=shuf_g, share_non_event_samples=True,
                        )
                        sel = pdiag.selection
                    corr = apply_mlm_corruption(
                        w.input_ids, sel.selected_positions, mask_id, valid_vocab,
                        base_seed=seed, window_id=w.window_id, exposure_id=ep,
                    )
                    tot_targets += len(sel.selected_positions)
                    tot_event += len(sel.selected_event_positions)
                    tot_causal += sel.num_true_causal_tokens
                    c_set = set(w.causal_event_positions)
                    for p in sel.selected_positions:
                        if p in c_set:
                            hit_counts[(w.window_id, p)] += 1
                    vs = _evaluate_partner_visibility_single(w, g, set(sel.selected_positions), corr.corrupted_input_ids)
                    for k, v in vs.items():
                        vis_acc[k] += v
                    if pdiag is not None:
                        coord_sum += len(pdiag.coordinated_pairs)
                        prot_sum += len(pdiag.protected_positions)
                        unbanned_fb_toks += pdiag.num_unbanned_causal_fill_tokens
                        g1_fb_pairs += pdiag.g1_fallback_pairs_selected

            if upd in ms_set:
                freqs = [hit_counts.get(k, 0) for k in all_causal_pos]
                sel_rates = [hit_counts.get(k, 0) / max(1, win_seen_counts[k[0]]) for k in all_causal_pos]
                n_cov = sum(1 for f in freqs if f >= 1)
                n_sat_100 = sum(1 for r in sel_rates if r >= 0.9999)
                n_rep_ge50 = sum(1 for r in sel_rates if r >= 0.50)
                high_deg_hits = sum(hit_counts.get(k, 0) for k in high_deg_keys)
                freq_word_hits = sum(hit_counts.get(k, 0) for k in freq_word_keys)
                m_pre = max(1, vis_acc["masked_edge_events_pre"])
                m_post = max(1, vis_acc["masked_edge_events_post"])
                t_e = max(1, vis_acc["total_undir_edges"])
                rows.append(
                    {
                        "method": method,
                        "milestone_update": upd,
                        "window_exposures": sum(win_seen_counts.values()),
                        "passes_over_corpus": round(sum(win_seen_counts.values()) / max(1, len(train_windows)), 3),
                        "cumulative_mlm_targets": tot_targets,
                        "cumulative_event_targets": tot_event,
                        "cumulative_true_causal_targets": tot_causal,
                        "event_target_share_pct": round(100.0 * tot_event / max(1, tot_targets), 4),
                        "true_causal_share_pct": round(100.0 * tot_causal / max(1, tot_targets), 4),
                        "unique_causal_covered": n_cov,
                        "unique_causal_coverage_pct": round(100.0 * n_cov / max(1, total_unique_causal), 2),
                        "mean_causal_sel_count": round(float(np.mean(freqs)), 3),
                        "median_causal_sel_count": round(float(np.median(freqs)), 3),
                        "p90_causal_sel_count": round(float(np.percentile(freqs, 90)), 3),
                        "saturated_100pct_rate_pct": round(100.0 * n_sat_100 / max(1, total_unique_causal), 2),
                        "repeated_ge50pct_rate_pct": round(100.0 * n_rep_ge50 / max(1, total_unique_causal), 2),
                        "high_deg_ge3_exposure_share_pct": round(100.0 * high_deg_hits / max(1, tot_causal), 2),
                        "high_deg_ge3_base_share_pct": round(100.0 * high_deg_base_share, 2),
                        "freq_word_ge20_exposure_share_pct": round(100.0 * freq_word_hits / max(1, tot_causal), 2),
                        "freq_word_ge20_base_share_pct": round(100.0 * freq_word_base_share, 2),
                        "vis_any_pre_pct": round(100.0 * vis_acc["vis_any_pre"] / m_pre, 2),
                        "vis_all_pre_pct": round(100.0 * vis_acc["vis_all_pre"] / m_pre, 2),
                        "vis_any_post_pct": round(100.0 * vis_acc["vis_any_post"] / m_post, 2),
                        "vis_all_post_pct": round(100.0 * vis_acc["vis_all_post"] / m_post, 2),
                        "edges_both_masked_pre_pct": round(100.0 * vis_acc["edges_both_pre"] / t_e, 2),
                        "coordinated_pairs": coord_sum,
                        "protected_positions": prot_sum,
                        "unbanned_causal_fb_tokens": unbanned_fb_toks,
                        "g1_fallback_pairs": g1_fb_pairs,
                    }
                )
        print(f"  [exposure-audit] Finished {method} through {max_ms} updates", flush=True)
    return rows


@torch.no_grad()
def _score_per_item_mlm(
    model: nn.Module,
    records: Sequence[Dict],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 16,
    fp16: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-item ``(loss_sum, correct_sum, token_count)`` arrays for doc-level bootstrap."""
    model.eval()
    collator = FixedEvalMLMCollator(pad_token_id=pad_token_id)
    use_amp = bool(fp16 and device.type == "cuda")
    n = len(records)
    loss_sums = np.zeros(n, dtype=np.float64)
    corr_sums = np.zeros(n, dtype=np.float64)
    tok_cnts = np.zeros(n, dtype=np.float64)

    for start in range(0, n, batch_size):
        chunk = records[start : start + batch_size]
        raw = collator(chunk)
        ids = raw["input_ids"].to(device, non_blocking=True)
        attn = raw["attention_mask"].to(device, non_blocking=True)
        lbls = raw["labels"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=ids, attention_mask=attn).logits
        active = lbls != -100
        if not bool(active.any().item()):
            continue
        b_idx, p_idx = torch.nonzero(active, as_tuple=True)
        al = logits[b_idx, p_idx].float()
        ay = lbls[b_idx, p_idx]
        ce = F.cross_entropy(al, ay, reduction="none").cpu().numpy()
        ok = (al.argmax(dim=-1) == ay).cpu().numpy().astype(np.float64)
        for bi, c_val, o_val in zip(b_idx.cpu().tolist(), ce, ok):
            gi = start + bi
            loss_sums[gi] += float(c_val)
            corr_sums[gi] += float(o_val)
            tok_cnts[gi] += 1.0
    return loss_sums, corr_sums, tok_cnts


def evaluate_partner_visibility_milestones(
    ckpt_entries: Sequence[Tuple[str, int, str]],  # (condition, milestone, ckpt_path)
    dev_windows: Sequence[WindowMaskInput],
    dev_graphs: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    seed: int = 999,
    proximity_max_tok_diff: int = 15,
    bootstrap_resamples: int = 2000,
) -> Dict[str, object]:
    """Section 9: Full + proximity-matched partner-visibility MLM diagnostic across milestones with doc CIs."""
    diag_sets = build_partner_visibility_mlm_diagnostic(dev_windows, dev_graphs, tokenizer, seed=seed)
    true_recs = diag_sets["true_partner_visible"]
    ctrl_recs = diag_sets["matched_partner_visible"]
    pad_id = int(tokenizer.pad_token_id)

    # Build explicit proximity-matched common-support strata masks!
    n = len(true_recs)
    doc_ids = [str(r["doc_id"]) for r in true_recs]
    masks: Dict[str, np.ndarray] = {
        "all_paired": np.ones(n, dtype=bool),
        "proximity_matched_common_support": np.array(
            [
                (bool(r["true_partner_within_sent"]) == bool(r["ctrl_partner_within_sent"]))
                and abs(int(r["true_partner_tok_dist"]) - int(r["ctrl_partner_tok_dist"])) <= proximity_max_tok_diff
                for r in true_recs
            ],
            dtype=bool,
        ),
        "both_within_sentence": np.array(
            [bool(r["true_partner_within_sent"]) and bool(r["ctrl_partner_within_sent"]) for r in true_recs],
            dtype=bool,
        ),
        "both_cross_sentence": np.array(
            [(not bool(r["true_partner_within_sent"])) and (not bool(r["ctrl_partner_within_sent"])) for r in true_recs],
            dtype=bool,
        ),
    }

    # Score every (condition, milestone) checkpoint once and keep per-item arrays for paired doc bootstrap
    per_ckpt_scores: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    rows: List[Dict[str, object]] = []

    for cond, ms, cpath in ckpt_entries:
        model = AutoModelForMaskedLM.from_pretrained(cpath).to(device)
        lt, ct, nt = _score_per_item_mlm(model, true_recs, pad_id, device)
        lc, cc, nc = _score_per_item_mlm(model, ctrl_recs, pad_id, device)
        del model
        _cleanup_cuda(device)
        per_ckpt_scores[(cond, ms)] = (lt, ct, nt, lc, cc)

        for stratum, mask in masks.items():
            idx = np.where(mask)[0]
            tot_tok = float(nt[idx].sum())
            if tot_tok <= 0:
                continue
            ce_t = float(lt[idx].sum() / tot_tok)
            ce_c = float(lc[idx].sum() / tot_tok)
            acc_t = float(ct[idx].sum() / tot_tok)
            acc_c = float(cc[idx].sum() / tot_tok)
            rows.append(
                {
                    "condition": cond,
                    "milestone_update": ms,
                    "stratum": stratum,
                    "num_paired_items": int(idx.size),
                    "num_scored_tokens": int(tot_tok),
                    "true_partner_vis_ce": round(ce_t, 6),
                    "matched_partner_vis_ce": round(ce_c, 6),
                    "partner_sensitivity_ce": round(ce_c - ce_t, 6),
                    "true_partner_vis_acc": round(acc_t, 6),
                    "matched_partner_vis_acc": round(acc_c, 6),
                    "partner_sensitivity_acc_pp": round((acc_t - acc_c) * 100.0, 4),
                }
            )

    # Document-level paired bootstrap for partner_sensitivity(M5) - partner_sensitivity(M6) at each milestone
    doc_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        doc_to_indices[did].append(i)
    unique_docs = sorted(doc_to_indices.keys())
    rng = np.random.default_rng(seed)

    m5_vs_m6_contrasts: List[Dict[str, object]] = []
    milestones_present = sorted({ms for cond, ms, _ in ckpt_entries if cond == "M5"})
    for ms in milestones_present:
        if ("M5", ms) not in per_ckpt_scores or ("M6", ms) not in per_ckpt_scores:
            continue
        lt5, ct5, nt5, lc5, cc5 = per_ckpt_scores[("M5", ms)]
        lt6, ct6, nt6, lc6, cc6 = per_ckpt_scores[("M6", ms)]

        for stratum in ("all_paired", "proximity_matched_common_support"):
            mask = masks[stratum]
            # Per-document sums on this stratum
            doc_vecs = []
            for did in unique_docs:
                idxs = [i for i in doc_to_indices[did] if mask[i]]
                if not idxs:
                    continue
                arr_i = np.array(idxs, dtype=np.int64)
                doc_vecs.append(
                    (
                        float(nt5[arr_i].sum()),
                        float((lc5[arr_i] - lt5[arr_i]).sum()),
                        float((lc6[arr_i] - lt6[arr_i]).sum()),
                    )
                )
            dv = np.array(doc_vecs, dtype=np.float64)
            n_d = dv.shape[0]
            if n_d < 5:
                continue
            tot_n = dv[:, 0].sum()
            sens5 = float(dv[:, 1].sum() / tot_n)
            sens6 = float(dv[:, 2].sum() / tot_n)
            obs_diff = sens5 - sens6

            boot_diffs = np.empty(bootstrap_resamples, dtype=np.float64)
            for b in range(bootstrap_resamples):
                draw = rng.integers(0, n_d, size=n_d)
                sub = dv[draw]
                tn = sub[:, 0].sum()
                boot_diffs[b] = (sub[:, 1].sum() - sub[:, 2].sum()) / max(1.0, tn)
            lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
            p_two = float(2.0 * min(np.mean(boot_diffs <= 0.0), np.mean(boot_diffs >= 0.0)))
            m5_vs_m6_contrasts.append(
                {
                    "milestone_update": ms,
                    "stratum": stratum,
                    "num_docs": int(n_d),
                    "num_items": int(mask.sum()),
                    "m5_partner_sensitivity_ce": round(sens5, 6),
                    "m6_partner_sensitivity_ce": round(sens6, 6),
                    "m5_minus_m6_sensitivity_ce": round(obs_diff, 6),
                    "ci_low": round(float(lo), 6),
                    "ci_high": round(float(hi), 6),
                    "p_value_two_sided": round(min(1.0, p_two), 4),
                }
            )

    strata_meta = {}
    for stratum, mask in masks.items():
        sub = [true_recs[i] for i in range(n) if mask[i]]
        strata_meta[stratum] = {
            "num_items": len(sub),
            "mean_true_tok_dist": round(float(np.mean([r["true_partner_tok_dist"] for r in sub])), 2) if sub else 0.0,
            "mean_ctrl_tok_dist": round(float(np.mean([r["ctrl_partner_tok_dist"] for r in sub])), 2) if sub else 0.0,
            "true_within_sent_pct": round(100.0 * float(np.mean([r["true_partner_within_sent"] for r in sub])), 2) if sub else 0.0,
            "ctrl_within_sent_pct": round(100.0 * float(np.mean([r["ctrl_partner_within_sent"] for r in sub])), 2) if sub else 0.0,
        }

    return {
        "strata_metadata": strata_meta,
        "results": rows,
        "m5_vs_m6_contrasts": m5_vs_m6_contrasts,
    }


def compute_encoder_param_distance(enc_a: nn.Module, enc_b: nn.Module) -> Dict[str, float]:
    """Compute global relative L2 and cosine similarity between two RoBERTa encoder parameter vectors."""
    sd_a = enc_a.state_dict()
    sd_b = enc_b.state_dict()
    shared = sorted(k for k in sd_a if k in sd_b and "pooler" not in k)
    sq_diff = 0.0
    sq_a = 0.0
    sq_b = 0.0
    dot = 0.0
    for k in shared:
        ta = sd_a[k].detach().float().cpu().numpy().ravel()
        tb = sd_b[k].detach().float().cpu().numpy().ravel()
        d = ta - tb
        sq_diff += float(np.dot(d, d))
        sq_a += float(np.dot(ta, ta))
        sq_b += float(np.dot(tb, tb))
        dot += float(np.dot(ta, tb))
    rel_l2 = math.sqrt(sq_diff) / max(1e-12, math.sqrt(sq_b))
    cos = dot / max(1e-12, math.sqrt(sq_a * sq_b))
    return {"param_rel_l2": round(rel_l2, 6), "param_cosine": round(cos, 6)}


def run_stage9a_repr_and_probes(
    ckpt_map_by_ms: Dict[int, Dict[str, str]],
    base_checkpoint: str,
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = 16,
    seed: int = 42,
    c_reg: float = 1.0,
) -> Dict[str, object]:
    """Sections 10 & 11: Layer-6 repr distances, param distances, and Probe A/B/C across milestones."""
    pad_id = int(tokenizer.pad_token_id)

    dev_prep = prepare_unmasked_windows_for_repr(
        split_name="internal_dev",
        windows_jsonl=downstream_dir / "internal_dev_windows.jsonl",
        parsed_jsonl=dev_parsed_jsonl,
        max_windows=None,
        non_event_tokens_per_window=16,
        seed=seed,
    )
    train_items = load_downstream_jsonl_items(
        downstream_dir / "train_windows.jsonl", downstream_dir / "train_labels.jsonl"
    )
    dev_items = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl", downstream_dir / "internal_dev_labels.jsonl"
    )
    tr_doc_by_id = {d.doc_id: d for d in load_parsed_documents(train_parsed_jsonl)}
    dv_doc_by_id = {d.doc_id: d for d in load_parsed_documents(dev_parsed_jsonl)}
    tr_gold = load_gold_event_pairs(downstream_dir / "train_gold_event_pairs.jsonl")
    dv_gold = load_gold_event_pairs(downstream_dir / "internal_dev_gold_event_pairs.jsonl")
    tr_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in tr_gold}
    dv_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in dv_gold}

    tr_pm_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "participant_matched", max_neg_per_pos=5, seed=seed
    )
    dv_pm_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "participant_matched", max_neg_per_pos=None, seed=seed
    )
    tr_rev_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=seed
    )
    dv_rev_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=seed
    )

    # Extract M0 reference once (CPU weights for param dist + Layer 4,5,6 dev representations)
    m0_enc = _load_encoder_only(base_checkpoint, ckpt_kind="mlm", device=device)
    m0_dev_m, m0_dev_ne = extract_all_layer_representations(m0_enc, dev_prep, pad_id, device, batch_size=batch_size)
    m0_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in m0_enc.state_dict().items() if "pooler" not in k}
    del m0_enc
    _cleanup_cuda(device)

    def _param_dist_from_sds(sd_a: Dict[str, torch.Tensor], sd_b: Dict[str, torch.Tensor]) -> Dict[str, float]:
        sq_diff = sq_a = sq_b = dot = 0.0
        for k in sorted(sd_a.keys()):
            if k not in sd_b:
                continue
            ta = sd_a[k].numpy().ravel()
            tb = sd_b[k].numpy().ravel()
            d = ta - tb
            sq_diff += float(np.dot(d, d))
            sq_a += float(np.dot(ta, ta))
            sq_b += float(np.dot(tb, tb))
            dot += float(np.dot(ta, tb))
        return {
            "param_rel_l2": round(math.sqrt(sq_diff) / max(1e-12, math.sqrt(sq_b)), 6),
            "param_cosine": round(dot / max(1e-12, math.sqrt(sq_a * sq_b)), 6),
        }

    repr_rows: List[Dict[str, object]] = []
    probe_rows: List[Dict[str, object]] = []
    groups = ("all_event_trigger", "true_causal_trigger", "other_event_trigger", "non_event_token")

    for ms in sorted(ckpt_map_by_ms.keys()):
        print(f"  [repr+probes] Processing milestone {ms}...", flush=True)
        ms_dev_m: Dict[str, Dict[int, np.ndarray]] = {}
        ms_dev_ne: Dict[str, Dict[int, np.ndarray]] = {}
        ms_sds: Dict[str, Dict[str, torch.Tensor]] = {}

        for cond in sorted(ckpt_map_by_ms[ms].keys()):
            cpath = ckpt_map_by_ms[ms][cond]
            enc = _load_encoder_only(cpath, ckpt_kind="mlm", device=device)
            ms_dev_m[cond], ms_dev_ne[cond] = extract_all_layer_representations(
                enc, dev_prep, pad_id, device, batch_size=batch_size
            )
            ms_sds[cond] = {k: v.detach().float().cpu().clone() for k, v in enc.state_dict().items() if "pooler" not in k}

            # Lightweight Layer-6 Probes A, B, C directly while encoder is loaded!
            tr_embs = _extract_split_layer_mention_embeddings(enc, train_items, [6], pad_id, device, batch_size=batch_size)
            dv_embs = _extract_split_layer_mention_embeddings(enc, dev_items, [6], pad_id, device, batch_size=batch_size)
            del enc
            _cleanup_cuda(device)

            # Probe A: Causal participation (event-level mean, Layer 6)
            xtr_ev, ytr_ev = _aggregate_event_level_embeddings(train_items, tr_embs[6], tr_doc_by_id, mode="mean")
            xdv_ev, ydv_ev = _aggregate_event_level_embeddings(dev_items, dv_embs[6], dv_doc_by_id, mode="mean")
            _, probs_ev = fit_l2_logistic_regression(xtr_ev, ytr_ev, xdv_ev, c_reg=c_reg, max_iter=500, device=device)
            f1_a = _best_f1_and_at_05(probs_ev, ydv_ev)
            probe_rows.append(
                {
                    "milestone_update": ms,
                    "condition": cond,
                    "probe_family": "probe_A_participation_event_mean",
                    "layer": 6,
                    "eval_pos_prevalence": round(float(ydv_ev.mean()), 6),
                    "f1_tuned": round(float(f1_a["f1_tuned"]), 6),
                    "ap": round(float(compute_average_precision(probs_ev.tolist(), ydv_ev.tolist())), 6),
                    "auroc": round(float(_exact_auroc(probs_ev, ydv_ev)), 6),
                    "dir_rank_acc": None,
                }
            )

            # Probe B: Participant-matched causal edge (Layer 6)
            xtr_pm, ytr_pm = _materialize_pair_features(tr_embs[6], tr_pm_specs)
            xdv_pm, _ = _materialize_pair_features(dv_embs[6], dv_pm_specs)
            logits_pm, _ = fit_l2_logistic_regression(xtr_pm, ytr_pm, xdv_pm, c_reg=c_reg, max_iter=500, device=device)
            mp_pm = [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_pm_specs, logits_pm)]
            agg_pm = aggregate_mention_predictions_to_event_pairs(mp_pm, aggregation="mean_logit")
            pm_keys = sorted(agg_pm.keys())
            pm_probs = np.array([agg_pm[k].probability for k in pm_keys], dtype=np.float64)
            pm_y = np.array([1 if k in dv_gold_keys else 0 for k in pm_keys], dtype=np.int64)
            f1_b = _best_f1_and_at_05(pm_probs, pm_y)
            probe_rows.append(
                {
                    "milestone_update": ms,
                    "condition": cond,
                    "probe_family": "probe_B_edge_linear_participant_matched",
                    "layer": 6,
                    "eval_pos_prevalence": round(float(pm_y.mean()), 6),
                    "f1_tuned": round(float(f1_b["f1_tuned"]), 6),
                    "ap": round(float(compute_average_precision(pm_probs.tolist(), pm_y.tolist())), 6),
                    "auroc": round(float(_exact_auroc(pm_probs, pm_y)), 6),
                    "dir_rank_acc": None,
                }
            )

            # Probe C: Reverse-direction discrimination (Layer 6)
            xtr_rv, ytr_rv = _materialize_pair_features(tr_embs[6], tr_rev_specs)
            xdv_rv, _ = _materialize_pair_features(dv_embs[6], dv_rev_specs)
            logits_rv, _ = fit_l2_logistic_regression(xtr_rv, ytr_rv, xdv_rv, c_reg=c_reg, max_iter=500, device=device)
            mp_rv = [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_rev_specs, logits_rv)]
            agg_rv = aggregate_mention_predictions_to_event_pairs(mp_rv, aggregation="mean_logit")
            rv_keys = sorted(agg_rv.keys())
            rv_probs = np.array([agg_rv[k].probability for k in rv_keys], dtype=np.float64)
            rv_y = np.array([1 if k in dv_gold_keys else 0 for k in rv_keys], dtype=np.int64)
            f1_c = _best_f1_and_at_05(rv_probs, rv_y)
            n_dt = n_ok = 0
            for k in rv_keys:
                if k in dv_gold_keys:
                    rk = (k[0], k[2], k[1])
                    if rk in agg_rv:
                        n_dt += 1
                        if agg_rv[k].aggregated_logit > agg_rv[rk].aggregated_logit:
                            n_ok += 1
            probe_rows.append(
                {
                    "milestone_update": ms,
                    "condition": cond,
                    "probe_family": "probe_C_direction_linear",
                    "layer": 6,
                    "eval_pos_prevalence": round(float(rv_y.mean()), 6),
                    "f1_tuned": round(float(f1_c["f1_tuned"]), 6),
                    "ap": round(float(compute_average_precision(rv_probs.tolist(), rv_y.tolist())), 6),
                    "auroc": round(float(_exact_auroc(rv_probs, rv_y)), 6),
                    "dir_rank_acc": round(n_ok / max(1, n_dt), 6),
                }
            )
            del tr_embs, dv_embs
            _cleanup_cuda(device)

        # Pairwise representation & parameter similarity at this milestone
        pairs_to_compare: List[Tuple[str, str]] = [
            ("M3", "M2"), ("M3", "M4"), ("M5", "M6"), ("M5", "M3"), ("M5", "M2"), ("M6", "M3"), ("M2", "M1")
        ] + [(c, "M0") for c in sorted(ms_dev_m.keys())]

        for a, b in pairs_to_compare:
            if a not in ms_dev_m or (b != "M0" and b not in ms_dev_m):
                continue
            pdist = _param_dist_from_sds(ms_sds[a], m0_sd_cpu if b == "M0" else ms_sds[b])
            ma = ms_dev_m[a]
            nea = ms_dev_ne[a]
            mb = m0_dev_m if b == "M0" else ms_dev_m[b]
            neb = m0_dev_ne if b == "M0" else ms_dev_ne[b]
            for layer in (4, 5, 6):
                for grp in groups:
                    if grp == "non_event_token":
                        xa, xb = nea[layer], neb[layer]
                    else:
                        m_arr = dev_prep.mention_groups[grp]
                        xa, xb = ma[layer][m_arr], mb[layer][m_arr]
                    pm = paired_representation_metrics(xa, xb, cka_max_samples=3000, seed=seed)
                    repr_rows.append(
                        {
                            "milestone_update": ms,
                            "model_a": a,
                            "model_b": b,
                            "layer": layer,
                            "group": grp,
                            "cosine_mean": round(float(pm["cosine_mean"]), 6),
                            "rel_l2_mean": round(float(pm["rel_l2_mean"]), 6),
                            "linear_cka": round(float(pm["linear_cka"]), 6),
                            "param_rel_l2": pdist["param_rel_l2"],
                            "param_cosine": pdist["param_cosine"],
                        }
                    )

        del ms_dev_m, ms_dev_ne, ms_sds
        _cleanup_cuda(device)

    return {"representation_rows": repr_rows, "probe_rows": probe_rows}


def compute_budget_interactions(
    paired_rows: Sequence[Dict[str, object]],
    baseline_milestone: int = 500,
    target_milestones: Sequence[int] = (1500, 3000),
) -> List[Dict[str, object]]:
    """Section 13: Compute training-budget interactions relative to common-trajectory 500-update anchor.

    ``interaction_T = (metric_B_T - metric_A_T) - (metric_B_500 - metric_A_500)`` in percentage points.
    """
    lookup = {
        (str(r["mode"]), str(r["readout_tag"]), int(r["milestone_update"]), str(r["comparison"])): r
        for r in paired_rows
    }
    modes = sorted({str(r["mode"]) for r in paired_rows})
    readouts = sorted({str(r["readout_tag"]) for r in paired_rows})
    comps = sorted({str(r["comparison"]) for r in paired_rows})

    out: List[Dict[str, object]] = []
    for mode in modes:
        for rtag in readouts:
            for comp in comps:
                base_r = lookup.get((mode, rtag, baseline_milestone, comp))
                if base_r is None:
                    continue
                for ms in target_milestones:
                    cur_r = lookup.get((mode, rtag, ms, comp))
                    if cur_r is None:
                        continue
                    out.append(
                        {
                            "mode": mode,
                            "readout_tag": rtag,
                            "comparison": comp,
                            "baseline_milestone": baseline_milestone,
                            "target_milestone": ms,
                            "f1_diff_base_pp": round(float(base_r["f1_diff_pp"]), 4),
                            "f1_diff_target_pp": round(float(cur_r["f1_diff_pp"]), 4),
                            "interaction_f1_pp": round(float(cur_r["f1_diff_pp"]) - float(base_r["f1_diff_pp"]), 4),
                            "ap_diff_base_pp": round(float(base_r["ap_diff_pp"]), 4),
                            "ap_diff_target_pp": round(float(cur_r["ap_diff_pp"]), 4),
                            "interaction_ap_pp": round(float(cur_r["ap_diff_pp"]) - float(base_r["ap_diff_pp"]), 4),
                            "pm_ap_diff_base_pp": round(float(base_r["pm_ap_diff_pp"]), 4),
                            "pm_ap_diff_target_pp": round(float(cur_r["pm_ap_diff_pp"]), 4),
                            "interaction_pm_ap_pp": round(
                                float(cur_r["pm_ap_diff_pp"]) - float(base_r["pm_ap_diff_pp"]), 4
                            ),
                        }
                    )
    return out
