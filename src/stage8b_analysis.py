"""Stage 8B MLM training, partner-visibility MLM diagnostic, downstream eval, and scientific analysis."""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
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
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
    evaluate_event_level_predictions,
)
from src.masking import WindowMaskInput, derive_seed
from src.mlm_trainer import (
    MLMTrainConfig,
    TrainingMaskingAuditAccumulator,
    build_matched_microbatch_stream,
    build_mlm_optimizer_and_scheduler,
    compute_mlm_loss_sum,
    compute_state_dict_sha256,
    evaluate_fixed_mlm_masks,
    save_mlm_checkpoint,
    verify_mlm_model_initialization,
)
from src.representation_analysis import (
    _load_encoder_only,
    extract_all_layer_representations,
    paired_representation_metrics,
    prepare_unmasked_windows_for_repr,
)
from src.stage6_analysis import paired_bootstrap_f1_and_ap
from src.stage8a_analysis import compute_pair_prediction_agreement, evaluate_predictions_full_diagnostics


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def verify_mlm_to_downstream_transfer(
    ckpt_dir: Path,
    base_encoder_sha256: str,
    device: torch.device,
) -> Dict[str, object]:
    """Verify reloaded MLM checkpoint integrity and bit-exact transfer to EventCausalityClassifier."""
    meta = json.loads((ckpt_dir / "mlm_checkpoint_meta.json").read_text(encoding="utf-8"))
    mlm = AutoModelForMaskedLM.from_pretrained(str(ckpt_dir)).to(device)
    mlm.eval()
    reloaded_full = compute_state_dict_sha256(mlm)
    reloaded_enc = compute_state_dict_sha256(mlm.roberta)

    clf = EventCausalityClassifier(
        encoder_checkpoint=str(ckpt_dir),
        mlp_hidden_size=128,
        mlp_dropout=0.1,
        freeze_encoder=True,
        pretrained=True,
        pair_representation="relational",
    ).to(device)
    clf.eval()

    # Exact forward hidden-state parity on deterministic dummy input
    torch.manual_seed(0)
    ids = torch.tensor([[0, 20, 314, 15, 2]], dtype=torch.long, device=device)
    attn = torch.ones_like(ids)
    with torch.no_grad():
        h_mlm = mlm.roberta(input_ids=ids, attention_mask=attn).last_hidden_state
        h_clf = clf.encoder(input_ids=ids, attention_mask=attn).last_hidden_state
        max_diff = float((h_mlm - h_clf).abs().max().item())

    del mlm, clf
    _cleanup_cuda(device)
    return {
        "checkpoint_dir": str(ckpt_dir),
        "full_state_sha256_match": bool(reloaded_full == meta["saved_full_state_sha256"]),
        "encoder_state_sha256_match": bool(reloaded_enc == meta["saved_encoder_state_sha256"]),
        "encoder_updated_from_m0": bool(reloaded_enc != base_encoder_sha256),
        "encoder_transfer_max_abs_hidden_diff": max_diff,
        "reloaded_encoder_state_sha256": reloaded_enc,
        "reloaded_full_state_sha256": reloaded_full,
    }


def train_stage8b_mlm(
    cfg: MLMTrainConfig,
    train_windows: Sequence[WindowMaskInput],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    fixed_eval_records: Sequence[Dict],
    device: torch.device,
    matched_shuffled_graphs: Optional[Dict[str, MatchedShuffledGraph]] = None,
    dev_strata_lookup: Optional[Dict[str, Dict[str, Set[int]]]] = None,
    checkpoint_dir: Optional[Path] = None,
    dataset_hashes: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Train M5 or M6 using the exact Stage 5 matched-budget MLM protocol (500 updates, seed 42)."""
    if cfg.method not in ("M5", "M6"):
        raise ValueError(f"Expected M5 or M6, got {cfg.method!r}")
    if cfg.method == "M6" and matched_shuffled_graphs is None:
        raise ValueError("M6 requires precomputed matched_shuffled_graphs.")

    set_all_seeds(cfg.seed)
    model = AutoModelForMaskedLM.from_pretrained(cfg.base_checkpoint)
    init_verification = verify_mlm_model_initialization(
        model=model,
        tokenizer=tokenizer,
        expected_hidden_size=768,
        max_length=cfg.max_length,
    )
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    optimizer, scheduler = build_mlm_optimizer_and_scheduler(model, cfg)
    use_amp = bool(cfg.fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=float(cfg.amp_init_scale), enabled=use_amp)

    collator = CausalPairMLMCollator(
        tokenizer=tokenizer,
        graphs_by_wid=graphs_by_wid,
        method=cfg.method,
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

    audit = TrainingMaskingAuditAccumulator(method=cfg.method)
    edge_audit: Counter[str] = Counter()
    validation_history: List[Dict[str, object]] = []
    train_step_history: List[Dict[str, object]] = []
    total_val_seconds = 0.0

    # Step-0 validation (matches Stage 5 M0 baseline identically)
    if fixed_eval_records:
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
        validation_history.append({"method": cfg.method, "update": 0, **val0})
        print(
            f"[mlm:{cfg.method}] update=  0/{cfg.max_updates} | "
            f"dev_CE={val0['mean_ce']:.4f} dev_acc={val0['accuracy']*100:.2f}% "
            f"dev_ppl={val0['masked_token_perplexity']:.2f} ({val0['eval_seconds']:.2f}s)"
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t_train_start = time.perf_counter()
    successful_updates = 0
    attempted_updates = 0
    skipped_updates = 0
    mb_cursor = 0
    update_durations: List[float] = []
    peak_temp_c: Optional[float] = None
    peak_power_w: Optional[float] = None

    set_all_seeds(cfg.seed)
    model.train()

    while successful_updates < cfg.max_updates:
        if skipped_updates > cfg.max_skipped_updates_allowed:
            raise RuntimeError(f"[{cfg.method}] Exceeded max_skipped_updates_allowed={cfg.max_skipped_updates_allowed}")
        t_step0 = time.perf_counter()

        group_batches: List[Tuple[Dict[str, object], int]] = []
        t_total = 0
        for g_idx in range(cfg.grad_accum_steps):
            ep, win_indices = mb_stream[mb_cursor + g_idx]
            mb_windows = [train_windows[idx] for idx in win_indices]
            collator.set_epoch(ep)
            raw_mb = collator(mb_windows)
            diag = collator.last_batch_diagnostics
            pdiags = collator.last_pair_diagnostics
            assert diag is not None and pdiags is not None
            audit.record_microbatch(raw_mb, diag, mb_windows, exposure_epoch=ep)
            for pd in pdiags:
                edge_audit["coordinated_pairs"] += len(pd.coordinated_pairs)
                edge_audit["protected_positions"] += len(pd.protected_positions)
                edge_audit["protection_blocks"] += pd.num_protection_blocks
                edge_audit["lookahead_blocks"] += pd.num_quota_lookahead_blocks
                edge_audit["unbanned_causal_fb_tokens"] += pd.num_unbanned_causal_fill_tokens
                edge_audit["g1_fallback_pairs"] += pd.g1_fallback_pairs_selected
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
                loss_sum, n_chk = compute_mlm_loss_sum(model, input_ids, attention_mask, labels)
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
            update_durations.append(dt_step)
            train_step_history.append(
                {
                    "update": successful_updates,
                    "train_loss": round(mean_train_loss, 6),
                    "lr": lr_now,
                    "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
                    "targets_in_update": t_total,
                    "step_seconds": round(dt_step, 4),
                }
            )
            if successful_updates % cfg.log_interval == 0 or successful_updates == cfg.max_updates:
                telem = query_gpu_telemetry()
                if telem.get("gpu_temperature_c") is not None:
                    tc = float(telem["gpu_temperature_c"])
                    peak_temp_c = tc if peak_temp_c is None else max(peak_temp_c, tc)
                if telem.get("gpu_power_draw_w") is not None:
                    pw = float(telem["gpu_power_draw_w"])
                    peak_power_w = pw if peak_power_w is None else max(peak_power_w, pw)
                print(
                    f"[mlm:{cfg.method}] update={successful_updates:3d}/{cfg.max_updates} | "
                    f"train_CE={mean_train_loss:.4f} lr={lr_now:.2e} targets={t_total} "
                    f"({dt_step:.2f}s/upd)"
                )

            if (
                fixed_eval_records
                and (successful_updates % cfg.eval_interval == 0 or successful_updates == cfg.max_updates)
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
                total_val_seconds += float(val["eval_seconds"])
                validation_history.append({"method": cfg.method, "update": successful_updates, **val})
                print(
                    f"[mlm:{cfg.method}] EVAL update={successful_updates:3d}/{cfg.max_updates} | "
                    f"dev_CE={val['mean_ce']:.4f} dev_acc={val['accuracy']*100:.2f}% "
                    f"causal_acc={val['stratified']['true_causal_trigger']['accuracy']*100:.2f}% "
                    f"other_acc={val['stratified']['other_event_trigger']['accuracy']*100:.2f}%"
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_wall = time.perf_counter() - t_train_start
    peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    audit_summary = audit.summarize()
    audit_summary["stage8b_edge_audit"] = dict(edge_audit)

    ckpt_seconds = 0.0
    if checkpoint_dir is not None:
        meta = {
            "stage": "8B",
            "method": cfg.method,
            "seed": cfg.seed,
            "base_checkpoint": cfg.base_checkpoint,
            "successful_updates": successful_updates,
            "attempted_updates": attempted_updates,
            "skipped_updates": skipped_updates,
            "config": asdict(cfg),
            "init_verification": init_verification,
            "dataset_hashes": dataset_hashes or {},
            "training_audit": audit_summary,
            "final_validation": validation_history[-1] if validation_history else None,
        }
        ckpt_seconds = save_mlm_checkpoint(checkpoint_dir, model, tokenizer, meta, training_state=None)

    transfer_verif = (
        verify_mlm_to_downstream_transfer(
            checkpoint_dir, init_verification["encoder_state_sha256"], device
        )
        if checkpoint_dir is not None
        else {}
    )

    del model, optimizer, scheduler, scaler
    _cleanup_cuda(device)

    return {
        "method": cfg.method,
        "seed": cfg.seed,
        "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else "",
        "successful_updates": successful_updates,
        "attempted_updates": attempted_updates,
        "skipped_updates": skipped_updates,
        "total_wall_seconds": round(total_wall, 3),
        "total_val_seconds": round(total_val_seconds, 3),
        "checkpoint_save_seconds": ckpt_seconds,
        "mean_update_seconds": round(float(np.mean(update_durations)), 4) if update_durations else 0.0,
        "peak_gpu_allocated_mb": peak_mem_mb,
        "peak_gpu_temp_c": peak_temp_c,
        "peak_gpu_power_w": peak_power_w,
        "init_verification": init_verification,
        "transfer_verification": transfer_verif,
        "training_audit": audit_summary,
        "validation_history": validation_history,
        "final_validation": validation_history[-1] if validation_history else None,
        "train_step_history_tail": train_step_history[-10:],
    }


def evaluate_partner_visibility_mlm_diagnostic_all_encoders(
    mlm_ckpt_map: Dict[str, str],
    dev_windows: Sequence[WindowMaskInput],
    dev_graphs: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    seed: int = 999,
    batch_size: int = 16,
    fp16: bool = True,
) -> Dict[str, object]:
    """Evaluate fixed paired internal_dev partner-visibility MLM diagnostic across M0-M6."""
    diag_sets = build_partner_visibility_mlm_diagnostic(dev_windows, dev_graphs, tokenizer, seed=seed)
    true_recs = diag_sets["true_partner_visible"]
    ctrl_recs = diag_sets["matched_partner_visible"]
    pad_id = int(tokenizer.pad_token_id)

    # Diagnostic metadata summary
    true_tds = [int(r["true_partner_tok_dist"]) for r in true_recs]
    ctrl_tds = [int(r["ctrl_partner_tok_dist"]) for r in true_recs]
    true_ws = [1 if r["true_partner_within_sent"] else 0 for r in true_recs]
    ctrl_ws = [1 if r["ctrl_partner_within_sent"] else 0 for r in true_recs]

    per_encoder_rows: List[Dict[str, object]] = []
    for cond in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
        if cond not in mlm_ckpt_map:
            continue
        model = AutoModelForMaskedLM.from_pretrained(mlm_ckpt_map[cond]).to(device)
        model.eval()
        res_true = evaluate_fixed_mlm_masks(model, true_recs, pad_id, device, batch_size=batch_size, fp16=fp16)
        res_ctrl = evaluate_fixed_mlm_masks(model, ctrl_recs, pad_id, device, batch_size=batch_size, fp16=fp16)
        del model
        _cleanup_cuda(device)

        ce_true = float(res_true["mean_ce"])
        ce_ctrl = float(res_ctrl["mean_ce"])
        acc_true = float(res_true["accuracy"])
        acc_ctrl = float(res_ctrl["accuracy"])
        per_encoder_rows.append(
            {
                "condition": cond,
                "num_paired_items": len(true_recs),
                "num_scored_tokens": int(res_true["num_targets"]),
                "true_partner_vis_ce": round(ce_true, 6),
                "true_partner_vis_acc": round(acc_true, 6),
                "matched_partner_vis_ce": round(ce_ctrl, 6),
                "matched_partner_vis_acc": round(acc_ctrl, 6),
                "partner_ce_benefit": round(ce_ctrl - ce_true, 6),  # Positive = lower CE when true partner visible
                "partner_acc_benefit_pp": round((acc_true - acc_ctrl) * 100.0, 4),
            }
        )

    return {
        "seed": seed,
        "num_paired_items": len(true_recs),
        "mean_true_partner_tok_dist": round(float(np.mean(true_tds)), 2) if true_tds else 0.0,
        "mean_ctrl_partner_tok_dist": round(float(np.mean(ctrl_tds)), 2) if ctrl_tds else 0.0,
        "true_partner_within_sent_pct": round(100.0 * float(np.mean(true_ws)), 2) if true_ws else 0.0,
        "ctrl_partner_within_sent_pct": round(100.0 * float(np.mean(ctrl_ws)), 2) if ctrl_ws else 0.0,
        "results": per_encoder_rows,
    }


def compute_in_window_vs_cross_window_breakdown(
    pred_path: Path,
    dev_gold: Sequence[GoldEventPair],
    dev_docs_by_id: Dict[str, ParsedDocument],
    dev_items: Sequence[Dict],
    threshold: float,
) -> Dict[str, object]:
    """Stratify recall & AP by whether a gold causal relation's endpoints co-occur in the same window."""
    # Determine which gold event pairs have BOTH endpoints in at least one dev window (reachable)
    doc_window_ev_sets: Dict[str, List[Set[str]]] = defaultdict(list)
    for item in dev_items:
        doc_id = str(item["doc_id"])
        ev_ids = {str(eid) for eid in item.get("mention_event_ids", [])}
        doc_window_ev_sets[doc_id].append(ev_ids)

    in_window_pairs: Set[Tuple[str, str, str]] = set()
    for g in dev_gold:
        for ev_set in doc_window_ev_sets.get(g.doc_id, ()):
            if g.src_event_id in ev_set and g.tgt_event_id in ev_set:
                in_window_pairs.add((g.doc_id, g.src_event_id, g.tgt_event_id))
                break

    preds: List[MentionPairPrediction] = []
    with pred_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                preds.append(
                    MentionPairPrediction(
                        doc_id=str(d["doc_id"]),
                        src_event_id=str(d["src_event_id"]),
                        tgt_event_id=str(d["tgt_event_id"]),
                        logit=float(d["logit"]),
                        gold_label=int(d["gold_label"]),
                    )
                )
    agg = aggregate_mention_predictions_to_event_pairs(preds, aggregation="mean_logit")

    in_w_total = in_w_tp = cross_w_total = cross_w_tp = 0
    for g in dev_gold:
        key = (g.doc_id, g.src_event_id, g.tgt_event_id)
        if key in in_window_pairs:
            in_w_total += 1
            if key in agg and agg[key].probability >= threshold:
                in_w_tp += 1
        else:
            cross_w_total += 1
            if key in agg and agg[key].probability >= threshold:
                cross_w_tp += 1

    return {
        "in_window_gold_total": in_w_total,
        "in_window_tp": in_w_tp,
        "in_window_recall": round(in_w_tp / max(1, in_w_total), 6),
        "cross_window_gold_total": cross_w_total,
        "cross_window_tp": cross_w_tp,
        "cross_window_recall": round(cross_w_tp / max(1, cross_w_total), 6),
    }


def run_stage8b_repr_and_probes(
    mlm_ckpt_map: Dict[str, str],
    ft_rel_ckpt_map: Dict[str, str],
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Stage 7 representation distances (M5, M6 vs M3, M2, M0) and Layer-6 linear probes for M5/M6."""
    pad_id = int(tokenizer.pad_token_id)

    # 1. Layer-6 contextual representations on full internal_dev
    dev_prep = prepare_unmasked_windows_for_repr(
        split_name="internal_dev",
        windows_jsonl=downstream_dir / "internal_dev_windows.jsonl",
        parsed_jsonl=dev_parsed_jsonl,
        max_windows=None,
        non_event_tokens_per_window=16,
        seed=seed,
    )
    pre_m: Dict[str, Dict[int, np.ndarray]] = {}
    pre_ne: Dict[str, Dict[int, np.ndarray]] = {}
    for cond in ("M0", "M2", "M3", "M5", "M6"):
        enc = _load_encoder_only(mlm_ckpt_map[cond], ckpt_kind="mlm", device=device)
        pre_m[cond], pre_ne[cond] = extract_all_layer_representations(
            enc, dev_prep, pad_id, device, batch_size=batch_size
        )
        del enc
        _cleanup_cuda(device)

    post_m: Dict[str, Dict[int, np.ndarray]] = {}
    post_ne: Dict[str, Dict[int, np.ndarray]] = {}
    for cond in ("M2", "M3", "M5", "M6"):
        if cond in ft_rel_ckpt_map and Path(ft_rel_ckpt_map[cond]).exists():
            enc = _load_encoder_only(ft_rel_ckpt_map[cond], ckpt_kind="finetuned", device=device)
            post_m[cond], post_ne[cond] = extract_all_layer_representations(
                enc, dev_prep, pad_id, device, batch_size=batch_size
            )
            del enc
            _cleanup_cuda(device)

    repr_rows: List[Dict[str, object]] = []
    groups = ("all_event_trigger", "true_causal_trigger", "other_event_trigger", "non_event_token")

    def _add_pair(stage_fam: str, a: str, b: str, ma: Dict[int, np.ndarray], mb: Dict[int, np.ndarray], nea: Dict[int, np.ndarray], neb: Dict[int, np.ndarray]) -> None:
        for layer in (4, 5, 6):
            for grp in groups:
                if grp == "non_event_token":
                    xa, xb = nea[layer], neb[layer]
                else:
                    mask = dev_prep.mention_groups[grp]
                    xa, xb = ma[layer][mask], mb[layer][mask]
                pm = paired_representation_metrics(xa, xb, cka_max_samples=3000, seed=seed)
                repr_rows.append(
                    {
                        "stage_family": stage_fam,
                        "model_a": a,
                        "model_b": b,
                        "layer": layer,
                        "group": grp,
                        "cosine_mean": round(float(pm["cosine_mean"]), 6),
                        "rel_l2_mean": round(float(pm["rel_l2_mean"]), 6),
                        "linear_cka": round(float(pm["linear_cka"]), 6),
                    }
                )

    for a, b in (("M5", "M6"), ("M5", "M3"), ("M5", "M2"), ("M6", "M3"), ("M6", "M2"), ("M5", "M0"), ("M6", "M0"), ("M3", "M2")):
        _add_pair("pre_ft", a, b, pre_m[a], pre_m[b], pre_ne[a], pre_ne[b])
    for a, b in (("M5", "M6"), ("M5", "M3"), ("M5", "M2"), ("M6", "M3")):
        if a in post_m and b in post_m:
            _add_pair("post_ft_rel_h128", a, b, post_m[a], post_m[b], post_ne[a], post_ne[b])
    for c in ("M5", "M6", "M3"):
        if c in post_m:
            _add_pair("pre_vs_post_ft", c, f"FT_{c}", pre_m[c], post_m[c], pre_ne[c], post_ne[c])

    del pre_m, pre_ne, post_m, post_ne
    _cleanup_cuda(device)

    # 2. Stage 7 linear diagnostic probes (Layer 5 & Layer 6) for M5 and M6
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

    probe_rows: List[Dict[str, object]] = []
    for cond in ("M5", "M6"):
        mlm = AutoModelForMaskedLM.from_pretrained(mlm_ckpt_map[cond])
        enc = mlm.roberta.to(device)
        enc.eval()
        tr_embs = _extract_split_layer_mention_embeddings(enc, train_items, [5, 6], pad_id, device, batch_size=batch_size)
        dv_embs = _extract_split_layer_mention_embeddings(enc, dev_items, [5, 6], pad_id, device, batch_size=batch_size)
        del enc, mlm
        _cleanup_cuda(device)

        # Probe A: Causal participation (event-level mean) on Layers 5 & 6
        for layer in (5, 6):
            xtr_ev, ytr_ev = _aggregate_event_level_embeddings(train_items, tr_embs[layer], tr_doc_by_id, mode="mean")
            xdv_ev, ydv_ev = _aggregate_event_level_embeddings(dev_items, dv_embs[layer], dv_doc_by_id, mode="mean")
            _, probs_ev = fit_l2_logistic_regression(xtr_ev, ytr_ev, xdv_ev, c_reg=1.0, max_iter=500, device=device)
            f1_d = _best_f1_and_at_05(probs_ev, ydv_ev)
            probe_rows.append(
                {
                    "probe_family": "probe_A_participation_event_mean",
                    "condition": cond,
                    "layer": layer,
                    "f1_tuned": round(float(f1_d["f1_tuned"]), 6),
                    "ap": round(float(compute_average_precision(probs_ev.tolist(), ydv_ev.tolist())), 6),
                    "auroc": round(float(_exact_auroc(probs_ev, ydv_ev)), 6),
                    "dir_rank_acc": None,
                }
            )

        # Probe B1: Linear participant-matched edge on Layer 6
        xtr_pm, ytr_pm = _materialize_pair_features(tr_embs[6], tr_pm_specs)
        xdv_pm, _ = _materialize_pair_features(dv_embs[6], dv_pm_specs)
        logits_pm, _ = fit_l2_logistic_regression(xtr_pm, ytr_pm, xdv_pm, c_reg=1.0, max_iter=500, device=device)
        mp_pm = [
            MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6])
            for sp, lg in zip(dv_pm_specs, logits_pm)
        ]
        agg_pm = aggregate_mention_predictions_to_event_pairs(mp_pm, aggregation="mean_logit")
        pm_keys = sorted(agg_pm.keys())
        pm_probs = np.array([agg_pm[k].probability for k in pm_keys], dtype=np.float64)
        pm_y = np.array([1 if k in dv_gold_keys else 0 for k in pm_keys], dtype=np.int64)
        f1_pm = _best_f1_and_at_05(pm_probs, pm_y)
        probe_rows.append(
            {
                "probe_family": "probe_B_edge_linear_participant_matched",
                "condition": cond,
                "layer": 6,
                "f1_tuned": round(float(f1_pm["f1_tuned"]), 6),
                "ap": round(float(compute_average_precision(pm_probs.tolist(), pm_y.tolist())), 6),
                "auroc": round(float(_exact_auroc(pm_probs, pm_y)), 6),
                "dir_rank_acc": None,
            }
        )

        # Probe B2: Linear reverse-direction on Layer 6
        xtr_rv, ytr_rv = _materialize_pair_features(tr_embs[6], tr_rev_specs)
        xdv_rv, _ = _materialize_pair_features(dv_embs[6], dv_rev_specs)
        logits_rv, _ = fit_l2_logistic_regression(xtr_rv, ytr_rv, xdv_rv, c_reg=1.0, max_iter=500, device=device)
        mp_rv = [
            MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6])
            for sp, lg in zip(dv_rev_specs, logits_rv)
        ]
        agg_rv = aggregate_mention_predictions_to_event_pairs(mp_rv, aggregation="mean_logit")
        rv_keys = sorted(agg_rv.keys())
        rv_probs = np.array([agg_rv[k].probability for k in rv_keys], dtype=np.float64)
        rv_y = np.array([1 if k in dv_gold_keys else 0 for k in rv_keys], dtype=np.int64)
        f1_rv = _best_f1_and_at_05(rv_probs, rv_y)
        n_dir_tot = n_dir_ok = 0
        for k in rv_keys:
            if k in dv_gold_keys:
                rk = (k[0], k[2], k[1])
                if rk in agg_rv:
                    n_dir_tot += 1
                    if agg_rv[k].aggregated_logit > agg_rv[rk].aggregated_logit:
                        n_dir_ok += 1
        probe_rows.append(
            {
                "probe_family": "probe_B_edge_linear_reverse_direction",
                "condition": cond,
                "layer": 6,
                "f1_tuned": round(float(f1_rv["f1_tuned"]), 6),
                "ap": round(float(compute_average_precision(rv_probs.tolist(), rv_y.tolist())), 6),
                "auroc": round(float(_exact_auroc(rv_probs, rv_y)), 6),
                "dir_rank_acc": round(n_dir_ok / max(1, n_dir_tot), 6),
            }
        )
        del tr_embs, dv_embs
        _cleanup_cuda(device)

    return {
        "representation_rows": repr_rows,
        "probe_rows": probe_rows,
    }
