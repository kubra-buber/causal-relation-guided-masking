#!/usr/bin/env python3
"""Resumable end-to-end orchestrator for Stage 9A — Longer Matched-Budget Intermediate MLM Training.

Phases (independently runnable and fully resumable):
  1. ``train_mlm``: Common 3,000-update MLM trajectory for M1-M6 (seed 42), saving atomic milestones
     at 500, 1,500, and 3,000 updates + cross-condition parity verification + training/milestone CSVs.
  2. ``mlm_diag``: Exact training-stream masking exposure & concentration audit, paired
     partner-visibility MLM diagnostic (full + proximity-matched common support with doc CIs),
     Layer-6 representation & encoder parameter distances, and Layer-6 Probes A/B/C.
  3. ``downstream_frozen``: 18 checkpoints x (relational_h128 + concat_h256) frozen evaluation.
  4. ``downstream_ft_rel``: 18 checkpoints x relational_h128 end-to-end fine-tuning.
  5. ``downstream_ft_concat``: 18 checkpoints x concat_h256 end-to-end fine-tuning.
  6. ``analyze``: Full downstream metrics (separating Stage 9A common-trajectory vs historical
     dedicated-500 & M0), distance-stratified proximity audit, 2,000-resample paired document
     bootstraps, budget interactions, prediction agreement, fairness_audit.json, summary.json,
     and all 8 PNG + PDF figures.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.causal_pair_masking import (
    build_corpus_matched_shuffled_graphs,
    build_corpus_window_causal_graphs,
)
from src.collator import load_fixed_eval_mlm_masks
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
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    GoldEventPair,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    DownstreamTrainConfig,
    build_frozen_mention_cache,
    save_predictions_jsonl,
    set_all_seeds,
    train_end_to_end,
    train_frozen_probe_cached,
)
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
)
from src.masking import WindowMaskInput, build_shuffled_map_from_parsed_docs
from src.mlm_trainer import (
    MLMTrainConfig,
    build_dev_target_strata_lookup,
    compute_file_sha256,
    compute_state_dict_sha256,
    load_train_windows_jsonl,
)
from src.representation_analysis import _load_encoder_only
from src.stage6_analysis import paired_bootstrap_f1_and_ap
from src.stage8a_analysis import compute_pair_prediction_agreement, evaluate_predictions_full_diagnostics
from src.stage8b_analysis import compute_in_window_vs_cross_window_breakdown
from src.stage9a_analysis import (
    compute_budget_interactions,
    evaluate_partner_visibility_milestones,
    run_masking_exposure_trajectory_audit,
    run_stage9a_repr_and_probes,
    train_stage9a_trajectory,
)
from src.stage9a_plotting import (
    plot_fig1_mlm_loss_vs_updates,
    plot_fig2_mlm_accuracy_vs_updates,
    plot_fig3_exposure_coverage_saturation,
    plot_fig4_partner_visibility_vs_updates,
    plot_fig5_repr_and_probes_vs_updates,
    plot_fig6_downstream_vs_budget,
    plot_fig7_paired_effects_vs_budget,
    plot_fig8_participant_matched_edge_vs_budget,
)
from src.tokenization import align_documents, load_distilroberta_tokenizer
from src.windowing import build_corpus_windows


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _write_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _atomic_write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_preds(path: Path) -> List[MentionPairPrediction]:
    mp: List[MentionPairPrediction] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                mp.append(
                    MentionPairPrediction(
                        str(d["doc_id"]),
                        str(d["src_event_id"]),
                        str(d["tgt_event_id"]),
                        float(d["logit"]),
                        int(d["gold_label"]),
                    )
                )
    return mp


def _verify_dataset_hashes(cfg: Dict) -> Dict[str, str]:
    inp = cfg["inputs"]
    s5_manifest = json.loads((REPO_ROOT / inp["stage5_manifest_json"]).read_text(encoding="utf-8"))
    ds_hashes = {
        "train_windows_sha256": compute_file_sha256(REPO_ROOT / inp["train_windows_jsonl"]),
        "train_parsed_sha256": compute_file_sha256(REPO_ROOT / inp["train_parsed_jsonl"]),
        "internal_dev_parsed_sha256": compute_file_sha256(REPO_ROOT / inp["internal_dev_parsed_jsonl"]),
        "internal_dev_fixed_mlm_masks_sha256": compute_file_sha256(
            REPO_ROOT / inp["internal_dev_fixed_mlm_masks_jsonl"]
        ),
    }
    assert ds_hashes == s5_manifest["dataset_hashes"], "Stage 9A dataset hashes differ from Stage 5!"
    return ds_hashes


def _build_mlm_cfg(cfg: Dict, method: str) -> MLMTrainConfig:
    t = cfg["mlm_training"]
    m = cfg["masking"]
    return MLMTrainConfig(
        method=method,
        base_checkpoint=str(cfg["model"]["base_checkpoint"]),
        max_length=int(cfg["model"]["max_length"]),
        seed=int(t["seed"]),
        mlm_rate=float(m["mlm_rate"]),
        event_budget_cap=float(m["event_budget_cap"]),
        share_non_event_samples=bool(m["share_non_event_samples"]),
        mask_prob=float(m["corruption"]["mask_prob"]),
        random_prob=float(m["corruption"]["random_prob"]),
        keep_prob=float(m["corruption"]["keep_prob"]),
        max_updates=int(t["max_updates"]),
        microbatch_size=int(t["microbatch_size"]),
        grad_accum_steps=int(t["grad_accum_steps"]),
        eval_batch_size=int(t["eval_batch_size"]),
        use_length_grouped_batching=bool(t["use_length_grouped_batching"]),
        length_group_pool_multiplier=int(t["length_group_pool_multiplier"]),
        lr=float(t["lr"]),
        weight_decay=float(t["weight_decay"]),
        warmup_ratio=float(t["warmup_ratio"]),
        scheduler=str(t["scheduler"]),
        max_grad_norm=float(t["max_grad_norm"]),
        fp16=bool(t["fp16"]),
        amp_init_scale=float(t["amp_init_scale"]),
        gradient_checkpointing=bool(cfg["model"]["gradient_checkpointing"]),
        eval_interval=int(t["eval_interval"]),
        log_interval=int(t["log_interval"]),
        max_skipped_updates_allowed=int(t["max_skipped_updates_allowed"]),
    )


def run_phase_train_mlm(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict:
    print("\n==================== PHASE 1: LONGER MLM TRAJECTORIES (M1–M6 -> 3,000 UPDATES) ====================", flush=True)
    inp = cfg["inputs"]
    ds_hashes = _verify_dataset_hashes(cfg)
    s5_manifest = json.loads((REPO_ROOT / inp["stage5_manifest_json"]).read_text(encoding="utf-8"))
    methods = list(cfg["conditions"]["mlm_methods"])
    milestones = [int(x) for x in cfg["mlm_training"]["milestones"]]
    seed = int(cfg["mlm_training"]["seed"])
    resume_interval = int(cfg["mlm_training"]["resume_checkpoint_interval"])

    train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
    docs_by_id = {d.doc_id: d for d in train_docs}
    train_windows = load_train_windows_jsonl(REPO_ROOT / inp["train_windows_jsonl"])
    fixed_eval = load_fixed_eval_mlm_masks(REPO_ROOT / inp["internal_dev_fixed_mlm_masks_jsonl"])
    dev_strata = build_dev_target_strata_lookup(
        REPO_ROOT / inp["internal_dev_parsed_jsonl"], tokenizer, max_length=int(cfg["model"]["max_length"])
    )
    m4_shuffled_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)
    graphs_by_wid = build_corpus_window_causal_graphs(train_windows, docs_by_id)
    m6_graphs = build_corpus_matched_shuffled_graphs(train_windows, graphs_by_wid, base_seed=seed)

    records_by_method: Dict[str, Dict] = {}
    for method in methods:
        print(f"\n--- Stage 9A MLM Trajectory: {method} (seed={seed}, max_updates={cfg['mlm_training']['max_updates']}) ---", flush=True)
        m_cfg = _build_mlm_cfg(cfg, method)
        method_root = ckpt_root / "mlm" / method / f"seed{seed}"
        rec = train_stage9a_trajectory(
            cfg=m_cfg,
            milestones=milestones,
            resume_interval=resume_interval,
            train_windows=train_windows,
            tokenizer=tokenizer,
            fixed_eval_records=fixed_eval,
            device=device,
            method_ckpt_root=method_root,
            shuffled_causal_map=(m4_shuffled_map if method == "M4" else None),
            graphs_by_wid=(graphs_by_wid if method in ("M5", "M6") else None),
            matched_shuffled_graphs=(m6_graphs if method == "M6" else None),
            dev_strata_lookup=dev_strata,
            dataset_hashes=ds_hashes,
        )
        assert rec["init_verification"]["full_state_sha256"] == s5_manifest["starting_full_state_sha256"], (
            f"Starting weights for {method} do not match Stage 5 M0!"
        )
        records_by_method[method] = rec

    # Cross-condition parity verification across M1-M6 at every milestone
    parity_checks: Dict[str, object] = {"milestones": {}}
    for ms in milestones:
        ms_k = str(ms)
        ord_hashes = {m: records_by_method[m]["milestones"][ms_k]["training_audit"]["exposure_order_chain"] for m in methods}
        eq_hashes = {
            m: records_by_method[m]["milestones"][ms_k]["training_audit"]["event_quota_chain"]
            for m in methods
            if m != "M1"
        }
        ne_hashes = {
            m: records_by_method[m]["milestones"][ms_k]["training_audit"]["non_event_chain"]
            for m in methods
            if m != "M1"
        }
        skips = {m: int(records_by_method[m]["milestones"][ms_k]["skipped_updates"]) for m in methods}
        viols = {
            m: sum(
                int(records_by_method[m]["milestones"][ms_k]["training_audit"][vk])
                for vk in (
                    "special_token_violations",
                    "padding_violations",
                    "duplicate_position_violations",
                    "budget_violations",
                    "partial_trigger_violations",
                    "schema_leakage_violations",
                )
            )
            for m in methods
        }
        assert all(v == 0 for v in viols.values()), f"Masking/schema violations at milestone {ms}: {viols}"
        ord_match = len(set(ord_hashes.values())) == 1
        eq_match = len(set(eq_hashes.values())) == 1
        ne_match = len(set(ne_hashes.values())) == 1
        # If skips are all 0, exposure order, event quota, and non-event chains MUST match identically!
        if all(s == 0 for s in skips.values()):
            assert ord_match, f"exposure_order_chain mismatch across M1-M6 at step {ms}: {ord_hashes}"
            assert eq_match, f"event_quota_chain mismatch across M2-M6 at step {ms}: {eq_hashes}"
            assert ne_match, f"non_event_chain mismatch across M2-M6 at step {ms}: {ne_hashes}"
        parity_checks["milestones"][ms_k] = {
            "exposure_order_match_m1_m6": ord_match,
            "event_quota_match_m2_m6": eq_match,
            "non_event_match_m2_m6": ne_match,
            "skipped_updates_by_method": skips,
            "total_violations_by_method": viols,
        }

    # Write training_history.csv (eval checkpoints 0..3000) and train_step_history.json (for Fig 1A)
    val_hist_rows: List[Dict[str, object]] = []
    train_step_rows: List[Dict[str, object]] = []
    milestone_rows: List[Dict[str, object]] = []
    manifest_entries: List[Dict[str, object]] = []

    for m in methods:
        rec = records_by_method[m]
        for vr in rec["validation_history"]:
            st = vr.get("stratified") or {}
            val_hist_rows.append(
                {
                    "method": m,
                    "update": int(vr["update"]),
                    "lr": float(vr["lr"]),
                    "mean_ce": round(float(vr["mean_ce"]), 6),
                    "accuracy": round(float(vr["accuracy"]), 6),
                    "masked_token_perplexity": round(float(vr["masked_token_perplexity"]), 4),
                    "true_causal_ce": round(float(st["true_causal_trigger"]["mean_ce"]), 6) if st else None,
                    "true_causal_acc": round(float(st["true_causal_trigger"]["accuracy"]), 6) if st else None,
                    "other_event_ce": round(float(st["other_event_trigger"]["mean_ce"]), 6) if st else None,
                    "other_event_acc": round(float(st["other_event_trigger"]["accuracy"]), 6) if st else None,
                    "non_event_ce": round(float(st["non_event"]["mean_ce"]), 6) if st else None,
                    "non_event_acc": round(float(st["non_event"]["accuracy"]), 6) if st else None,
                }
            )
        for tr in rec["train_step_history"]:
            train_step_rows.append(tr)

        for ms in milestones:
            mrec = rec["milestones"][str(ms)]
            vr = mrec["validation_at_milestone"]
            st = vr.get("stratified") or {}
            ta = mrec["training_audit"]
            milestone_rows.append(
                {
                    "condition": m,
                    "milestone_update": ms,
                    "skipped_updates": int(mrec["skipped_updates"]),
                    "lr_at_milestone": float(mrec["lr_at_milestone"]),
                    "passes_over_train_windows": float(ta["passes_over_train_windows"]),
                    "event_target_share_pct": float(ta["event_target_share_pct"]),
                    "true_causal_target_share_pct": float(ta["true_causal_target_share_pct"]),
                    "dev_mean_ce": round(float(vr["mean_ce"]), 6),
                    "dev_accuracy": round(float(vr["accuracy"]), 6),
                    "dev_ppl": round(float(vr["masked_token_perplexity"]), 4),
                    "true_causal_ce": round(float(st["true_causal_trigger"]["mean_ce"]), 6) if st else None,
                    "true_causal_acc": round(float(st["true_causal_trigger"]["accuracy"]), 6) if st else None,
                    "other_event_ce": round(float(st["other_event_trigger"]["mean_ce"]), 6) if st else None,
                    "other_event_acc": round(float(st["other_event_trigger"]["accuracy"]), 6) if st else None,
                    "non_event_ce": round(float(st["non_event"]["mean_ce"]), 6) if st else None,
                    "non_event_acc": round(float(st["non_event"]["accuracy"]), 6) if st else None,
                    "encoder_state_sha256": mrec["saved_encoder_state_sha256"],
                }
            )
            manifest_entries.append(
                {
                    "condition": m,
                    "seed": seed,
                    "milestone_update": ms,
                    "checkpoint_dir": str(Path(mrec["checkpoint_dir"]).relative_to(REPO_ROOT)),
                    "full_state_sha256": mrec["saved_full_state_sha256"],
                    "encoder_state_sha256": mrec["saved_encoder_state_sha256"],
                    "transfer_max_abs_hidden_diff": mrec["transfer_verification"]["encoder_transfer_max_abs_hidden_diff"],
                    "skipped_updates": int(mrec["skipped_updates"]),
                    "passes_over_train_windows": float(ta["passes_over_train_windows"]),
                }
            )

    _write_csv(val_hist_rows, report_dir / "training_history.csv")
    _write_csv(milestone_rows, report_dir / "mlm_milestone_results.csv")
    _atomic_write_json(report_dir / "train_step_history.json", train_step_rows)

    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "9A",
        "base_checkpoint": cfg["model"]["base_checkpoint"],
        "starting_full_state_sha256": s5_manifest["starting_full_state_sha256"],
        "dataset_hashes": ds_hashes,
        "held_out_eval_accessed": False,
        "parity_checks": parity_checks,
        "per_method_runtime": {
            m: {
                "total_wall_seconds": records_by_method[m]["total_wall_seconds"],
                "total_val_seconds": records_by_method[m]["total_val_seconds"],
                "peak_gpu_allocated_mb": records_by_method[m]["peak_gpu_allocated_mb"],
                "peak_gpu_temp_c": records_by_method[m]["peak_gpu_temp_c"],
                "skipped_updates": records_by_method[m]["skipped_updates"],
            }
            for m in methods
        },
        "checkpoints": manifest_entries,
    }
    _atomic_write_json(report_dir / "checkpoint_manifest.json", manifest)
    print(f"[train_mlm] All {len(manifest_entries)} milestone checkpoints verified & manifest written!", flush=True)
    return manifest


def _evaluate_m0_probes(
    base_checkpoint: str,
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    tokenizer,
    device: torch.device,
    batch_size: int = 16,
    seed: int = 42,
    c_reg: float = 1.0,
) -> List[Dict[str, object]]:
    """Compute Layer-6 Probes A, B, C for M0 (milestone 0) using exact Stage 9A pipeline."""
    pad_id = int(tokenizer.pad_token_id)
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

    tr_pm = _build_pair_subset_indices(train_items, tr_doc_by_id, tr_gold_keys, "participant_matched", max_neg_per_pos=5, seed=seed)
    dv_pm = _build_pair_subset_indices(dev_items, dv_doc_by_id, dv_gold_keys, "participant_matched", max_neg_per_pos=None, seed=seed)
    tr_rv = _build_pair_subset_indices(train_items, tr_doc_by_id, tr_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=seed)
    dv_rv = _build_pair_subset_indices(dev_items, dv_doc_by_id, dv_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=seed)

    enc = _load_encoder_only(base_checkpoint, ckpt_kind="mlm", device=device)
    tr_embs = _extract_split_layer_mention_embeddings(enc, train_items, [6], pad_id, device, batch_size=batch_size)
    dv_embs = _extract_split_layer_mention_embeddings(enc, dev_items, [6], pad_id, device, batch_size=batch_size)
    del enc
    _cleanup_cuda(device)

    rows: List[Dict[str, object]] = []
    # Probe A
    xtr_ev, ytr_ev = _aggregate_event_level_embeddings(train_items, tr_embs[6], tr_doc_by_id, mode="mean")
    xdv_ev, ydv_ev = _aggregate_event_level_embeddings(dev_items, dv_embs[6], dv_doc_by_id, mode="mean")
    _, probs_ev = fit_l2_logistic_regression(xtr_ev, ytr_ev, xdv_ev, c_reg=c_reg, max_iter=500, device=device)
    f1_a = _best_f1_and_at_05(probs_ev, ydv_ev)
    rows.append(
        {
            "milestone_update": 0,
            "condition": "M0",
            "probe_family": "probe_A_participation_event_mean",
            "layer": 6,
            "eval_pos_prevalence": round(float(ydv_ev.mean()), 6),
            "f1_tuned": round(float(f1_a["f1_tuned"]), 6),
            "ap": round(float(compute_average_precision(probs_ev.tolist(), ydv_ev.tolist())), 6),
            "auroc": round(float(_exact_auroc(probs_ev, ydv_ev)), 6),
            "dir_rank_acc": None,
        }
    )
    # Probe B
    xtr_pm, ytr_pm = _materialize_pair_features(tr_embs[6], tr_pm)
    xdv_pm, _ = _materialize_pair_features(dv_embs[6], dv_pm)
    lg_pm, _ = fit_l2_logistic_regression(xtr_pm, ytr_pm, xdv_pm, c_reg=c_reg, max_iter=500, device=device)
    agg_pm = aggregate_mention_predictions_to_event_pairs(
        [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_pm, lg_pm)],
        aggregation="mean_logit",
    )
    pm_k = sorted(agg_pm.keys())
    pm_p = np.array([agg_pm[k].probability for k in pm_k], dtype=np.float64)
    pm_y = np.array([1 if k in dv_gold_keys else 0 for k in pm_k], dtype=np.int64)
    f1_b = _best_f1_and_at_05(pm_p, pm_y)
    rows.append(
        {
            "milestone_update": 0,
            "condition": "M0",
            "probe_family": "probe_B_edge_linear_participant_matched",
            "layer": 6,
            "eval_pos_prevalence": round(float(pm_y.mean()), 6),
            "f1_tuned": round(float(f1_b["f1_tuned"]), 6),
            "ap": round(float(compute_average_precision(pm_p.tolist(), pm_y.tolist())), 6),
            "auroc": round(float(_exact_auroc(pm_p, pm_y)), 6),
            "dir_rank_acc": None,
        }
    )
    # Probe C
    xtr_rv, ytr_rv = _materialize_pair_features(tr_embs[6], tr_rv)
    xdv_rv, _ = _materialize_pair_features(dv_embs[6], dv_rv)
    lg_rv, _ = fit_l2_logistic_regression(xtr_rv, ytr_rv, xdv_rv, c_reg=c_reg, max_iter=500, device=device)
    agg_rv = aggregate_mention_predictions_to_event_pairs(
        [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_rv, lg_rv)],
        aggregation="mean_logit",
    )
    rv_k = sorted(agg_rv.keys())
    rv_p = np.array([agg_rv[k].probability for k in rv_k], dtype=np.float64)
    rv_y = np.array([1 if k in dv_gold_keys else 0 for k in rv_k], dtype=np.int64)
    f1_c = _best_f1_and_at_05(rv_p, rv_y)
    n_dt = n_ok = 0
    for k in rv_k:
        if k in dv_gold_keys:
            rk = (k[0], k[2], k[1])
            if rk in agg_rv:
                n_dt += 1
                if agg_rv[k].aggregated_logit > agg_rv[rk].aggregated_logit:
                    n_ok += 1
    rows.append(
        {
            "milestone_update": 0,
            "condition": "M0",
            "probe_family": "probe_C_direction_linear",
            "layer": 6,
            "eval_pos_prevalence": round(float(rv_y.mean()), 6),
            "f1_tuned": round(float(f1_c["f1_tuned"]), 6),
            "ap": round(float(compute_average_precision(rv_p.tolist(), rv_y.tolist())), 6),
            "auroc": round(float(_exact_auroc(rv_p, rv_y)), 6),
            "dir_rank_acc": round(n_ok / max(1, n_dt), 6),
        }
    )
    return rows


def run_phase_mlm_diag(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict:
    print("\n==================== PHASE 2: EXPOSURE, PARTNER-VISIBILITY, REPR & PROBE DIAGNOSTICS ====================", flush=True)
    inp = cfg["inputs"]
    methods = list(cfg["conditions"]["mlm_methods"])
    milestones = [int(x) for x in cfg["mlm_training"]["milestones"]]
    seed = int(cfg["mlm_training"]["seed"])
    dcfg = cfg["diagnostics"]

    # 1. Exact masking exposure & concentration audit
    exp_csv = report_dir / "masking_exposure_analysis.csv"
    if exp_csv.exists():
        with exp_csv.open("r", encoding="utf-8") as f:
            exp_rows = list(csv.DictReader(f))
        print(f"[mlm_diag] Reusing existing {exp_csv} ({len(exp_rows)} rows).", flush=True)
    else:
        print("[mlm_diag] Running exact training-stream masking exposure & concentration audit...", flush=True)
        train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
        docs_by_id = {d.doc_id: d for d in train_docs}
        train_windows = load_train_windows_jsonl(REPO_ROOT / inp["train_windows_jsonl"])
        graphs_by_wid = build_corpus_window_causal_graphs(train_windows, docs_by_id)
        m4_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)
        m6_graphs = build_corpus_matched_shuffled_graphs(train_windows, graphs_by_wid, base_seed=seed)
        exp_rows = run_masking_exposure_trajectory_audit(
            methods=methods,
            milestones=milestones,
            train_windows=train_windows,
            docs_by_id=docs_by_id,
            graphs_by_wid=graphs_by_wid,
            shuffled_causal_map=m4_map,
            matched_shuffled_graphs=m6_graphs,
            tokenizer=tokenizer,
            seed=seed,
            microbatch_size=int(cfg["mlm_training"]["microbatch_size"]),
            grad_accum_steps=int(cfg["mlm_training"]["grad_accum_steps"]),
            mlm_rate=float(cfg["masking"]["mlm_rate"]),
            event_budget_cap=float(cfg["masking"]["event_budget_cap"]),
        )
        _write_csv(exp_rows, exp_csv)

    # 2. Partner-visibility MLM diagnostic (M0 + 18 checkpoints, full + proximity-matched)
    pv_json = report_dir / "partner_visibility_summary.json"
    if pv_json.exists() and (report_dir / "partner_visibility_results.csv").exists():
        pv_res = json.loads(pv_json.read_text(encoding="utf-8"))
        print(f"[mlm_diag] Reusing existing {pv_json}.", flush=True)
    else:
        print("[mlm_diag] Running paired partner-visibility MLM diagnostic (full + proximity-matched)...", flush=True)
        dev_docs = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
        dev_docs_by_id = {d.doc_id: d for d in dev_docs}
        dev_aligned = align_documents(dev_docs, tokenizer)
        dev_win_res = build_corpus_windows(dev_aligned, tokenizer, max_length=512, overlap_fraction=0.0)
        dev_doc_wins = dev_win_res[0] if isinstance(dev_win_res, tuple) else dev_win_res
        dev_mask_wins = [WindowMaskInput.from_document_window(w) for w in dev_doc_wins]
        dev_graphs = build_corpus_window_causal_graphs(dev_mask_wins, dev_docs_by_id)

        ckpt_entries: List[Tuple[str, int, str]] = [("M0", 0, str(cfg["model"]["base_checkpoint"]))]
        for ms in milestones:
            for m in methods:
                ckpt_entries.append((m, ms, str(ckpt_root / "mlm" / m / f"seed{seed}" / f"step_{ms:04d}")))

        pv_res = evaluate_partner_visibility_milestones(
            ckpt_entries=ckpt_entries,
            dev_windows=dev_mask_wins,
            dev_graphs=dev_graphs,
            tokenizer=tokenizer,
            device=device,
            seed=int(dcfg["partner_mlm_diag_seed"]),
            proximity_max_tok_diff=int(dcfg["proximity_match_max_tok_diff"]),
            bootstrap_resamples=int(dcfg["partner_diag_bootstrap_resamples"]),
        )
        _write_csv(pv_res["results"], report_dir / "partner_visibility_results.csv")
        _atomic_write_json(pv_json, pv_res)
        for c in pv_res["m5_vs_m6_contrasts"]:
            print(
                f"  [partner-diag M5-M6] upd={c['milestone_update']:4d} ({c['stratum']}): "
                f"diff={c['m5_minus_m6_sensitivity_ce']:+.5f} [{c['ci_low']:+.5f}, {c['ci_high']:+.5f}] p={c['p_value_two_sided']:.4f}",
                flush=True,
            )

    # 3. Representation distances + Layer-6 Probes A/B/C across milestones
    repr_csv = report_dir / "representation_similarity.csv"
    probe_csv = report_dir / "diagnostic_probe_results.csv"
    if repr_csv.exists() and probe_csv.exists():
        print(f"[mlm_diag] Reusing existing {repr_csv} and {probe_csv}.", flush=True)
        with repr_csv.open("r", encoding="utf-8") as f:
            repr_rows = list(csv.DictReader(f))
        with probe_csv.open("r", encoding="utf-8") as f:
            probe_rows = list(csv.DictReader(f))
    else:
        print("[mlm_diag] Running Layer-6 representation distances & Probe A/B/C across M0 + 18 checkpoints...", flush=True)
        ckpt_map_by_ms = {
            ms: {m: str(ckpt_root / "mlm" / m / f"seed{seed}" / f"step_{ms:04d}") for m in methods}
            for ms in milestones
        }
        m0_probe_rows = _evaluate_m0_probes(
            base_checkpoint=str(cfg["model"]["base_checkpoint"]),
            downstream_dir=REPO_ROOT / inp["downstream_dir"],
            train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
            dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
            tokenizer=tokenizer,
            device=device,
            batch_size=int(dcfg["repr_batch_size"]),
            seed=int(dcfg["probe_seed"]),
            c_reg=float(dcfg["probe_c_reg"]),
        )
        rp_res = run_stage9a_repr_and_probes(
            ckpt_map_by_ms=ckpt_map_by_ms,
            base_checkpoint=str(cfg["model"]["base_checkpoint"]),
            downstream_dir=REPO_ROOT / inp["downstream_dir"],
            train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
            dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
            tokenizer=tokenizer,
            device=device,
            batch_size=int(dcfg["repr_batch_size"]),
            seed=int(dcfg["probe_seed"]),
            c_reg=float(dcfg["probe_c_reg"]),
        )
        repr_rows = rp_res["representation_rows"]
        probe_rows = m0_probe_rows + rp_res["probe_rows"]
        _write_csv(repr_rows, repr_csv)
        _write_csv(probe_rows, probe_csv)

    return {"exposure_rows": exp_rows, "partner_visibility": pv_res, "repr_rows": repr_rows, "probe_rows": probe_rows}


def _load_ds_common(cfg: Dict):
    inp = cfg["inputs"]
    s4_cfg = yaml.safe_load((REPO_ROOT / inp["stage4_config_yaml"]).read_text(encoding="utf-8"))
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    return s4_cfg, DownstreamCausalityDataset(train_items, include_labels=True), DownstreamCausalityDataset(dev_items, include_labels=True), dev_gold


def run_phase_downstream_frozen(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict:
    print("\n==================== PHASE 3: DOWNSTREAM FROZEN EVALUATION (18 CKPTS × 2 READOUTS) ====================", flush=True)
    s4_cfg, train_ds, dev_ds, dev_gold = _load_ds_common(cfg)
    f_cfg = s4_cfg["frozen_m0"]
    seed = int(cfg["downstream"]["seed"])
    pos_weight = float(cfg["downstream"]["pos_weight"])
    pad_id = int(tokenizer.pad_token_id)
    methods = list(cfg["conditions"]["mlm_methods"])
    milestones = [int(x) for x in cfg["mlm_training"]["milestones"]]

    preds_dir = REPO_ROOT / cfg["outputs"]["predictions_dir"]
    preds_dir.mkdir(parents=True, exist_ok=True)
    rec_path = report_dir / "downstream_run_records.json"
    ds_records: Dict[str, Dict] = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}

    # Verify pair_head init SHA-256 matches Stage 8A identically before first run
    s8a_fairness = json.loads((REPO_ROOT / cfg["inputs"]["stage8a_fairness_json"]).read_text(encoding="utf-8"))
    sample_epath = str(ckpt_root / "mlm" / methods[0] / f"seed{seed}" / f"step_{milestones[0]:04d}")
    for ro in cfg["downstream"]["readouts"]:
        set_all_seeds(seed)
        m_chk = EventCausalityClassifier(
            encoder_checkpoint=sample_epath,
            mlp_hidden_size=int(ro["mlp_hidden_size"]),
            mlp_dropout=0.1,
            freeze_encoder=True,
            pretrained=True,
            pair_representation=str(ro["pair_representation"]),
        )
        got_sha = compute_state_dict_sha256(m_chk.pair_head)
        exp_sha = s8a_fairness["pre_verification"]["architectures"][ro["tag"]]["shared_init_pair_head_sha256"]
        assert got_sha == exp_sha, f"Pair-head init SHA mismatch for {ro['tag']}: {got_sha} vs {exp_sha}"
        del m_chk

    for ms in milestones:
        for cond in methods:
            pending = [
                ro
                for ro in cfg["downstream"]["readouts"]
                if f"frozen_{ro['tag']}_{cond}_step{ms:04d}" not in ds_records
                or not (REPO_ROOT / ds_records[f"frozen_{ro['tag']}_{cond}_step{ms:04d}"]["predictions_path"]).exists()
            ]
            if not pending:
                continue
            epath = str(ckpt_root / "mlm" / cond / f"seed{seed}" / f"step_{ms:04d}")
            set_all_seeds(seed)
            enc_m = EventCausalityClassifier(
                encoder_checkpoint=epath,
                mlp_hidden_size=256,
                mlp_dropout=0.0,
                freeze_encoder=True,
                pretrained=True,
                pair_representation="concat",
            ).to(device)
            tr_cache, tr_sec = build_frozen_mention_cache(enc_m, train_ds, pad_id, device, batch_size=16, fp16=True)
            dv_cache, dv_sec = build_frozen_mention_cache(enc_m, dev_ds, pad_id, device, batch_size=16, fp16=True)
            del enc_m
            _cleanup_cuda(device)
            print(f"[ds-frozen:{cond}@step{ms:04d}] Mention cache built in {tr_sec + dv_sec:.1f}s", flush=True)

            for ro in pending:
                rtag = str(ro["tag"])
                prep = str(ro["pair_representation"])
                hdim = int(ro["mlp_hidden_size"])
                key = f"frozen_{rtag}_{cond}_step{ms:04d}"
                tcfg = DownstreamTrainConfig(
                    condition_name=key,
                    encoder_checkpoint=epath,
                    mode="frozen",
                    seed=seed,
                    mlp_hidden_size=hdim,
                    mlp_dropout=0.1,
                    pair_representation=prep,
                    pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
                    microbatch_size=int(f_cfg["batch_size"]),
                    lr_head=float(f_cfg["lr_head"]),
                    weight_decay=float(f_cfg["weight_decay"]),
                    warmup_ratio=float(f_cfg["warmup_ratio"]),
                    max_grad_norm=float(f_cfg["max_grad_norm"]),
                    pos_weight=pos_weight,
                    epochs=int(f_cfg["epochs"]),
                    early_stopping_patience=int(f_cfg["early_stopping_patience"]),
                )
                f_res = train_frozen_probe_cached(tr_cache, dv_cache, dev_gold, tcfg, device, checkpoint_dir=None)
                pred_rel = f"{cfg['outputs']['predictions_dir']}/{key}.jsonl"
                save_predictions_jsonl(f_res["best_dev_predictions"], REPO_ROOT / pred_rel)
                hist = f_res["history"]
                ev_t = f_res["best_eval_tuned"]["end_to_end"]
                print(
                    f"  [{key}] ep={f_res['best_epoch']}/{len(hist)} "
                    f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% ({f_res['total_train_seconds']:.1f}s)",
                    flush=True,
                )
                ds_records[key] = {
                    "mode": "frozen",
                    "readout_tag": rtag,
                    "pair_representation": prep,
                    "mlp_hidden_size": hdim,
                    "condition": cond,
                    "milestone_update": ms,
                    "trajectory": "stage9a_common_3000",
                    "best_epoch": int(f_res["best_epoch"]),
                    "epochs_run": len(hist),
                    "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                    "train_seconds": round(float(f_res["total_train_seconds"]), 3),
                    "checkpoint_dir": "",
                    "predictions_path": pred_rel,
                    "nonfinite_skips": 0,
                }
                _atomic_write_json(rec_path, ds_records)
                del f_res
            del tr_cache, dv_cache
            _cleanup_cuda(device)

    print(f"[ds-frozen] Completed all 36 frozen evaluations.", flush=True)
    return ds_records


def run_phase_downstream_ft(
    cfg: Dict,
    report_dir: Path,
    ckpt_root: Path,
    tokenizer,
    device: torch.device,
    readout_tag: str,
) -> Dict:
    print(f"\n==================== DOWNSTREAM FINE-TUNING ({readout_tag}, 18 CKPTS) ====================", flush=True)
    s4_cfg, train_ds, dev_ds, dev_gold = _load_ds_common(cfg)
    ft_cfg = s4_cfg["finetuned_m0"]
    seed = int(cfg["downstream"]["seed"])
    pos_weight = float(cfg["downstream"]["pos_weight"])
    pad_id = int(tokenizer.pad_token_id)
    methods = list(cfg["conditions"]["mlm_methods"])
    milestones = [int(x) for x in cfg["mlm_training"]["milestones"]]
    save_ft_ms = set(int(x) for x in cfg["downstream"].get("save_finetuned_checkpoints_at_milestones", [3000]))

    ro = next(r for r in cfg["downstream"]["readouts"] if str(r["tag"]) == readout_tag)
    prep = str(ro["pair_representation"])
    hdim = int(ro["mlp_hidden_size"])

    preds_dir = REPO_ROOT / cfg["outputs"]["predictions_dir"]
    preds_dir.mkdir(parents=True, exist_ok=True)
    rec_path = report_dir / "downstream_run_records.json"
    ds_records: Dict[str, Dict] = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.exists() else {}

    for ms in milestones:
        for cond in methods:
            key = f"finetuned_{readout_tag}_{cond}_step{ms:04d}"
            if key in ds_records and (REPO_ROOT / ds_records[key]["predictions_path"]).exists():
                print(f"  [{key}] Already completed; reusing.", flush=True)
                continue
            epath = str(ckpt_root / "mlm" / cond / f"seed{seed}" / f"step_{ms:04d}")
            tcfg = DownstreamTrainConfig(
                condition_name=key,
                encoder_checkpoint=epath,
                mode="finetune",
                seed=seed,
                mlp_hidden_size=hdim,
                mlp_dropout=0.1,
                pair_representation=prep,
                pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
                microbatch_size=int(ft_cfg["microbatch_size"]),
                grad_accum_steps=int(ft_cfg["grad_accum_steps"]),
                eval_batch_size=int(ft_cfg["eval_batch_size"]),
                lr_encoder=float(ft_cfg["lr_encoder"]),
                lr_head=float(ft_cfg["lr_head"]),
                weight_decay=float(ft_cfg["weight_decay"]),
                warmup_ratio=float(ft_cfg["warmup_ratio"]),
                scheduler=str(ft_cfg["scheduler"]),
                max_grad_norm=float(ft_cfg["max_grad_norm"]),
                pos_weight=pos_weight,
                epochs=int(ft_cfg["epochs"]),
                early_stopping_patience=int(ft_cfg["early_stopping_patience"]),
                use_length_grouped_batching=bool(ft_cfg["use_length_grouped_batching"]),
                fp16=bool(ft_cfg["fp16"]),
            )
            save_ckpt_dir = (
                (ckpt_root / "downstream" / readout_tag / cond / f"step_{ms:04d}_finetuned_seed{seed}")
                if (readout_tag == "relational_h128" and ms in save_ft_ms)
                else None
            )
            ft_res = train_end_to_end(train_ds, dev_ds, dev_gold, pad_id, tcfg, device, checkpoint_dir=save_ckpt_dir)
            pred_rel = f"{cfg['outputs']['predictions_dir']}/{key}.jsonl"
            save_predictions_jsonl(ft_res["best_dev_predictions"], REPO_ROOT / pred_rel)
            hist = ft_res["history"]
            ev_t = ft_res["best_eval_tuned"]["end_to_end"]
            skips = int(ft_res.get("nonfinite_skips", 0))
            print(
                f"  [{key}] ep={ft_res['best_epoch']}/{len(hist)} "
                f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% "
                f"skips={skips} ({ft_res['total_train_seconds']:.1f}s)",
                flush=True,
            )
            ds_records[key] = {
                "mode": "finetuned",
                "readout_tag": readout_tag,
                "pair_representation": prep,
                "mlp_hidden_size": hdim,
                "condition": cond,
                "milestone_update": ms,
                "trajectory": "stage9a_common_3000",
                "best_epoch": int(ft_res["best_epoch"]),
                "epochs_run": len(hist),
                "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                "train_seconds": round(float(ft_res["total_train_seconds"]), 3),
                "checkpoint_dir": (str(save_ckpt_dir.relative_to(REPO_ROOT)) if save_ckpt_dir is not None else ""),
                "predictions_path": pred_rel,
                "nonfinite_skips": skips,
            }
            _atomic_write_json(rec_path, ds_records)
            del ft_res
            _cleanup_cuda(device)

    print(f"[ds-ft:{readout_tag}] Completed all 18 fine-tuned evaluations.", flush=True)
    return ds_records


def _compute_distance_tertile_recall(
    mp_list: Sequence[MentionPairPrediction],
    dev_gold: Sequence[GoldEventPair],
    dev_docs_by_id: Dict[str, ParsedDocument],
    threshold: float,
) -> Dict[str, float]:
    """Compute recall on close (<=15 tok), medium (16-60 tok), and far (>60 tok) causal event pairs."""
    agg = aggregate_mention_predictions_to_event_pairs(mp_list, aggregation="mean_logit")
    buckets: Dict[str, List[int]] = {"close_le15": [], "med_16_60": [], "far_gt60": []}
    for g in dev_gold:
        doc = dev_docs_by_id[g.doc_id]
        # Minimum token offset distance across mentions of src & tgt events
        src_offs = [m.doc_word_offset[0] for m in doc.mentions if m.event_id == g.src_event_id]
        tgt_offs = [m.doc_word_offset[0] for m in doc.mentions if m.event_id == g.tgt_event_id]
        if not src_offs or not tgt_offs:
            continue
        mdist = min(abs(a - b) for a in src_offs for b in tgt_offs)
        pred = agg.get((g.doc_id, g.src_event_id, g.tgt_event_id))
        hit = 1 if (pred is not None and pred.probability >= threshold) else 0
        if mdist <= 15:
            buckets["close_le15"].append(hit)
        elif mdist <= 60:
            buckets["med_16_60"].append(hit)
        else:
            buckets["far_gt60"].append(hit)
    return {
        "recall_dist_le15": round(float(np.mean(buckets["close_le15"])), 6) if buckets["close_le15"] else 0.0,
        "recall_dist_16_60": round(float(np.mean(buckets["med_16_60"])), 6) if buckets["med_16_60"] else 0.0,
        "recall_dist_gt60": round(float(np.mean(buckets["far_gt60"])), 6) if buckets["far_gt60"] else 0.0,
    }


def run_phase_analyze(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict:
    print("\n==================== PHASE 6: BOOTSTRAPS, INTERACTIONS, STRATIFIED DIAGNOSTICS & FIGURES ====================", flush=True)
    inp = cfg["inputs"]
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    dev_docs = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
    dev_docs_by_id = {d.doc_id: d for d in dev_docs}
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")

    milestones = [int(x) for x in cfg["mlm_training"]["milestones"]]
    param_counts = {"concat_h256": 393729, "relational_h128": 393473}

    all_ds_rows: List[Dict[str, object]] = []
    pred_lookup: Dict[Tuple[str, str, str, int, str], Path] = {}
    thr_lookup: Dict[Tuple[str, str, str, int, str], float] = {}

    # 1. Load verified M0 (0 updates) and historical dedicated_500 (M1-M6) from Stage 8B downstream_results.csv
    with (REPO_ROOT / inp["stage8b_downstream_csv"]).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cond = str(r["condition"])
            traj = "m0_base" if cond == "M0" else "historical_dedicated_500"
            ms = 0 if cond == "M0" else 500
            p = REPO_ROOT / r["predictions_path"]
            thr = float(r["threshold"])
            mp_list = _load_preds(p)
            drec = _compute_distance_tertile_recall(mp_list, dev_gold, dev_docs_by_id, thr)
            row_out = {
                "trajectory": traj,
                "milestone_update": ms,
                "mode": r["mode"],
                "readout_tag": r["readout_tag"],
                "pair_representation": r["pair_representation"],
                "mlp_hidden_size": int(r["mlp_hidden_size"]),
                "pair_head_params": int(r["pair_head_params"]),
                "condition": cond,
                "best_epoch": int(r["best_epoch"]),
                "epochs_run": int(r["epochs_run"]),
                "optimizer_steps_total": int(r["optimizer_steps_total"]),
                "train_seconds": float(r["train_seconds"]),
                "threshold": thr,
                "e2e_f1": float(r["e2e_f1"]),
                "e2e_ap": float(r["e2e_ap"]),
                "e2e_precision": float(r["e2e_precision"]),
                "e2e_recall": float(r["e2e_recall"]),
                "e2e_f1_thr05": float(r["e2e_f1_thr05"]),
                "cand_f1": float(r["cand_f1"]),
                "cand_ap": float(r["cand_ap"]),
                "tp": int(r["tp"]),
                "fp": int(r["fp"]),
                "fn": int(r["fn"]),
                "unreachable_fn": int(r["unreachable_fn"]),
                "participant_matched_ap": float(r["participant_matched_ap"]),
                "participant_matched_f1": float(r["participant_matched_f1"]),
                "participant_matched_auroc": float(r["participant_matched_auroc"]),
                "dir_rank_acc": float(r["dir_rank_acc"]),
                "reverse_fpr": float(r["reverse_fpr"]),
                "group0_fpr": float(r["group0_fpr"]),
                "group1_fpr": float(r["group1_fpr"]),
                "group2_fpr": float(r["group2_fpr"]),
                "cause_recall": float(r["cause_recall"]),
                "precond_recall": float(r["precond_recall"]),
                "within_sent_recall": float(r["within_sent_recall"]),
                "cross_sent_recall": float(r["cross_sent_recall"]),
                "in_window_recall": float(r["in_window_recall"]),
                "cross_window_recall": float(r["cross_window_recall"]),
                "forward_order_recall": float(r["forward_order_recall"]),
                "backward_order_recall": float(r["backward_order_recall"]),
                **drec,
                "predictions_path": r["predictions_path"],
            }
            all_ds_rows.append(row_out)
            pred_lookup[(r["mode"], r["readout_tag"], cond, ms, traj)] = p
            thr_lookup[(r["mode"], r["readout_tag"], cond, ms, traj)] = thr

    # 2. Evaluate all 72 Stage 9A common-trajectory downstream runs
    ds_records = json.loads((report_dir / "downstream_run_records.json").read_text(encoding="utf-8"))
    for key, rec in sorted(ds_records.items()):
        p = REPO_ROOT / rec["predictions_path"]
        mp_list = _load_preds(p)
        diag = evaluate_predictions_full_diagnostics(mp_list, dev_gold, dev_docs)
        thr = float(diag["threshold"])
        iw = compute_in_window_vs_cross_window_breakdown(p, dev_gold, dev_docs_by_id, dev_items, thr)
        drec = _compute_distance_tertile_recall(mp_list, dev_gold, dev_docs_by_id, thr)
        ms = int(rec["milestone_update"])
        cond = str(rec["condition"])
        traj = str(rec["trajectory"])
        row_out = {
            "trajectory": traj,
            "milestone_update": ms,
            "mode": rec["mode"],
            "readout_tag": rec["readout_tag"],
            "pair_representation": rec["pair_representation"],
            "mlp_hidden_size": int(rec["mlp_hidden_size"]),
            "pair_head_params": param_counts[rec["readout_tag"]],
            "condition": cond,
            "best_epoch": int(rec["best_epoch"]),
            "epochs_run": int(rec["epochs_run"]),
            "optimizer_steps_total": int(rec["optimizer_steps_total"]),
            "train_seconds": round(float(rec["train_seconds"]), 3),
            **diag,
            "in_window_recall": iw["in_window_recall"],
            "cross_window_recall": iw["cross_window_recall"],
            **drec,
            "predictions_path": rec["predictions_path"],
        }
        all_ds_rows.append(row_out)
        pred_lookup[(rec["mode"], rec["readout_tag"], cond, ms, traj)] = p
        thr_lookup[(rec["mode"], rec["readout_tag"], cond, ms, traj)] = thr

    cond_ord = {c: i for i, c in enumerate(["M0", "M1", "M2", "M3", "M4", "M5", "M6"])}
    traj_ord = {"m0_base": 0, "stage9a_common_3000": 1, "historical_dedicated_500": 2}
    all_ds_rows.sort(
        key=lambda r: (
            0 if r["mode"] == "frozen" else 1,
            0 if r["readout_tag"] == "relational_h128" else 1,
            traj_ord[str(r["trajectory"])],
            int(r["milestone_update"]),
            cond_ord[str(r["condition"])],
        )
    )
    _write_csv(all_ds_rows, report_dir / "downstream_results.csv")

    strat_cols = [
        "trajectory", "milestone_update", "mode", "readout_tag", "condition",
        "e2e_f1", "e2e_ap", "cause_recall", "precond_recall",
        "within_sent_recall", "cross_sent_recall", "in_window_recall", "cross_window_recall",
        "recall_dist_le15", "recall_dist_16_60", "recall_dist_gt60",
        "forward_order_recall", "backward_order_recall", "dir_rank_acc", "reverse_fpr",
        "group0_fpr", "group1_fpr", "group2_fpr", "participant_matched_ap", "participant_matched_f1",
        "participant_matched_auroc",
    ]
    _write_csv([{k: r[k] for k in strat_cols} for r in all_ds_rows], report_dir / "stratified_results.csv")

    # 3. Incremental resumable 2,000-resample paired document bootstraps across all milestones/readouts/modes
    b_resamples = int(cfg["downstream"]["evaluation"]["bootstrap_resamples"])
    b_seed = int(cfg["downstream"]["evaluation"]["bootstrap_seed"])
    comparisons = [
        ("M3 - M2", "M2", "M3"),
        ("M3 - M4", "M4", "M3"),
        ("M5 - M6", "M6", "M5"),
        ("M5 - M3", "M3", "M5"),
        ("M5 - M2", "M2", "M5"),
        ("M6 - M3", "M3", "M6"),
        ("M2 - M1", "M1", "M2"),
    ]
    paired_csv_path = report_dir / "paired_effect_sizes.csv"
    paired_rows: List[Dict[str, object]] = []
    done_keys = set()
    if paired_csv_path.exists():
        with paired_csv_path.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                r_clean = dict(r)
                r_clean["milestone_update"] = int(r["milestone_update"])
                for fk in ("f1_b", "f1_a", "f1_diff_pp", "f1_ci_low_pp", "f1_ci_high_pp", "f1_p_value",
                           "ap_b", "ap_a", "ap_diff_pp", "ap_ci_low_pp", "ap_ci_high_pp", "ap_p_value", "pm_ap_diff_pp"):
                    r_clean[fk] = float(r[fk])
                paired_rows.append(r_clean)
                done_keys.add((str(r["mode"]), str(r["readout_tag"]), int(r["milestone_update"]), str(r["comparison"])))

    row_lk = {
        (str(r["mode"]), str(r["readout_tag"]), str(r["condition"]), int(r["milestone_update"])): r
        for r in all_ds_rows
        if str(r["trajectory"]) == "stage9a_common_3000"
    }
    preds_cache: Dict[Tuple[str, str, str, int], List[MentionPairPrediction]] = {}
    total_needed = 2 * 2 * len(milestones) * len(comparisons)
    if len(done_keys) < total_needed:
        print(f"[analyze] Running paired doc bootstraps ({len(done_keys)}/{total_needed} cached)...", flush=True)
        for mode in ("finetuned", "frozen"):
            for rtag in ("relational_h128", "concat_h256"):
                for ms in milestones:
                    block_changed = False
                    for comp_name, model_a, model_b in comparisons:
                        dkey = (mode, rtag, ms, comp_name)
                        if dkey in done_keys:
                            continue
                        ka = (mode, rtag, model_a, ms)
                        kb = (mode, rtag, model_b, ms)
                        if ka not in preds_cache:
                            preds_cache[ka] = _load_preds(pred_lookup[(mode, rtag, model_a, ms, "stage9a_common_3000")])
                        if kb not in preds_cache:
                            preds_cache[kb] = _load_preds(pred_lookup[(mode, rtag, model_b, ms, "stage9a_common_3000")])
                        bt = paired_bootstrap_f1_and_ap(
                            preds_model_a=preds_cache[ka],
                            preds_model_b=preds_cache[kb],
                            gold_event_pairs=dev_gold,
                            threshold_a=thr_lookup[(mode, rtag, model_a, ms, "stage9a_common_3000")],
                            threshold_b=thr_lookup[(mode, rtag, model_b, ms, "stage9a_common_3000")],
                            num_resamples=b_resamples,
                            seed=b_seed,
                        )
                        ra = row_lk[ka]
                        rb = row_lk[kb]
                        paired_rows.append(
                            {
                                "mode": mode,
                                "readout_tag": rtag,
                                "milestone_update": ms,
                                "comparison": comp_name,
                                "model_b": model_b,
                                "model_a": model_a,
                                "f1_b": round(float(bt["f1_b"]), 6),
                                "f1_a": round(float(bt["f1_a"]), 6),
                                "f1_diff_pp": round(float(bt["f1_diff_pp"]), 4),
                                "f1_ci_low_pp": round(float(bt["f1_ci_low_pp"]), 4),
                                "f1_ci_high_pp": round(float(bt["f1_ci_high_pp"]), 4),
                                "f1_p_value": round(float(bt["f1_p_value_two_sided"]), 4),
                                "ap_b": round(float(bt["ap_b"]), 6),
                                "ap_a": round(float(bt["ap_a"]), 6),
                                "ap_diff_pp": round(float(bt["ap_diff_pp"]), 4),
                                "ap_ci_low_pp": round(float(bt["ap_ci_low_pp"]), 4),
                                "ap_ci_high_pp": round(float(bt["ap_ci_high_pp"]), 4),
                                "ap_p_value": round(float(bt["ap_p_value_two_sided"]), 4),
                                "pm_ap_diff_pp": round((float(rb["participant_matched_ap"]) - float(ra["participant_matched_ap"])) * 100.0, 4),
                            }
                        )
                        done_keys.add(dkey)
                        block_changed = True
                    # Free per-milestone cache & save incrementally
                    preds_cache.clear()
                    if block_changed:
                        _write_csv(paired_rows, paired_csv_path)
                        print(f"  [bootstrap] Saved {mode} / {rtag} / step_{ms:04d} ({len(done_keys)}/{total_needed})", flush=True)

    # 4. Budget interactions relative to common-trajectory 500-update anchor
    budget_inter_rows = compute_budget_interactions(paired_rows, baseline_milestone=500, target_milestones=(1500, 3000))
    _write_csv(budget_inter_rows, report_dir / "budget_interactions.csv")

    # 5. Prediction agreement at 500, 1500, 3000 in primary fine-tuned relational_h128
    dev_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in dev_gold}
    agreement: Dict[str, Dict] = {}
    for ms in milestones:
        agr_ms = {}
        for comp_name, ma, mb in (("M5_vs_M6", "M6", "M5"), ("M3_vs_M2", "M2", "M3"), ("M3_vs_M4", "M4", "M3"), ("M5_vs_M3", "M3", "M5")):
            agr_ms[comp_name] = compute_pair_prediction_agreement(
                preds_a=_load_preds(pred_lookup[("finetuned", "relational_h128", ma, ms, "stage9a_common_3000")]),
                preds_b=_load_preds(pred_lookup[("finetuned", "relational_h128", mb, ms, "stage9a_common_3000")]),
                thr_a=thr_lookup[("finetuned", "relational_h128", ma, ms, "stage9a_common_3000")],
                thr_b=thr_lookup[("finetuned", "relational_h128", mb, ms, "stage9a_common_3000")],
                gold_keys=dev_gold_keys,
            )
        agreement[f"step_{ms:04d}_ft_relational_h128"] = agr_ms

    # 6. Render all 8 publication-quality PNG + PDF figures
    train_step_rows = json.loads((report_dir / "train_step_history.json").read_text(encoding="utf-8"))
    with (report_dir / "training_history.csv").open("r", encoding="utf-8") as f:
        val_hist_rows = list(csv.DictReader(f))
    with (report_dir / "masking_exposure_analysis.csv").open("r", encoding="utf-8") as f:
        exp_rows = list(csv.DictReader(f))
    pv_res = json.loads((report_dir / "partner_visibility_summary.json").read_text(encoding="utf-8"))
    with (report_dir / "representation_similarity.csv").open("r", encoding="utf-8") as f:
        repr_rows = list(csv.DictReader(f))
    with (report_dir / "diagnostic_probe_results.csv").open("r", encoding="utf-8") as f:
        probe_rows = list(csv.DictReader(f))

    fig_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    figures = {
        "fig1_mlm_loss_vs_updates": plot_fig1_mlm_loss_vs_updates(train_step_rows, val_hist_rows, fig_dir),
        "fig2_mlm_accuracy_vs_updates": plot_fig2_mlm_accuracy_vs_updates(val_hist_rows, fig_dir),
        "fig3_exposure_coverage_saturation": plot_fig3_exposure_coverage_saturation(exp_rows, fig_dir),
        "fig4_partner_visibility_vs_updates": plot_fig4_partner_visibility_vs_updates(
            pv_res["results"], pv_res["m5_vs_m6_contrasts"], fig_dir
        ),
        "fig5_repr_and_probes_vs_updates": plot_fig5_repr_and_probes_vs_updates(repr_rows, probe_rows, fig_dir),
        "fig6_downstream_vs_budget": plot_fig6_downstream_vs_budget(all_ds_rows, fig_dir),
        "fig7_paired_effects_vs_budget": plot_fig7_paired_effects_vs_budget(paired_rows, budget_inter_rows, fig_dir),
        "fig8_participant_matched_edge_vs_budget": plot_fig8_participant_matched_edge_vs_budget(all_ds_rows, fig_dir),
    }

    # 7. Assemble fairness_audit.json & summary.json
    manifest = json.loads((report_dir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    with (report_dir / "mlm_milestone_results.csv").open("r", encoding="utf-8") as f:
        mlm_ms_rows = list(csv.DictReader(f))

    fairness_audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "9A",
        "seed": int(cfg["mlm_training"]["seed"]),
        "held_out_eval_accessed": False,
        "dataset_hashes": manifest["dataset_hashes"],
        "mlm_parity_checks": manifest["parity_checks"],
        "all_mlm_transfer_max_abs_diff_zero": all(
            float(c["transfer_max_abs_hidden_diff"]) == 0.0 for c in manifest["checkpoints"]
        ),
        "downstream_total_runs": len(ds_records),
        "downstream_all_zero_nonfinite_skips": all(int(r.get("nonfinite_skips", 0)) == 0 for r in ds_records.values()),
    }
    _atomic_write_json(report_dir / "fairness_audit.json", fairness_audit)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "9A",
        "held_out_eval_accessed": False,
        "mlm_milestone_results": mlm_ms_rows,
        "masking_exposure_analysis": exp_rows,
        "partner_visibility_strata_metadata": pv_res["strata_metadata"],
        "partner_visibility_m5_vs_m6_contrasts": pv_res["m5_vs_m6_contrasts"],
        "downstream_results": all_ds_rows,
        "paired_effect_sizes": paired_rows,
        "budget_interactions": budget_inter_rows,
        "prediction_agreement": agreement,
        "figures": figures,
    }
    _atomic_write_json(report_dir / "summary.json", summary)
    print("[analyze] Stage 9A analysis, CSVs, JSONs, and 8 PNG+PDF figures generated cleanly!", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage 9A — Longer Matched-Budget Intermediate MLM Training.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage9a.yaml")
    parser.add_argument(
        "--phase",
        choices=(
            "train_mlm",
            "mlm_diag",
            "downstream_frozen",
            "downstream_ft_rel",
            "downstream_ft_concat",
            "analyze",
            "all",
        ),
        default="all",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    ckpt_root = REPO_ROOT / cfg["outputs"]["checkpoints_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    tokenizer = load_distilroberta_tokenizer(cfg["model"]["base_checkpoint"], add_prefix_space=True)

    all_phases = (
        "train_mlm",
        "mlm_diag",
        "downstream_frozen",
        "downstream_ft_rel",
        "downstream_ft_concat",
        "analyze",
    )
    phases = all_phases if args.phase == "all" else (args.phase,)

    exec_log_path = report_dir / "execution_log.json"
    prev_timings: Dict[str, float] = {}
    if exec_log_path.exists():
        try:
            prev_timings = dict(json.loads(exec_log_path.read_text(encoding="utf-8")).get("phase_timings_seconds", {}))
        except Exception:
            prev_timings = {}

    for ph in phases:
        tp = time.perf_counter()
        if ph == "train_mlm":
            run_phase_train_mlm(cfg, report_dir, ckpt_root, tokenizer, device)
        elif ph == "mlm_diag":
            run_phase_mlm_diag(cfg, report_dir, ckpt_root, tokenizer, device)
        elif ph == "downstream_frozen":
            run_phase_downstream_frozen(cfg, report_dir, ckpt_root, tokenizer, device)
        elif ph == "downstream_ft_rel":
            run_phase_downstream_ft(cfg, report_dir, ckpt_root, tokenizer, device, readout_tag="relational_h128")
        elif ph == "downstream_ft_concat":
            run_phase_downstream_ft(cfg, report_dir, ckpt_root, tokenizer, device, readout_tag="concat_h256")
        elif ph == "analyze":
            run_phase_analyze(cfg, report_dir, ckpt_root, tokenizer, device)
        prev_timings[ph] = round(time.perf_counter() - tp, 2)

        exec_log = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "last_command": f"scripts/run_stage9a.py --config {args.config} --phase {args.phase}",
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "cuda_device": device_name,
            "held_out_eval_accessed": False,
            "phase_timings_seconds": prev_timings,
            "total_recorded_seconds": round(sum(prev_timings.values()), 2),
            "total_recorded_minutes": round(sum(prev_timings.values()) / 60.0, 2),
            "unresolved_errors": [],
        }
        _atomic_write_json(exec_log_path, exec_log)

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\n[stage9a] Finished phases {list(phases)} in {elapsed:.1f}s ({elapsed/60.0:.2f} min).", flush=True)


if __name__ == "__main__":
    main()
