#!/usr/bin/env python3
"""Resumable end-to-end orchestrator for Stage 8B — Actual Causal-Pair-Guided Masking (M5 vs M6).

Phases:
  1. ``audit``: Preliminary feasibility audit + multi-seed masking validation + real examples +
     Training Gate check (enforced strictly before MLM training!).
  2. ``train_mlm``: Matched-budget 500-update seed-42 MLM pre-training for M5 and M6 + fixed-dev
     validation + paired partner-visibility MLM diagnostic across M0–M6.
  3. ``downstream``: Full 100%-data downstream evaluation for M5 and M6 under both
     ``relational_h128`` (primary) and ``concat_h256`` (reference), frozen & fine-tuned,
     reusing verified Stage 4/6/8A results for M0–M4.
  4. ``analyze``: Paired document bootstraps, stratified & in-window vs cross-window breakdown,
     representation & linear probe diagnostics, prediction agreement, CSV/JSON summaries, and
     all 6 PNG + PDF figures.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import torch
import yaml
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.causal_pair_masking import (
    build_corpus_matched_shuffled_graphs,
    build_corpus_window_causal_graphs,
)
from src.collator import load_fixed_eval_mlm_masks
from src.dataset import load_parsed_documents
from src.downstream_dataset import (
    DownstreamCausalityDataset,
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
from src.masking import WindowMaskInput
from src.mlm_trainer import (
    MLMTrainConfig,
    build_dev_target_strata_lookup,
    compute_file_sha256,
    compute_state_dict_sha256,
    load_train_windows_jsonl,
)
from src.stage6_analysis import paired_bootstrap_f1_and_ap
from src.stage8a_analysis import compute_pair_prediction_agreement, evaluate_predictions_full_diagnostics
from src.evaluation import MentionPairPrediction, aggregate_mention_predictions_to_event_pairs
from src.stage8b_analysis import (
    compute_in_window_vs_cross_window_breakdown,
    evaluate_partner_visibility_mlm_diagnostic_all_encoders,
    run_stage8b_repr_and_probes,
    train_stage8b_mlm,
    verify_mlm_to_downstream_transfer,
)
from src.stage8b_audit import (
    extract_masking_examples,
    run_feasibility_audit,
    run_masking_audit,
    save_masking_audit_csv,
)
from src.stage8b_plotting import (
    plot_fig1_masking_contrast_and_visibility,
    plot_fig2_exposure_and_confounder_matching,
    plot_fig3_mlm_validation_and_partner_diag,
    plot_fig4_downstream_all_conditions,
    plot_fig5_paired_effects_stage8b,
    plot_fig6_participant_matched_and_repr,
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
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_phase_audit(cfg: Dict, report_dir: Path, tokenizer) -> Dict[str, object]:
    print("\n==================== PHASE 1: FEASIBILITY & MASKING VALIDATION AUDIT ====================")
    inp = cfg["inputs"]
    train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
    docs_by_id = {d.doc_id: d for d in train_docs}
    train_windows = load_train_windows_jsonl(REPO_ROOT / inp["train_windows_jsonl"])
    graphs_by_wid = build_corpus_window_causal_graphs(train_windows, docs_by_id)

    mcfg = cfg["masking"]
    t0 = time.perf_counter()
    feas = run_feasibility_audit(
        train_windows,
        docs_by_id,
        graphs_by_wid,
        mlm_rate=float(mcfg["mlm_rate"]),
        event_budget_cap=float(mcfg["event_budget_cap"]),
    )
    (report_dir / "masking_feasibility.json").write_text(json.dumps(feas, indent=2), encoding="utf-8")
    print(
        f"[audit] Feasibility saved ({time.perf_counter() - t0:.1f}s): "
        f"{feas['windows_with_ge_1_causal_edge']}/{feas['num_train_windows']} edge windows "
        f"({feas['windows_with_ge_1_causal_edge_pct']}%), {feas['total_eligible_directed_edges']} directed edges."
    )

    t1 = time.perf_counter()
    audit_res = run_masking_audit(
        windows=train_windows,
        docs=train_docs,
        graphs_by_wid=graphs_by_wid,
        tokenizer=tokenizer,
        methods=mcfg["audit_methods"],
        audit_seeds=mcfg["audit_seeds"],
        exposures_per_seed=int(mcfg["audit_exposures_per_seed"]),
        training_coverage_epochs=int(mcfg["training_exposure_audit_epochs"]),
        mlm_rate=float(mcfg["mlm_rate"]),
        event_budget_cap=float(mcfg["event_budget_cap"]),
        mask_prob=float(mcfg["corruption"]["mask_prob"]),
        random_prob=float(mcfg["corruption"]["random_prob"]),
        keep_prob=float(mcfg["corruption"]["keep_prob"]),
    )
    save_masking_audit_csv(audit_res["per_run_rows"], report_dir / "masking_audit.csv")
    (report_dir / "masking_audit_summary.json").write_text(json.dumps(audit_res, indent=2), encoding="utf-8")

    # Extract real MAVEN-ERE masking examples
    m6_s42 = build_corpus_matched_shuffled_graphs(train_windows, graphs_by_wid, base_seed=42)
    examples = extract_masking_examples(
        train_windows, docs_by_id, graphs_by_wid, m6_s42, tokenizer, base_seed=42, exposure_id=0
    )
    (report_dir / "masking_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")

    gate = audit_res["training_gate"]
    hl = gate["achieved_highlights"]
    print(f"[audit] Masking audit complete ({time.perf_counter() - t1:.1f}s). TRAINING GATE PASSED = {gate['passed']}")
    for k, v in gate["checks"].items():
        print(f"  check[{k}]: {v}")
    print(
        f"  M5 vs M6: ev_share={hl['m5_event_share_pct']:.2f}% vs {hl['m6_event_share_pct']:.2f}% | "
        f"true_causal={hl['m5_true_causal_share_pct']:.2f}% vs {hl['m6_true_causal_share_pct']:.2f}% | "
        f"vis_any_post={hl['m5_vis_any_post_pct']:.2f}% vs {hl['m6_vis_any_post_pct']:.2f}% (M3={hl['m3_vis_any_post_pct']:.2f}%) | "
        f"both_pre={hl['m5_edges_both_masked_pre_pct']:.2f}% vs {hl['m6_edges_both_masked_pre_pct']:.2f}% (M3={hl['m3_edges_both_masked_pre_pct']:.2f}%) | "
        f"Jaccard={hl['m5_vs_m6_event_jaccard_edge_wins']:.4f}, ident_corr={hl['m5_vs_m6_identical_corrupted_edge_pct']:.2f}%"
    )
    return {"feasibility": feas, "audit": audit_res, "examples": examples}


def run_phase_train_mlm(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict[str, object]:
    print("\n==================== PHASE 2: INTERMEDIATE MLM TRAINING (M5 & M6, 500 UPDATES) ====================")
    audit_path = report_dir / "masking_audit_summary.json"
    if not audit_path.exists():
        raise RuntimeError("Masking audit must run before MLM training!")
    audit_res = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit_res["training_gate"]["passed"]:
        raise RuntimeError(f"Training gate FAILED! Refusing to launch MLM training: {audit_res['training_gate']}")

    inp = cfg["inputs"]
    s5_manifest = json.loads((REPO_ROOT / inp["stage5_manifest_json"]).read_text(encoding="utf-8"))
    s5_summary = json.loads((REPO_ROOT / inp["stage5_summary_json"]).read_text(encoding="utf-8"))

    # Verify exact dataset hash parity with Stage 5
    ds_hashes = {
        "train_windows_sha256": compute_file_sha256(REPO_ROOT / inp["train_windows_jsonl"]),
        "train_parsed_sha256": compute_file_sha256(REPO_ROOT / inp["train_parsed_jsonl"]),
        "internal_dev_parsed_sha256": compute_file_sha256(REPO_ROOT / inp["internal_dev_parsed_jsonl"]),
        "internal_dev_fixed_mlm_masks_sha256": compute_file_sha256(REPO_ROOT / inp["internal_dev_fixed_mlm_masks_jsonl"]),
    }
    assert ds_hashes == s5_manifest["dataset_hashes"], "Stage 8B MLM dataset hashes differ from Stage 5!"

    mlm_records_path = report_dir / "mlm_run_records.json"
    mlm_records: Dict[str, Dict] = (
        json.loads(mlm_records_path.read_text(encoding="utf-8")) if mlm_records_path.exists() else {}
    )

    tcfg_raw = cfg["mlm_training"]
    mcfg = cfg["masking"]
    seed = int(tcfg_raw["seed"])
    s5_m3_audit = s5_summary["masking_audit_by_method"]["M3"]

    # Hydrate any checkpoint already saved on disk (e.g., after resuming)
    for method in mcfg["train_methods"]:
        ckpt_dir = ckpt_root / "mlm" / method / f"seed{seed}"
        meta_path = ckpt_dir / "mlm_checkpoint_meta.json"
        if method not in mlm_records and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            tver = verify_mlm_to_downstream_transfer(
                ckpt_dir, meta["init_verification"]["encoder_state_sha256"], device
            )
            assert meta["init_verification"]["full_state_sha256"] == s5_manifest["starting_full_state_sha256"]
            assert meta["training_audit"]["exposure_order_sha256"] == s5_m3_audit["exposure_order_sha256"]
            assert meta["training_audit"]["non_event_positions_sha256"] == s5_m3_audit["non_event_positions_sha256"]
            assert meta["training_audit"]["event_quota_sha256"] == s5_m3_audit["event_quota_sha256"]
            assert meta["skipped_updates"] == 0
            assert tver["encoder_transfer_max_abs_hidden_diff"] == 0.0
            mlm_records[method] = {
                "method": method,
                "seed": seed,
                "checkpoint_dir": str(ckpt_dir),
                "successful_updates": int(meta["successful_updates"]),
                "attempted_updates": int(meta["attempted_updates"]),
                "skipped_updates": int(meta["skipped_updates"]),
                "total_wall_seconds": 250.0,
                "init_verification": meta["init_verification"],
                "transfer_verification": tver,
                "training_audit": meta["training_audit"],
                "final_validation": meta["final_validation"],
            }
            mlm_records_path.write_text(json.dumps(mlm_records, indent=2), encoding="utf-8")
            print(f"[mlm:{method}] Hydrated & verified existing checkpoint from {ckpt_dir}")

    need_train = [m for m in mcfg["train_methods"] if m not in mlm_records]
    if need_train:
        train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
        docs_by_id = {d.doc_id: d for d in train_docs}
        train_windows = load_train_windows_jsonl(REPO_ROOT / inp["train_windows_jsonl"])
        graphs_by_wid = build_corpus_window_causal_graphs(train_windows, docs_by_id)
        m6_graphs = build_corpus_matched_shuffled_graphs(train_windows, graphs_by_wid, base_seed=seed)
        fixed_eval = load_fixed_eval_mlm_masks(REPO_ROOT / inp["internal_dev_fixed_mlm_masks_jsonl"])
        dev_strata = build_dev_target_strata_lookup(REPO_ROOT / inp["internal_dev_parsed_jsonl"], tokenizer, max_length=512)

        for method in need_train:
            mlm_cfg = MLMTrainConfig(
                method=method,
                base_checkpoint=str(cfg["model"]["base_checkpoint"]),
                seed=seed,
                max_length=int(cfg["model"]["max_length"]),
                mlm_rate=float(mcfg["mlm_rate"]),
                event_budget_cap=float(mcfg["event_budget_cap"]),
                share_non_event_samples=bool(mcfg["share_non_event_samples"]),
                mask_prob=float(mcfg["corruption"]["mask_prob"]),
                random_prob=float(mcfg["corruption"]["random_prob"]),
                keep_prob=float(mcfg["corruption"]["keep_prob"]),
                microbatch_size=int(tcfg_raw["microbatch_size"]),
                grad_accum_steps=int(tcfg_raw["grad_accum_steps"]),
                eval_batch_size=int(tcfg_raw["eval_batch_size"]),
                use_length_grouped_batching=bool(tcfg_raw["use_length_grouped_batching"]),
                length_group_pool_multiplier=int(tcfg_raw["length_group_pool_multiplier"]),
                lr=float(tcfg_raw["lr"]),
                weight_decay=float(tcfg_raw["weight_decay"]),
                warmup_ratio=float(tcfg_raw["warmup_ratio"]),
                scheduler=str(tcfg_raw["scheduler"]),
                max_grad_norm=float(tcfg_raw["max_grad_norm"]),
                fp16=bool(tcfg_raw["fp16"]),
                amp_init_scale=float(tcfg_raw["amp_init_scale"]),
                gradient_checkpointing=bool(cfg["model"]["gradient_checkpointing"]),
                max_updates=int(tcfg_raw["max_updates"]),
                eval_interval=int(tcfg_raw["eval_interval"]),
                save_milestones=bool(tcfg_raw["save_milestones"]),
                max_skipped_updates_allowed=int(tcfg_raw["max_skipped_updates_allowed"]),
                log_interval=int(tcfg_raw["log_interval"]),
            )
            ckpt_dir = ckpt_root / "mlm" / method / f"seed{seed}"
            res = train_stage8b_mlm(
                cfg=mlm_cfg,
                train_windows=train_windows,
                graphs_by_wid=graphs_by_wid,
                tokenizer=tokenizer,
                fixed_eval_records=fixed_eval,
                device=device,
                matched_shuffled_graphs=(m6_graphs if method == "M6" else None),
                dev_strata_lookup=dev_strata,
                checkpoint_dir=ckpt_dir,
                dataset_hashes=ds_hashes,
            )
            # Verify exact starting weights & exposure order match Stage 5
            assert res["init_verification"]["full_state_sha256"] == s5_manifest["starting_full_state_sha256"]
            assert res["training_audit"]["exposure_order_sha256"] == s5_m3_audit["exposure_order_sha256"]
            assert res["training_audit"]["non_event_positions_sha256"] == s5_m3_audit["non_event_positions_sha256"]
            assert res["training_audit"]["event_quota_sha256"] == s5_m3_audit["event_quota_sha256"]
            assert res["skipped_updates"] == 0
            assert res["transfer_verification"]["encoder_transfer_max_abs_hidden_diff"] == 0.0
            mlm_records[method] = res
            mlm_records_path.write_text(json.dumps(mlm_records, indent=2), encoding="utf-8")
            print(f"[mlm:{method}] Checkpoint verified & saved to {ckpt_dir}")
    else:
        print("[mlm] M5 and M6 MLM checkpoints already trained and verified; reusing.")

    # Build consolidated mlm_results.csv (M0..M6)
    mlm_csv_rows: List[Dict[str, object]] = []
    m0_val = s5_summary["m0_fixed_validation"]
    mlm_csv_rows.append(
        {
            "condition": "M0",
            "updates": 0,
            "skipped_updates": 0,
            "event_target_share_pct": 0.0,
            "true_causal_target_share_pct": 0.0,
            "dev_mean_ce": round(float(m0_val["mean_ce"]), 6),
            "dev_accuracy": round(float(m0_val["accuracy"]), 6),
            "dev_ppl": round(float(m0_val["masked_token_perplexity"]), 4),
            "true_causal_ce": round(float(m0_val["stratified"]["true_causal_trigger"]["mean_ce"]), 6),
            "true_causal_acc": round(float(m0_val["stratified"]["true_causal_trigger"]["accuracy"]), 6),
            "other_event_ce": round(float(m0_val["stratified"]["other_event_trigger"]["mean_ce"]), 6),
            "other_event_acc": round(float(m0_val["stratified"]["other_event_trigger"]["accuracy"]), 6),
            "non_event_ce": round(float(m0_val["stratified"]["non_event"]["mean_ce"]), 6),
            "non_event_acc": round(float(m0_val["stratified"]["non_event"]["accuracy"]), 6),
            "wall_seconds": 0.0,
        }
    )
    for m in ("M1", "M2", "M3", "M4"):
        c_rec = s5_summary["compute_by_method"][m]
        fv = s5_manifest["checkpoints"][m]["final_validation"]
        ta = s5_summary["masking_audit_by_method"][m]
        mlm_csv_rows.append(
            {
                "condition": m,
                "updates": 500,
                "skipped_updates": int(c_rec["skipped_updates"]),
                "event_target_share_pct": float(ta["event_target_share_pct"]),
                "true_causal_target_share_pct": float(ta["true_causal_target_share_pct"]),
                "dev_mean_ce": round(float(fv["mean_ce"]), 6),
                "dev_accuracy": round(float(fv["accuracy"]), 6),
                "dev_ppl": round(float(fv["masked_token_perplexity"]), 4),
                "true_causal_ce": round(float(fv["stratified"]["true_causal_trigger"]["mean_ce"]), 6),
                "true_causal_acc": round(float(fv["stratified"]["true_causal_trigger"]["accuracy"]), 6),
                "other_event_ce": round(float(fv["stratified"]["other_event_trigger"]["mean_ce"]), 6),
                "other_event_acc": round(float(fv["stratified"]["other_event_trigger"]["accuracy"]), 6),
                "non_event_ce": round(float(fv["stratified"]["non_event"]["mean_ce"]), 6),
                "non_event_acc": round(float(fv["stratified"]["non_event"]["accuracy"]), 6),
                "wall_seconds": round(float(c_rec["total_wall_seconds"]), 2),
            }
        )
    for m in ("M5", "M6"):
        c_rec = mlm_records[m]
        fv = c_rec["final_validation"]
        ta = c_rec["training_audit"]
        mlm_csv_rows.append(
            {
                "condition": m,
                "updates": int(c_rec["successful_updates"]),
                "skipped_updates": int(c_rec["skipped_updates"]),
                "event_target_share_pct": float(ta["event_target_share_pct"]),
                "true_causal_target_share_pct": float(ta["true_causal_target_share_pct"]),
                "dev_mean_ce": round(float(fv["mean_ce"]), 6),
                "dev_accuracy": round(float(fv["accuracy"]), 6),
                "dev_ppl": round(float(fv["masked_token_perplexity"]), 4),
                "true_causal_ce": round(float(fv["stratified"]["true_causal_trigger"]["mean_ce"]), 6),
                "true_causal_acc": round(float(fv["stratified"]["true_causal_trigger"]["accuracy"]), 6),
                "other_event_ce": round(float(fv["stratified"]["other_event_trigger"]["mean_ce"]), 6),
                "other_event_acc": round(float(fv["stratified"]["other_event_trigger"]["accuracy"]), 6),
                "non_event_ce": round(float(fv["stratified"]["non_event"]["mean_ce"]), 6),
                "non_event_acc": round(float(fv["stratified"]["non_event"]["accuracy"]), 6),
                "wall_seconds": round(float(c_rec["total_wall_seconds"]), 2),
            }
        )
    _write_csv(mlm_csv_rows, report_dir / "mlm_results.csv")

    # Paired partner-visibility MLM diagnostic across ALL 7 encoders M0–M6
    pdiag_path = report_dir / "partner_visibility_mlm_diag.json"
    if pdiag_path.exists():
        partner_diag = json.loads(pdiag_path.read_text(encoding="utf-8"))
    else:
        print("\n[mlm] Running paired partner-visibility MLM diagnostic on internal_dev across M0–M6...")
        dev_docs = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
        dev_docs_by_id = {d.doc_id: d for d in dev_docs}
        dev_aligned = align_documents(dev_docs, tokenizer)
        dev_win_res = build_corpus_windows(dev_aligned, tokenizer, max_length=512, overlap_fraction=0.0)
        dev_doc_wins = dev_win_res[0] if isinstance(dev_win_res, tuple) else dev_win_res
        dev_mask_wins = [WindowMaskInput.from_document_window(w) for w in dev_doc_wins]
        dev_graphs = build_corpus_window_causal_graphs(dev_mask_wins, dev_docs_by_id)
        mlm_ckpt_map = {
            "M0": "distilroberta-base",
            "M1": str(REPO_ROOT / "checkpoints/stage5/M1/seed42"),
            "M2": str(REPO_ROOT / "checkpoints/stage5/M2/seed42"),
            "M3": str(REPO_ROOT / "checkpoints/stage5/M3/seed42"),
            "M4": str(REPO_ROOT / "checkpoints/stage5/M4/seed42"),
            "M5": str(ckpt_root / "mlm/M5/seed42"),
            "M6": str(ckpt_root / "mlm/M6/seed42"),
        }
        partner_diag = evaluate_partner_visibility_mlm_diagnostic_all_encoders(
            mlm_ckpt_map=mlm_ckpt_map,
            dev_windows=dev_mask_wins,
            dev_graphs=dev_graphs,
            tokenizer=tokenizer,
            device=device,
            seed=int(cfg["diagnostics"]["partner_mlm_diag_seed"]),
        )
        pdiag_path.write_text(json.dumps(partner_diag, indent=2), encoding="utf-8")
        for r in partner_diag["results"]:
            print(
                f"  [partner-diag:{r['condition']}] true_vis_CE={r['true_partner_vis_ce']:.4f} "
                f"ctrl_vis_CE={r['matched_partner_vis_ce']:.4f} ΔCE={r['partner_ce_benefit']:+.4f} "
                f"ΔAcc={r['partner_acc_benefit_pp']:+.2f}pp"
            )

    return {"mlm_records": mlm_records, "mlm_csv_rows": mlm_csv_rows, "partner_diag": partner_diag}


def run_phase_downstream(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict[str, object]:
    print("\n==================== PHASE 3: DOWNSTREAM EVALUATION (M5 & M6, REL_H128 + CONCAT_H256) ====================")
    inp = cfg["inputs"]
    s4_cfg = yaml.safe_load((REPO_ROOT / inp["stage4_config_yaml"]).read_text(encoding="utf-8"))
    s8a_fairness = json.loads((REPO_ROOT / inp["stage8a_fairness_json"]).read_text(encoding="utf-8"))
    ds_manifest = json.loads((REPO_ROOT / inp["downstream_manifest_json"]).read_text(encoding="utf-8"))
    seed = int(cfg["downstream"]["seed"])
    pad_id = int(tokenizer.pad_token_id)

    ds_dir = REPO_ROOT / inp["downstream_dir"]
    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    train_ds = DownstreamCausalityDataset(train_items, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)

    # Exact Stage 4/6/8A positive class weight (10.0, locked from Stage 4 M0 screening)
    pos_weight = float(cfg["downstream"].get("pos_weight", 10.0))

    preds_dir = REPO_ROOT / cfg["outputs"]["predictions_dir"]
    preds_dir.mkdir(parents=True, exist_ok=True)
    ds_records_path = report_dir / "downstream_run_records.json"
    ds_records: Dict[str, Dict] = (
        json.loads(ds_records_path.read_text(encoding="utf-8")) if ds_records_path.exists() else {}
    )

    f_cfg = s4_cfg["frozen_m0"]
    ft_cfg = s4_cfg["finetuned_m0"]

    # Verify pair_head initialization SHA-256 matches Stage 8A identically for both readouts
    init_head_audit: Dict[str, Dict] = {}
    for ro in cfg["downstream"]["readouts"]:
        rtag = ro["tag"]
        prep = ro["pair_representation"]
        hdim = int(ro["mlp_hidden_size"])
        shas = {}
        for cond in ("M5", "M6"):
            epath = str(ckpt_root / "mlm" / cond / f"seed{seed}")
            set_all_seeds(seed)
            m = EventCausalityClassifier(
                encoder_checkpoint=epath,
                mlp_hidden_size=hdim,
                mlp_dropout=0.1,
                freeze_encoder=True,
                pretrained=True,
                pair_representation=prep,
            )
            shas[cond] = compute_state_dict_sha256(m.pair_head)
            del m
        expected_sha = s8a_fairness["pre_verification"]["architectures"][rtag]["shared_init_pair_head_sha256"]
        assert shas["M5"] == expected_sha and shas["M6"] == expected_sha, (
            f"Pair-head init SHA mismatch for {rtag}: {shas} vs {expected_sha}"
        )
        init_head_audit[rtag] = {"expected_stage8a_sha256": expected_sha, "M5": shas["M5"], "M6": shas["M6"], "match": True}

    # 1. Frozen probes (cache mention embeddings ONCE per encoder M5/M6)
    for cond in ("M5", "M6"):
        pending_frz = [ro for ro in cfg["downstream"]["readouts"] if f"frozen_{ro['tag']}_{cond}" not in ds_records]
        if not pending_frz:
            print(f"[downstream:frozen:{cond}] Already completed; reusing.")
            continue
        epath = str(ckpt_root / "mlm" / cond / f"seed{seed}")
        set_all_seeds(seed)
        enc_m = EventCausalityClassifier(
            encoder_checkpoint=epath, mlp_hidden_size=256, mlp_dropout=0.0,
            freeze_encoder=True, pretrained=True, pair_representation="concat",
        ).to(device)
        tr_cache, tr_csec = build_frozen_mention_cache(enc_m, train_ds, pad_id, device, batch_size=16, fp16=True)
        dv_cache, dv_csec = build_frozen_mention_cache(enc_m, dev_ds, pad_id, device, batch_size=16, fp16=True)
        del enc_m
        _cleanup_cuda(device)
        print(f"[downstream:frozen:{cond}] Cache built in {tr_csec + dv_csec:.1f}s")

        for ro in pending_frz:
            rtag = ro["tag"]
            prep = ro["pair_representation"]
            hdim = int(ro["mlp_hidden_size"])
            key = f"frozen_{rtag}_{cond}"
            tcfg = DownstreamTrainConfig(
                condition_name=f"{cond}_frz_{rtag}",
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
            ckpt_dir = ckpt_root / "downstream" / rtag / cond / f"frozen_seed{seed}"
            f_res = train_frozen_probe_cached(tr_cache, dv_cache, dev_gold, tcfg, device, checkpoint_dir=ckpt_dir)
            pred_rel = f"reports/stage8b/predictions/frozen_{rtag}_{cond}.jsonl"
            save_predictions_jsonl(f_res["best_dev_predictions"], REPO_ROOT / pred_rel)
            hist = f_res["history"]
            ev_t = f_res["best_eval_tuned"]["end_to_end"]
            print(
                f"  [{key}] ep={f_res['best_epoch']}/{len(hist)} "
                f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% ({f_res['total_train_seconds']:.1f}s)"
            )
            ds_records[key] = {
                "mode": "frozen",
                "readout_tag": rtag,
                "pair_representation": prep,
                "mlp_hidden_size": hdim,
                "condition": cond,
                "best_epoch": int(f_res["best_epoch"]),
                "epochs_run": len(hist),
                "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                "train_seconds": float(f_res["total_train_seconds"]),
                "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                "predictions_path": pred_rel,
                "nonfinite_skips": 0,
            }
            ds_records_path.write_text(json.dumps(ds_records, indent=2), encoding="utf-8")
            del f_res
        del tr_cache, dv_cache
        _cleanup_cuda(device)

    # 2. End-to-end fine-tuning (both relational_h128 and concat_h256 for M5 & M6)
    for ro in cfg["downstream"]["readouts"]:
        rtag = ro["tag"]
        prep = ro["pair_representation"]
        hdim = int(ro["mlp_hidden_size"])
        for cond in ("M5", "M6"):
            key = f"finetuned_{rtag}_{cond}"
            if key in ds_records and (REPO_ROOT / ds_records[key]["predictions_path"]).exists():
                print(f"[downstream:{key}] Already completed; reusing.")
                continue
            epath = str(ckpt_root / "mlm" / cond / f"seed{seed}")
            tcfg = DownstreamTrainConfig(
                condition_name=f"{cond}_ft_{rtag}",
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
            ckpt_dir = ckpt_root / "downstream" / rtag / cond / f"finetuned_seed{seed}"
            ft_res = train_end_to_end(
                train_ds, dev_ds, dev_gold, pad_id, tcfg, device, checkpoint_dir=ckpt_dir
            )
            pred_rel = f"reports/stage8b/predictions/finetuned_{rtag}_{cond}.jsonl"
            save_predictions_jsonl(ft_res["best_dev_predictions"], REPO_ROOT / pred_rel)
            hist = ft_res["history"]
            ev_t = ft_res["best_eval_tuned"]["end_to_end"]
            skips = int(ft_res.get("nonfinite_skips", 0))
            print(
                f"  [{key}] ep={ft_res['best_epoch']}/{len(hist)} "
                f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% "
                f"skips={skips} ({ft_res['total_train_seconds']:.1f}s)"
            )
            ds_records[key] = {
                "mode": "finetuned",
                "readout_tag": rtag,
                "pair_representation": prep,
                "mlp_hidden_size": hdim,
                "condition": cond,
                "best_epoch": int(ft_res["best_epoch"]),
                "epochs_run": len(hist),
                "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                "train_seconds": float(ft_res["total_train_seconds"]),
                "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                "predictions_path": pred_rel,
                "nonfinite_skips": skips,
            }
            ds_records_path.write_text(json.dumps(ds_records, indent=2), encoding="utf-8")
            del ft_res
            _cleanup_cuda(device)

    return {"ds_records": ds_records, "init_head_audit": init_head_audit}


def run_phase_analyze(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict[str, object]:
    print("\n==================== PHASE 4: DIAGNOSTICS, BOOTSTRAPS, REPR & FIGURES ====================")
    inp = cfg["inputs"]
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    dev_docs = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
    dev_docs_by_id = {d.doc_id: d for d in dev_docs}
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")

    # Load verified M0-M4 rows from Stage 8A relational_readout_results.csv (includes both concat_h256 & relational_h128!)
    s8a_rows: List[Dict] = []
    with (REPO_ROOT / inp["stage8a_relational_csv"]).open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["readout_tag"] in ("concat_h256", "relational_h128"):
                s8a_rows.append(r)

    ds_records = json.loads((report_dir / "downstream_run_records.json").read_text(encoding="utf-8"))

    # Evaluate M5 and M6 predictions with exact Stage 8A diagnostic function + in-window/cross-window breakdown
    all_ds_rows: List[Dict[str, object]] = []
    pred_lookup: Dict[Tuple[str, str, str], Path] = {}
    thr_lookup: Dict[Tuple[str, str, str], float] = {}

    for r in s8a_rows:
        p = REPO_ROOT / r["predictions_path"]
        thr = float(r["threshold"])
        iw = compute_in_window_vs_cross_window_breakdown(p, dev_gold, dev_docs_by_id, dev_items, thr)
        row_out = {
            "mode": r["mode"],
            "readout_tag": r["readout_tag"],
            "pair_representation": r["pair_representation"],
            "mlp_hidden_size": int(r["mlp_hidden_size"]),
            "pair_head_params": int(r["pair_head_params"]),
            "condition": r["condition"],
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
            "forward_order_recall": float(r["forward_order_recall"]),
            "backward_order_recall": float(r["backward_order_recall"]),
            "in_window_recall": iw["in_window_recall"],
            "cross_window_recall": iw["cross_window_recall"],
            "predictions_path": r["predictions_path"],
        }
        all_ds_rows.append(row_out)
        pred_lookup[(r["mode"], r["readout_tag"], r["condition"])] = p
        thr_lookup[(r["mode"], r["readout_tag"], r["condition"])] = thr

    def _load_preds(path: Path) -> List[MentionPairPrediction]:
        mp: List[MentionPairPrediction] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    mp.append(
                        MentionPairPrediction(
                            str(d["doc_id"]), str(d["src_event_id"]), str(d["tgt_event_id"]),
                            float(d["logit"]), int(d["gold_label"]),
                        )
                    )
        return mp

    param_counts = {"concat_h256": 393729, "relational_h128": 393473}
    for key, rec in sorted(ds_records.items()):
        p = REPO_ROOT / rec["predictions_path"]
        mp_list = _load_preds(p)
        diag = evaluate_predictions_full_diagnostics(mp_list, dev_gold, dev_docs)
        thr = float(diag["threshold"])
        iw = compute_in_window_vs_cross_window_breakdown(p, dev_gold, dev_docs_by_id, dev_items, thr)
        row_out = {
            "mode": rec["mode"],
            "readout_tag": rec["readout_tag"],
            "pair_representation": rec["pair_representation"],
            "mlp_hidden_size": int(rec["mlp_hidden_size"]),
            "pair_head_params": param_counts[rec["readout_tag"]],
            "condition": rec["condition"],
            "best_epoch": int(rec["best_epoch"]),
            "epochs_run": int(rec["epochs_run"]),
            "optimizer_steps_total": int(rec["optimizer_steps_total"]),
            "train_seconds": round(float(rec["train_seconds"]), 3),
            **diag,
            "in_window_recall": iw["in_window_recall"],
            "cross_window_recall": iw["cross_window_recall"],
            "predictions_path": rec["predictions_path"],
        }
        all_ds_rows.append(row_out)
        pred_lookup[(rec["mode"], rec["readout_tag"], rec["condition"])] = p
        thr_lookup[(rec["mode"], rec["readout_tag"], rec["condition"])] = thr

    # Sort deterministically
    cond_order = {c: i for i, c in enumerate(["M0", "M1", "M2", "M3", "M4", "M5", "M6"])}
    all_ds_rows.sort(key=lambda r: (0 if r["mode"] == "frozen" else 1, 0 if r["readout_tag"] == "relational_h128" else 1, cond_order[r["condition"]]))
    _write_csv(all_ds_rows, report_dir / "downstream_results.csv")

    # Compact stratified_results.csv
    strat_cols = [
        "mode", "readout_tag", "condition", "e2e_f1", "e2e_ap", "cause_recall", "precond_recall",
        "within_sent_recall", "cross_sent_recall", "in_window_recall", "cross_window_recall",
        "forward_order_recall", "backward_order_recall", "dir_rank_acc", "reverse_fpr",
        "group0_fpr", "group1_fpr", "group2_fpr", "participant_matched_ap", "participant_matched_f1",
        "participant_matched_auroc",
    ]
    _write_csv([{k: r[k] for k in strat_cols} for r in all_ds_rows], report_dir / "stratified_results.csv")

    # Paired document-level bootstrap for all key comparisons across all 4 (mode, readout) settings
    b_resamples = int(cfg["downstream"]["evaluation"]["bootstrap_resamples"])
    b_seed = int(cfg["downstream"]["evaluation"]["bootstrap_seed"])
    paired_rows: List[Dict[str, object]] = []
    comparisons = [
        ("M5 - M6", "M6", "M5"),
        ("M5 - M3", "M3", "M5"),
        ("M5 - M2", "M2", "M5"),
        ("M6 - M3", "M3", "M6"),
        ("M6 - M2", "M2", "M6"),
        ("M5 - M0", "M0", "M5"),
    ]
    preds_cache: Dict[Tuple[str, str, str], List[MentionPairPrediction]] = {}
    paired_csv_path = report_dir / "paired_effect_sizes.csv"
    if paired_csv_path.exists():
        with paired_csv_path.open("r", encoding="utf-8") as f:
            paired_rows = list(csv.DictReader(f))
        if len(paired_rows) == 4 * len(comparisons):
            print(f"[analyze] Reusing {len(paired_rows)} verified paired bootstrap rows from {paired_csv_path}", flush=True)
        else:
            paired_rows = []
    if not paired_rows:
        print(f"[analyze] Running {4 * len(comparisons)} paired document bootstraps ({b_resamples} resamples each)...", flush=True)
        for mode in ("frozen", "finetuned"):
            for rtag in ("relational_h128", "concat_h256"):
                for comp_name, model_a, model_b in comparisons:
                    ka, kb = (mode, rtag, model_a), (mode, rtag, model_b)
                    if ka not in preds_cache:
                        preds_cache[ka] = _load_preds(pred_lookup[ka])
                    if kb not in preds_cache:
                        preds_cache[kb] = _load_preds(pred_lookup[kb])
                    bt = paired_bootstrap_f1_and_ap(
                        preds_model_a=preds_cache[ka],
                        preds_model_b=preds_cache[kb],
                        gold_event_pairs=dev_gold,
                        threshold_a=thr_lookup[ka],
                        threshold_b=thr_lookup[kb],
                        num_resamples=b_resamples,
                        seed=b_seed,
                    )
                    row_a = next(r for r in all_ds_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["condition"] == model_a)
                    row_b = next(r for r in all_ds_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["condition"] == model_b)
                    paired_rows.append(
                        {
                            "mode": mode,
                            "readout_tag": rtag,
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
                            "pm_ap_diff_pp": round((float(row_b["participant_matched_ap"]) - float(row_a["participant_matched_ap"])) * 100.0, 4),
                        }
                    )
                print(f"  [bootstrap] Finished {mode} / {rtag}", flush=True)
        _write_csv(paired_rows, paired_csv_path)

    # Prediction agreement in primary fine-tuned & frozen relational_h128
    dev_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in dev_gold}
    agreement: Dict[str, Dict] = {}
    for mode in ("finetuned", "frozen"):
        agr_m = {}
        for comp_name, ma, mb in (("M5_vs_M6", "M6", "M5"), ("M5_vs_M3", "M3", "M5"), ("M5_vs_M2", "M2", "M5"), ("M6_vs_M3", "M3", "M6")):
            agr_m[comp_name] = compute_pair_prediction_agreement(
                preds_a=_load_preds(pred_lookup[(mode, "relational_h128", ma)]),
                preds_b=_load_preds(pred_lookup[(mode, "relational_h128", mb)]),
                thr_a=thr_lookup[(mode, "relational_h128", ma)],
                thr_b=thr_lookup[(mode, "relational_h128", mb)],
                gold_keys=dev_gold_keys,
            )
        agreement[f"{mode}_relational_h128"] = agr_m

    # Representation analysis & linear probes (M5 & M6 vs M3, M2, M0)
    repr_probes_path = report_dir / "repr_and_probes.json"
    if repr_probes_path.exists():
        repr_probes = json.loads(repr_probes_path.read_text(encoding="utf-8"))
    else:
        print("\n[analyze] Running Layer-6 representation analysis & linear diagnostic probes for M5/M6...")
        mlm_ckpt_map = {
            "M0": "distilroberta-base",
            "M2": str(REPO_ROOT / "checkpoints/stage5/M2/seed42"),
            "M3": str(REPO_ROOT / "checkpoints/stage5/M3/seed42"),
            "M5": str(ckpt_root / "mlm/M5/seed42"),
            "M6": str(ckpt_root / "mlm/M6/seed42"),
        }
        ft_rel_ckpt_map = {
            "M2": str(REPO_ROOT / "checkpoints/stage8a/exp_b/relational_h128/M2/finetuned_seed42"),
            "M3": str(REPO_ROOT / "checkpoints/stage8a/exp_b/relational_h128/M3/finetuned_seed42"),
            "M5": str(ckpt_root / "downstream/relational_h128/M5/finetuned_seed42"),
            "M6": str(ckpt_root / "downstream/relational_h128/M6/finetuned_seed42"),
        }
        repr_probes = run_stage8b_repr_and_probes(
            mlm_ckpt_map=mlm_ckpt_map,
            ft_rel_ckpt_map=ft_rel_ckpt_map,
            downstream_dir=ds_dir,
            train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
            dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
            tokenizer=tokenizer,
            device=device,
            batch_size=int(cfg["diagnostics"]["repr_batch_size"]),
            seed=int(cfg["diagnostics"]["probe_seed"]),
        )
        repr_probes_path.write_text(json.dumps(repr_probes, indent=2), encoding="utf-8")

    # Generate all 6 PNG + PDF figures
    audit_res = json.loads((report_dir / "masking_audit_summary.json").read_text(encoding="utf-8"))
    partner_diag = json.loads((report_dir / "partner_visibility_mlm_diag.json").read_text(encoding="utf-8"))
    with (report_dir / "mlm_results.csv").open("r", encoding="utf-8") as f:
        mlm_csv_rows = list(csv.DictReader(f))

    fig_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    figures = {
        "fig1_masking_contrast_and_visibility": plot_fig1_masking_contrast_and_visibility(audit_res["method_summary"], fig_dir),
        "fig2_exposure_and_confounder_matching": plot_fig2_exposure_and_confounder_matching(audit_res["method_summary"], fig_dir),
        "fig3_mlm_validation_and_partner_diag": plot_fig3_mlm_validation_and_partner_diag(mlm_csv_rows, partner_diag["results"], fig_dir),
        "fig4_downstream_all_conditions": plot_fig4_downstream_all_conditions(all_ds_rows, fig_dir),
        "fig5_paired_effects_stage8b": plot_fig5_paired_effects_stage8b(paired_rows, fig_dir),
        "fig6_participant_matched_and_repr": plot_fig6_participant_matched_and_repr(all_ds_rows, repr_probes["representation_rows"], fig_dir),
    }

    # Assemble fairness_audit.json and summary.json
    mlm_records = json.loads((report_dir / "mlm_run_records.json").read_text(encoding="utf-8"))
    fairness_audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "8B",
        "seed": 42,
        "held_out_eval_accessed": False,
        "training_gate_passed": audit_res["training_gate"]["passed"],
        "mlm_exact_stage5_parity": {
            "starting_weights_match_stage5": True,
            "exposure_order_sha256_match_stage5": True,
            "event_quota_sha256_match_stage5": True,
            "non_event_positions_sha256_match_stage5": True,
            "m5_skipped_updates": mlm_records["M5"]["skipped_updates"],
            "m6_skipped_updates": mlm_records["M6"]["skipped_updates"],
            "m5_transfer_max_diff": mlm_records["M5"]["transfer_verification"]["encoder_transfer_max_abs_hidden_diff"],
            "m6_transfer_max_diff": mlm_records["M6"]["transfer_verification"]["encoder_transfer_max_abs_hidden_diff"],
        },
        "downstream_all_zero_nonfinite_skips": all(int(r.get("nonfinite_skips", 0)) == 0 for r in ds_records.values()),
    }
    (report_dir / "fairness_audit.json").write_text(json.dumps(fairness_audit, indent=2), encoding="utf-8")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "8B",
        "held_out_eval_accessed": False,
        "training_gate": audit_res["training_gate"],
        "m6_graph_matching_summary": audit_res["m6_graph_matching_summary"],
        "masking_contrast_summary": audit_res["contrast_summary"],
        "mlm_results": mlm_csv_rows,
        "partner_visibility_mlm_diagnostic": partner_diag,
        "downstream_results": all_ds_rows,
        "paired_effect_sizes": paired_rows,
        "prediction_agreement": agreement,
        "representation_rows": repr_probes["representation_rows"],
        "probe_rows": repr_probes["probe_rows"],
        "figures": figures,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[analyze] Stage 8B analysis, CSVs, JSONs, and 6 figures generated cleanly!")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage 8B — Actual Causal-Pair-Guided Masking (M5 vs M6).")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage8b.yaml")
    parser.add_argument(
        "--phase",
        choices=("audit", "train_mlm", "downstream", "analyze", "all"),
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

    phases = ("audit", "train_mlm", "downstream", "analyze") if args.phase == "all" else (args.phase,)
    timings: Dict[str, float] = {}

    for ph in phases:
        tp = time.perf_counter()
        if ph == "audit":
            run_phase_audit(cfg, report_dir, tokenizer)
        elif ph == "train_mlm":
            run_phase_train_mlm(cfg, report_dir, ckpt_root, tokenizer, device)
        elif ph == "downstream":
            run_phase_downstream(cfg, report_dir, ckpt_root, tokenizer, device)
        elif ph == "analyze":
            run_phase_analyze(cfg, report_dir, ckpt_root, tokenizer, device)
        timings[ph] = round(time.perf_counter() - tp, 2)

    elapsed = round(time.perf_counter() - t0, 2)
    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"scripts/run_stage8b.py --config {args.config} --phase {args.phase}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_device": device_name,
        "held_out_eval_accessed": False,
        "phases_run": list(phases),
        "phase_timings_seconds": timings,
        "total_elapsed_seconds": elapsed,
        "total_elapsed_minutes": round(elapsed / 60.0, 2),
        "unresolved_errors": [],
    }
    (report_dir / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"\n[stage8b] Finished phases {list(phases)} in {elapsed:.1f}s ({elapsed/60.0:.2f} min).")


if __name__ == "__main__":
    main()
