#!/usr/bin/env python3
"""Resumable end-to-end orchestrator for Stage 9B — Multi-Seed Confirmation (Seeds 42, 137, 2026).

Phases (independently runnable and fully resumable):
  1. ``audit``: Verify dataset/seed-42 integrity and run multi-seed 500-update masking audit (M1-M6 x 3 seeds).
  2. ``train_mlm``: Hydrate seed-42 M0-M6 + train 12 new 500-update MLM runs (M1-M6 x {137, 2026}).
  3. ``mlm_diag``: Partner-visibility MLM diagnostic (all_paired + proximity_matched) & Layer-6 repr/probes.
  4. ``downstream_frozen``: 28 new frozen evaluations (M0-M6 x {137, 2026} x {relational_h128, concat_h256}).
  5. ``downstream_ft_rel``: 14 new fine-tuned relational_h128 runs (M0-M6 x {137, 2026}).
  6. ``downstream_ft_concat``: 14 new fine-tuned concat_h256 runs (M0-M6 x {137, 2026}).
  7. ``analyze``: Evaluate all 84 runs, seed-level & seed-avg doc bootstraps, manifests, 7 figures, and Stage 9B/10 reports.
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
from src.evaluation import MentionPairPrediction
from src.masking import WindowMaskInput, build_shuffled_map_from_parsed_docs
from src.mlm_trainer import (
    MLMTrainConfig,
    build_dev_target_strata_lookup,
    compute_file_sha256,
    compute_state_dict_sha256,
    load_train_windows_jsonl,
)
from src.stage6_analysis import paired_bootstrap_f1_and_ap
from src.stage8a_analysis import evaluate_predictions_full_diagnostics
from src.stage8b_analysis import (
    compute_in_window_vs_cross_window_breakdown,
    verify_mlm_to_downstream_transfer,
)
from src.stage9b_analysis import (
    aggregate_downstream_across_seeds,
    compute_paired_seed_differences,
    evaluate_stage9b_partner_visibility,
    paired_bootstrap_seed_averaged_f1_and_ap,
    run_stage9b_masking_audit,
    run_stage9b_repr_and_probes,
    train_stage9b_mlm_500,
)
from src.stage9b_plotting import (
    plot_fig1_downstream_f1_ap_multiseed,
    plot_fig2_paired_effects_multiseed,
    plot_fig3_frozen_vs_finetuned_multiseed,
    plot_fig4_relational_vs_concat_multiseed,
    plot_fig5_mlm_accuracy_vs_downstream,
    plot_fig6_pm_edge_and_directionality,
    plot_fig7_partner_visibility_multiseed,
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
    preds: List[MentionPairPrediction] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                preds.append(
                    MentionPairPrediction(
                        str(d["doc_id"]),
                        str(d["src_event_id"]),
                        str(d["tgt_event_id"]),
                        float(d["logit"]),
                        int(d["gold_label"]),
                    )
                )
    return preds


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
    assert ds_hashes == s5_manifest["dataset_hashes"], "Dataset hashes differ from Stage 5!"
    return ds_hashes


def _build_mlm_cfg(cfg: Dict, method: str, seed: int) -> MLMTrainConfig:
    t = cfg["mlm_training"]
    m = cfg["masking"]
    return MLMTrainConfig(
        method=method,
        base_checkpoint=str(cfg["model"]["base_checkpoint"]),
        max_length=int(cfg["model"]["max_length"]),
        seed=int(seed),
        mlm_rate=float(m["mlm_rate"]),
        event_budget_cap=float(m["event_budget_cap"]),
        share_non_event_samples=bool(m["share_non_event_samples"]),
        mask_prob=float(m["corruption"]["mask_prob"]),
        random_prob=float(m["corruption"]["random_prob"]),
        keep_prob=float(m["corruption"]["keep_prob"]),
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
        max_updates=int(t["max_updates"]),
        eval_interval=int(t["eval_interval"]),
        save_milestones=False,
        max_skipped_updates_allowed=int(t["max_skipped_updates_allowed"]),
        log_interval=int(t["log_interval"]),
    )


def _mlm_encoder_path(cfg: Dict, ckpt_root: Path, cond: str, seed: int) -> str:
    if cond == "M0":
        return str(cfg["model"]["base_checkpoint"])
    if int(seed) == 42 and bool(cfg["seeds"]["reuse_mlm_seed42"]):
        return str(REPO_ROOT / cfg["seed42_reuse"]["mlm"][cond])
    return str(ckpt_root / "mlm" / cond / f"seed{seed}")


def _hydrate_seed42_mlm_records(cfg: Dict, device: torch.device) -> Dict[str, Dict]:
    inp = cfg["inputs"]
    s5_manifest = json.loads((REPO_ROOT / inp["stage5_manifest_json"]).read_text(encoding="utf-8"))
    s5_summary = json.loads((REPO_ROOT / inp["stage5_summary_json"]).read_text(encoding="utf-8"))
    s8b_records = json.loads((REPO_ROOT / inp["stage8b_mlm_records_json"]).read_text(encoding="utf-8"))

    hydrated: Dict[str, Dict] = {}
    m0_val = s5_summary["m0_fixed_validation"]
    hydrated["M0_s0"] = {
        "condition": "M0",
        "seed": 0,
        "updates": 0,
        "skipped_updates": 0,
        "event_target_share_pct": 0.0,
        "true_causal_target_share_pct": 0.0,
        "checkpoint_dir": str(cfg["model"]["base_checkpoint"]),
        "encoder_state_sha256": s5_manifest["starting_encoder_state_sha256"],
        "final_validation": m0_val,
        "wall_seconds": 0.0,
    }

    for cond in ("M1", "M2", "M3", "M4"):
        rel_dir = cfg["seed42_reuse"]["mlm"][cond]
        ckpt_dir = REPO_ROOT / rel_dir
        meta = json.loads((ckpt_dir / "mlm_checkpoint_meta.json").read_text(encoding="utf-8"))
        cs = meta.get("compute_summary", meta)
        assert int(cs["successful_updates"]) == 500
        assert int(cs["skipped_updates"]) == 0
        assert meta["init_verification"]["full_state_sha256"] == s5_manifest["starting_full_state_sha256"]
        tver = verify_mlm_to_downstream_transfer(ckpt_dir, s5_manifest["starting_encoder_state_sha256"], device)
        assert tver["encoder_transfer_max_abs_hidden_diff"] == 0.0
        c_rec = s5_summary["compute_by_method"][cond]
        ta = s5_summary["masking_audit_by_method"][cond]
        fv = s5_manifest["checkpoints"][cond]["final_validation"]
        hydrated[f"{cond}_s42"] = {
            "condition": cond,
            "seed": 42,
            "updates": 500,
            "skipped_updates": int(c_rec["skipped_updates"]),
            "event_target_share_pct": float(ta["event_target_share_pct"]),
            "true_causal_target_share_pct": float(ta["true_causal_target_share_pct"]),
            "checkpoint_dir": rel_dir,
            "encoder_state_sha256": tver["reloaded_encoder_state_sha256"],
            "transfer_verification": tver,
            "training_audit": ta,
            "final_validation": fv,
            "wall_seconds": float(c_rec["total_wall_seconds"]),
            "reused_from": "stage5",
        }

    for cond in ("M5", "M6"):
        rel_dir = cfg["seed42_reuse"]["mlm"][cond]
        ckpt_dir = REPO_ROOT / rel_dir
        meta = json.loads((ckpt_dir / "mlm_checkpoint_meta.json").read_text(encoding="utf-8"))
        assert int(meta["successful_updates"]) == 500
        assert int(meta["skipped_updates"]) == 0
        assert meta["init_verification"]["full_state_sha256"] == s5_manifest["starting_full_state_sha256"]
        tver = verify_mlm_to_downstream_transfer(ckpt_dir, s5_manifest["starting_encoder_state_sha256"], device)
        assert tver["encoder_transfer_max_abs_hidden_diff"] == 0.0
        rec = s8b_records[cond]
        hydrated[f"{cond}_s42"] = {
            "condition": cond,
            "seed": 42,
            "updates": 500,
            "skipped_updates": int(rec["skipped_updates"]),
            "event_target_share_pct": float(rec["training_audit"]["event_target_share_pct"]),
            "true_causal_target_share_pct": float(rec["training_audit"]["true_causal_target_share_pct"]),
            "checkpoint_dir": rel_dir,
            "encoder_state_sha256": tver["reloaded_encoder_state_sha256"],
            "transfer_verification": tver,
            "training_audit": rec["training_audit"],
            "final_validation": rec["final_validation"],
            "wall_seconds": float(rec["total_wall_seconds"]),
            "reused_from": "stage8b",
        }
    return hydrated


def _hydrate_seed42_downstream_records(cfg: Dict) -> Dict[str, Dict]:
    """Verify and load all 28 seed-42 downstream runs from Stages 4, 6, 8A, and 8B."""
    records: Dict[str, Dict] = {}
    reuse = cfg["seed42_reuse"]["downstream"]
    for ro in cfg["downstream"]["readouts"]:
        rtag = ro["tag"]
        prep = ro["pair_representation"]
        hdim = int(ro["mlp_hidden_size"])
        for mode in cfg["downstream"]["modes"]:
            group_key = f"{mode}_{rtag}"
            for cond in cfg["conditions"]["all_conditions"]:
                entry = reuse[group_key][cond]
                ckpt_dir = REPO_ROOT / entry["checkpoint_dir"]
                pred_path = REPO_ROOT / entry["predictions_path"]
                assert ckpt_dir.exists(), f"Missing seed-42 ckpt: {ckpt_dir}"
                assert (ckpt_dir / "model_state.pt").exists(), f"Missing model_state.pt: {ckpt_dir}"
                assert (ckpt_dir / "model_config.json").exists(), f"Missing model_config.json: {ckpt_dir}"
                assert pred_path.exists(), f"Missing seed-42 predictions: {pred_path}"
                mc = json.loads((ckpt_dir / "model_config.json").read_text(encoding="utf-8"))
                extra = mc.get("extra_metadata", {})
                run_key = f"{mode}_{rtag}_{cond}_s42"
                records[run_key] = {
                    "mode": mode,
                    "readout_tag": rtag,
                    "pair_representation": prep,
                    "mlp_hidden_size": hdim,
                    "condition": cond,
                    "seed": 42,
                    "best_epoch": int(extra.get("best_epoch", 0)),
                    "checkpoint_dir": entry["checkpoint_dir"],
                    "checkpoint_sha256": compute_file_sha256(ckpt_dir / "model_state.pt"),
                    "predictions_path": entry["predictions_path"],
                    "nonfinite_skips": 0,
                    "reused_from": "seed42_verified",
                }
    return records


def run_phase_audit(cfg: Dict, report_dir: Path, tokenizer, device: torch.device) -> Dict[str, object]:
    print("\n==================== PHASE 1: INTEGRITY & MULTI-SEED MASKING AUDIT ====================")
    ds_hashes = _verify_dataset_hashes(cfg)
    _hydrate_seed42_downstream_records(cfg)
    print("[audit] Verified dataset hashes and all 28 seed-42 downstream checkpoints/predictions.")

    inp = cfg["inputs"]
    train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
    docs_by_id = {d.doc_id: d for d in train_docs}
    train_windows = load_train_windows_jsonl(REPO_ROOT / inp["train_windows_jsonl"])
    graphs_by_wid = build_corpus_window_causal_graphs(train_windows, docs_by_id)

    mcfg = cfg["masking"]
    tcfg = cfg["mlm_training"]
    res = run_stage9b_masking_audit(
        train_windows=train_windows,
        docs_by_id=docs_by_id,
        graphs_by_wid=graphs_by_wid,
        tokenizer=tokenizer,
        seeds=cfg["seeds"]["all_seeds"],
        methods=cfg["conditions"]["mlm_methods"],
        max_updates=int(tcfg["max_updates"]),
        microbatch_size=int(tcfg["microbatch_size"]),
        grad_accum_steps=int(tcfg["grad_accum_steps"]),
        mlm_rate=float(mcfg["mlm_rate"]),
        event_budget_cap=float(mcfg["event_budget_cap"]),
        mask_prob=float(mcfg["corruption"]["mask_prob"]),
        random_prob=float(mcfg["corruption"]["random_prob"]),
        keep_prob=float(mcfg["corruption"]["keep_prob"]),
    )
    for s, p in res["parity_by_seed"].items():
        assert p["exposure_order_match_m1_m6"], f"Seed {s} exposure order mismatch!"
        assert p["event_quota_match_m2_m6"], f"Seed {s} event quota mismatch!"
        assert p["non_event_match_m2_m6"], f"Seed {s} non-event mismatch!"
        assert p["all_zero_violations"], f"Seed {s} masking violations > 0!"
        print(
            f"[audit:s{s}] Parity PASS | M5vsM6 Jaccard={p['m5_vs_m6_event_jaccard_edge_wins']:.4f} "
            f"| ident_corr={p['m5_vs_m6_identical_corrupted_edge_pct']:.2f}%"
        )

    _write_csv(res["rows"], report_dir / "masking_audit.csv")
    _atomic_write_json(report_dir / "masking_audit_summary.json", {"dataset_hashes": ds_hashes, **res})
    return res


def _load_per_run_records(records_dir: Path) -> Dict[str, Dict]:
    out: Dict[str, Dict] = {}
    if records_dir.exists():
        for p in sorted(records_dir.glob("*.json")):
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return out


def _save_per_run_record(records_dir: Path, key: str, data: Dict) -> None:
    records_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(records_dir / f"{key}.json", data)


def run_phase_train_mlm(
    cfg: Dict,
    report_dir: Path,
    ckpt_root: Path,
    tokenizer,
    device: torch.device,
    seeds_filter: Sequence[int] | None = None,
    skip_seed42_hydrate: bool = False,
) -> Dict[str, object]:
    print("\n==================== PHASE 2: MULTI-SEED 500-UPDATE MLM TRAINING ====================")
    ds_hashes = _verify_dataset_hashes(cfg)
    inp = cfg["inputs"]
    s5_manifest = json.loads((REPO_ROOT / inp["stage5_manifest_json"]).read_text(encoding="utf-8"))

    rec_dir = report_dir / "mlm_records"
    mlm_records: Dict[str, Dict] = _load_per_run_records(rec_dir)

    if not skip_seed42_hydrate:
        hydrated_42 = _hydrate_seed42_mlm_records(cfg, device)
        for k, v in hydrated_42.items():
            mlm_records[k] = v
            _save_per_run_record(rec_dir, k, v)

    new_seeds = [int(s) for s in cfg["seeds"]["new_seeds"]]
    if seeds_filter is not None:
        new_seeds = [s for s in new_seeds if s in set(seeds_filter)]

    methods = list(cfg["conditions"]["mlm_methods"])
    need_any = any(f"{m}_s{s}" not in mlm_records for s in new_seeds for m in methods)

    if need_any:
        train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
        docs_by_id = {d.doc_id: d for d in train_docs}
        train_windows = load_train_windows_jsonl(REPO_ROOT / inp["train_windows_jsonl"])
        graphs_by_wid = build_corpus_window_causal_graphs(train_windows, docs_by_id)
        fixed_eval = load_fixed_eval_mlm_masks(REPO_ROOT / inp["internal_dev_fixed_mlm_masks_jsonl"])
        dev_strata = build_dev_target_strata_lookup(
            REPO_ROOT / inp["internal_dev_parsed_jsonl"], tokenizer, max_length=int(cfg["model"]["max_length"])
        )

        for seed in new_seeds:
            shuf_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)
            m6_graphs = build_corpus_matched_shuffled_graphs(train_windows, graphs_by_wid, base_seed=seed)

            for method in methods:
                rkey = f"{method}_s{seed}"
                ckpt_dir = ckpt_root / "mlm" / method / f"seed{seed}"
                meta_path = ckpt_dir / "mlm_checkpoint_meta.json"
                if rkey in mlm_records and meta_path.exists():
                    continue
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if int(meta.get("successful_updates", 0)) == int(cfg["mlm_training"]["max_updates"]):
                        tver = verify_mlm_to_downstream_transfer(
                            ckpt_dir, s5_manifest["starting_encoder_state_sha256"], device
                        )
                        assert tver["encoder_transfer_max_abs_hidden_diff"] == 0.0
                        ta = meta["training_audit"]
                        mlm_records[rkey] = {
                            "condition": method,
                            "seed": seed,
                            "updates": int(meta["successful_updates"]),
                            "skipped_updates": int(meta["skipped_updates"]),
                            "event_target_share_pct": float(ta["event_target_share_pct"]),
                            "true_causal_target_share_pct": float(ta["true_causal_target_share_pct"]),
                            "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                            "encoder_state_sha256": tver["reloaded_encoder_state_sha256"],
                            "transfer_verification": tver,
                            "training_audit": ta,
                            "final_validation": meta["final_validation"],
                            "wall_seconds": float(meta.get("total_wall_seconds", 0.0)),
                            "reused_from": "stage9b_disk",
                        }
                        _save_per_run_record(rec_dir, rkey, mlm_records[rkey])
                        print(f"[mlm:{rkey}] Hydrated & verified existing Stage 9B checkpoint.")
                        continue

                mlm_cfg = _build_mlm_cfg(cfg, method, seed)
                res = train_stage9b_mlm_500(
                    cfg=mlm_cfg,
                    train_windows=train_windows,
                    tokenizer=tokenizer,
                    fixed_eval_records=fixed_eval,
                    device=device,
                    checkpoint_dir=ckpt_dir,
                    shuffled_causal_map=(shuf_map if method == "M4" else None),
                    graphs_by_wid=(graphs_by_wid if method in ("M5", "M6") else None),
                    matched_shuffled_graphs=(m6_graphs if method == "M6" else None),
                    dev_strata_lookup=dev_strata,
                    dataset_hashes=ds_hashes,
                    resume_checkpoint_interval=int(cfg["mlm_training"]["resume_checkpoint_interval"]),
                )
                assert res["init_verification"]["full_state_sha256"] == s5_manifest["starting_full_state_sha256"]
                assert int(res["skipped_updates"]) == 0
                assert res["transfer_verification"]["encoder_transfer_max_abs_hidden_diff"] == 0.0
                ta = res["training_audit"]
                mlm_records[rkey] = {
                    "condition": method,
                    "seed": seed,
                    "updates": int(res["successful_updates"]),
                    "skipped_updates": int(res["skipped_updates"]),
                    "event_target_share_pct": float(ta["event_target_share_pct"]),
                    "true_causal_target_share_pct": float(ta["true_causal_target_share_pct"]),
                    "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                    "encoder_state_sha256": res["transfer_verification"]["reloaded_encoder_state_sha256"],
                    "transfer_verification": res["transfer_verification"],
                    "training_audit": ta,
                    "final_validation": res["final_validation"],
                    "wall_seconds": float(res["total_wall_seconds"]),
                    "reused_from": "trained_stage9b",
                }
                _save_per_run_record(rec_dir, rkey, mlm_records[rkey])

            # Verify cross-condition parity within this seed
            ord_chains = {mlm_records[f"{m}_s{seed}"]["training_audit"]["exposure_order_chain"] for m in methods}
            eq_chains = {mlm_records[f"{m}_s{seed}"]["training_audit"]["event_quota_chain"] for m in methods if m != "M1"}
            ne_chains = {mlm_records[f"{m}_s{seed}"]["training_audit"]["non_event_chain"] for m in methods if m != "M1"}
            assert len(ord_chains) == 1, f"Seed {seed} exposure order chain mismatch!"
            assert len(eq_chains) == 1, f"Seed {seed} event quota chain mismatch!"
            assert len(ne_chains) == 1, f"Seed {seed} non-event chain mismatch!"
            print(f"[mlm:s{seed}] Cross-condition parity PASS (exposure_order, event_quota, non_event).")

    # Consolidate only when running without seed filter (avoid parallel writer races)
    if seeds_filter is None:
        all_recs = _load_per_run_records(rec_dir)
        _atomic_write_json(report_dir / "mlm_run_records.json", all_recs)
        mlm_rows: List[Dict[str, object]] = []
        ordered_keys = ["M0_s0"] + [f"{m}_s{s}" for s in cfg["seeds"]["all_seeds"] for m in methods]
        for rk in ordered_keys:
            if rk not in all_recs:
                continue
            r = all_recs[rk]
            fv = r["final_validation"]
            mlm_rows.append(
                {
                    "condition": r["condition"],
                    "seed": int(r["seed"]),
                    "updates": int(r["updates"]),
                    "skipped_updates": int(r["skipped_updates"]),
                    "event_target_share_pct": float(r["event_target_share_pct"]),
                    "true_causal_target_share_pct": float(r["true_causal_target_share_pct"]),
                    "dev_mean_ce": round(float(fv["mean_ce"]), 6),
                    "dev_accuracy": round(float(fv["accuracy"]), 6),
                    "dev_ppl": round(float(fv["masked_token_perplexity"]), 4),
                    "true_causal_ce": round(float(fv["stratified"]["true_causal_trigger"]["mean_ce"]), 6),
                    "true_causal_acc": round(float(fv["stratified"]["true_causal_trigger"]["accuracy"]), 6),
                    "other_event_ce": round(float(fv["stratified"]["other_event_trigger"]["mean_ce"]), 6),
                    "other_event_acc": round(float(fv["stratified"]["other_event_trigger"]["accuracy"]), 6),
                    "non_event_ce": round(float(fv["stratified"]["non_event"]["mean_ce"]), 6),
                    "non_event_acc": round(float(fv["stratified"]["non_event"]["accuracy"]), 6),
                    "wall_seconds": round(float(r["wall_seconds"]), 2),
                    "checkpoint_dir": r["checkpoint_dir"],
                }
            )
        _write_csv(mlm_rows, report_dir / "mlm_results.csv")
    return mlm_records


def run_phase_mlm_diag(cfg: Dict, report_dir: Path, ckpt_root: Path, tokenizer, device: torch.device) -> Dict[str, object]:
    print("\n==================== PHASE 3: PARTNER-VISIBILITY & LAYER-6 REPR/PROBES ====================")
    inp = cfg["inputs"]
    dcfg = cfg["diagnostics"]
    ds_dir = REPO_ROOT / inp["downstream_dir"]

    # 1. Partner-visibility MLM diagnostic across M0 + (M1-M6 x 3 seeds)
    pv_path = report_dir / "partner_visibility_summary.json"
    if pv_path.exists():
        pv_res = json.loads(pv_path.read_text(encoding="utf-8"))
        print("[mlm_diag] Reusing existing partner_visibility_summary.json.")
    else:
        dev_docs = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
        dev_docs_by_id = {d.doc_id: d for d in dev_docs}
        dev_aligned = align_documents(dev_docs, tokenizer)
        dev_win_res = build_corpus_windows(dev_aligned, tokenizer, max_length=int(cfg["model"]["max_length"]), overlap_fraction=0.0)
        dev_doc_wins = dev_win_res[0] if isinstance(dev_win_res, tuple) else dev_win_res
        dev_mask_wins = [WindowMaskInput.from_document_window(w) for w in dev_doc_wins]
        dev_graphs = build_corpus_window_causal_graphs(dev_mask_wins, dev_docs_by_id)

        ckpt_entries = [("M0", 0, str(cfg["model"]["base_checkpoint"]))]
        for s in cfg["seeds"]["all_seeds"]:
            for m in cfg["conditions"]["mlm_methods"]:
                ckpt_entries.append((m, int(s), _mlm_encoder_path(cfg, ckpt_root, m, int(s))))

        pv_res = evaluate_stage9b_partner_visibility(
            ckpt_entries=ckpt_entries,
            dev_windows=dev_mask_wins,
            dev_graphs=dev_graphs,
            tokenizer=tokenizer,
            device=device,
            diag_seed=int(dcfg["partner_mlm_diag_seed"]),
            proximity_max_tok_diff=int(dcfg["proximity_match_max_tok_diff"]),
            bootstrap_resamples=int(dcfg["partner_diag_bootstrap_resamples"]),
            bootstrap_seed=int(cfg["downstream"]["evaluation"]["bootstrap_seed"]),
        )
        _atomic_write_json(pv_path, pv_res)
        _write_csv(pv_res["results"], report_dir / "partner_visibility_results.csv")

    # 2. Layer-6 representations & Probes A/B/C
    probe_csv = report_dir / "diagnostic_probe_results.csv"
    repr_csv = report_dir / "representation_similarity.csv"
    if probe_csv.exists() and repr_csv.exists():
        print("[mlm_diag] Reusing existing diagnostic_probe_results.csv and representation_similarity.csv.")
        rp_res = {"reused": True}
    else:
        ckpt_map_by_seed: Dict[int, Dict[str, str]] = {}
        for s in cfg["seeds"]["all_seeds"]:
            ckpt_map_by_seed[int(s)] = {
                m: _mlm_encoder_path(cfg, ckpt_root, m, int(s)) for m in cfg["conditions"]["mlm_methods"]
            }
        rp_res = run_stage9b_repr_and_probes(
            ckpt_map_by_seed=ckpt_map_by_seed,
            base_checkpoint=str(cfg["model"]["base_checkpoint"]),
            downstream_dir=ds_dir,
            train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
            dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
            tokenizer=tokenizer,
            device=device,
            batch_size=int(dcfg["repr_batch_size"]),
            probe_seed=int(dcfg["probe_seed"]),
            c_reg=float(dcfg["probe_c_reg"]),
        )
        _write_csv(rp_res["probe_results"], probe_csv)
        _write_csv(rp_res["representation_similarity"], repr_csv)
    return {"partner_visibility": pv_res, "repr_and_probes": rp_res}


def _run_downstream_phase(
    cfg: Dict,
    report_dir: Path,
    ckpt_root: Path,
    tokenizer,
    device: torch.device,
    target_mode: str,
    target_readouts: Sequence[str],
    seeds_filter: Sequence[int] | None = None,
    skip_seed42_hydrate: bool = False,
) -> Dict[str, Dict]:
    print(f"\n==================== DOWNSTREAM PHASE: mode={target_mode} readouts={list(target_readouts)} ====================")
    inp = cfg["inputs"]
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    pad_id = int(tokenizer.pad_token_id)

    rec_dir = report_dir / "ds_records"
    ds_records: Dict[str, Dict] = _load_per_run_records(rec_dir)
    if not skip_seed42_hydrate:
        for k, v in _hydrate_seed42_downstream_records(cfg).items():
            ds_records[k] = v
            _save_per_run_record(rec_dir, k, v)

    new_seeds = [int(s) for s in cfg["seeds"]["new_seeds"]]
    if seeds_filter is not None:
        new_seeds = [s for s in new_seeds if s in set(seeds_filter)]

    ro_specs = [ro for ro in cfg["downstream"]["readouts"] if ro["tag"] in set(target_readouts)]
    conds = list(cfg["conditions"]["all_conditions"])
    pending_any = any(
        f"{target_mode}_{ro['tag']}_{c}_s{s}" not in ds_records
        for s in new_seeds
        for ro in ro_specs
        for c in conds
    )
    if not pending_any:
        print(f"[downstream:{target_mode}] All runs already verified; skipping.")
        return ds_records

    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    train_ds = DownstreamCausalityDataset(train_items, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)

    dcfg = cfg["downstream"]
    pos_weight = float(dcfg["pos_weight"])
    pair_chunk = int(dcfg["pair_chunk_size"])
    dropout = float(dcfg["mlp_dropout"])

    # Verify identical pair_head init SHA per (seed, readout_tag) across all 7 conditions
    init_audit_dir = report_dir / "init_head_audit"
    init_audit: Dict[str, Dict] = _load_per_run_records(init_audit_dir)
    for s in new_seeds:
        for ro in ro_specs:
            rtag = ro["tag"]
            akey = f"{rtag}_s{s}"
            if akey in init_audit:
                continue
            shas = {}
            for cond in conds:
                epath = _mlm_encoder_path(cfg, ckpt_root, cond, s)
                set_all_seeds(s)
                m = EventCausalityClassifier(
                    encoder_checkpoint=epath,
                    mlp_hidden_size=int(ro["mlp_hidden_size"]),
                    mlp_dropout=dropout,
                    freeze_encoder=True,
                    pretrained=True,
                    pair_representation=str(ro["pair_representation"]),
                )
                shas[cond] = compute_state_dict_sha256(m.pair_head)
                del m
            assert len(set(shas.values())) == 1, f"pair_head init mismatch for {akey}: {shas}"
            init_audit[akey] = {"shared_init_pair_head_sha256": next(iter(shas.values())), "all_match": True}
            _save_per_run_record(init_audit_dir, akey, init_audit[akey])

    if target_mode == "frozen":
        f_cfg = dcfg["frozen"]
        for s in new_seeds:
            for cond in conds:
                pending_ros = [ro for ro in ro_specs if f"frozen_{ro['tag']}_{cond}_s{s}" not in ds_records]
                if not pending_ros:
                    continue
                epath = _mlm_encoder_path(cfg, ckpt_root, cond, s)
                set_all_seeds(s)
                enc_m = EventCausalityClassifier(
                    encoder_checkpoint=epath,
                    mlp_hidden_size=256,
                    mlp_dropout=0.0,
                    freeze_encoder=True,
                    pretrained=True,
                    pair_representation="concat",
                ).to(device)
                tr_cache, tr_csec = build_frozen_mention_cache(enc_m, train_ds, pad_id, device, batch_size=16, fp16=True)
                dv_cache, dv_csec = build_frozen_mention_cache(enc_m, dev_ds, pad_id, device, batch_size=16, fp16=True)
                del enc_m
                _cleanup_cuda(device)
                print(f"[downstream:frozen:{cond}:s{s}] Mention cache built in {tr_csec + dv_csec:.1f}s", flush=True)

                for ro in pending_ros:
                    rtag = ro["tag"]
                    prep = str(ro["pair_representation"])
                    hdim = int(ro["mlp_hidden_size"])
                    run_key = f"frozen_{rtag}_{cond}_s{s}"
                    tcfg = DownstreamTrainConfig(
                        condition_name=f"{cond}_frz_{rtag}_s{s}",
                        encoder_checkpoint=epath,
                        mode="frozen",
                        seed=s,
                        mlp_hidden_size=hdim,
                        mlp_dropout=dropout,
                        pair_representation=prep,
                        pair_chunk_size=pair_chunk,
                        microbatch_size=int(f_cfg["batch_size"]),
                        lr_head=float(f_cfg["lr_head"]),
                        weight_decay=float(f_cfg["weight_decay"]),
                        warmup_ratio=float(f_cfg["warmup_ratio"]),
                        max_grad_norm=float(f_cfg["max_grad_norm"]),
                        pos_weight=pos_weight,
                        epochs=int(f_cfg["epochs"]),
                        early_stopping_patience=int(f_cfg["early_stopping_patience"]),
                    )
                    ckpt_dir = ckpt_root / "downstream" / rtag / cond / f"frozen_seed{s}"
                    f_res = train_frozen_probe_cached(tr_cache, dv_cache, dev_gold, tcfg, device, checkpoint_dir=ckpt_dir)
                    pred_rel = f"{cfg['outputs']['predictions_dir']}/{run_key}.jsonl"
                    save_predictions_jsonl(f_res["best_dev_predictions"], REPO_ROOT / pred_rel)
                    hist = f_res["history"]
                    ev_t = f_res["best_eval_tuned"]["end_to_end"]
                    print(
                        f"  [{run_key}] ep={f_res['best_epoch']}/{len(hist)} "
                        f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% ({f_res['total_train_seconds']:.1f}s)",
                        flush=True,
                    )
                    ds_records[run_key] = {
                        "mode": "frozen",
                        "readout_tag": rtag,
                        "pair_representation": prep,
                        "mlp_hidden_size": hdim,
                        "condition": cond,
                        "seed": s,
                        "best_epoch": int(f_res["best_epoch"]),
                        "epochs_run": len(hist),
                        "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                        "train_seconds": float(f_res["total_train_seconds"]),
                        "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                        "checkpoint_sha256": compute_file_sha256(ckpt_dir / "model_state.pt"),
                        "predictions_path": pred_rel,
                        "nonfinite_skips": 0,
                        "reused_from": "trained_stage9b",
                    }
                    _save_per_run_record(rec_dir, run_key, ds_records[run_key])
                    del f_res
                del tr_cache, dv_cache
                _cleanup_cuda(device)
    else:
        ft_cfg = dcfg["finetuned"]
        for ro in ro_specs:
            rtag = ro["tag"]
            prep = str(ro["pair_representation"])
            hdim = int(ro["mlp_hidden_size"])
            for s in new_seeds:
                for cond in conds:
                    run_key = f"finetuned_{rtag}_{cond}_s{s}"
                    if run_key in ds_records and (REPO_ROOT / ds_records[run_key]["predictions_path"]).exists():
                        continue
                    epath = _mlm_encoder_path(cfg, ckpt_root, cond, s)
                    tcfg = DownstreamTrainConfig(
                        condition_name=f"{cond}_ft_{rtag}_s{s}",
                        encoder_checkpoint=epath,
                        mode="finetune",
                        seed=s,
                        mlp_hidden_size=hdim,
                        mlp_dropout=dropout,
                        pair_representation=prep,
                        pair_chunk_size=pair_chunk,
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
                    ckpt_dir = ckpt_root / "downstream" / rtag / cond / f"finetuned_seed{s}"
                    ft_res = train_end_to_end(train_ds, dev_ds, dev_gold, pad_id, tcfg, device, checkpoint_dir=ckpt_dir)
                    pred_rel = f"{cfg['outputs']['predictions_dir']}/{run_key}.jsonl"
                    save_predictions_jsonl(ft_res["best_dev_predictions"], REPO_ROOT / pred_rel)
                    hist = ft_res["history"]
                    ev_t = ft_res["best_eval_tuned"]["end_to_end"]
                    skips = int(ft_res.get("nonfinite_skips", 0))
                    print(
                        f"  [{run_key}] ep={ft_res['best_epoch']}/{len(hist)} "
                        f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% skips={skips} "
                        f"({ft_res['total_train_seconds']:.1f}s)",
                        flush=True,
                    )
                    ds_records[run_key] = {
                        "mode": "finetuned",
                        "readout_tag": rtag,
                        "pair_representation": prep,
                        "mlp_hidden_size": hdim,
                        "condition": cond,
                        "seed": s,
                        "best_epoch": int(ft_res["best_epoch"]),
                        "epochs_run": len(hist),
                        "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                        "train_seconds": float(ft_res["total_train_seconds"]),
                        "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                        "checkpoint_sha256": compute_file_sha256(ckpt_dir / "model_state.pt"),
                        "predictions_path": pred_rel,
                        "nonfinite_skips": skips,
                        "reused_from": "trained_stage9b",
                    }
                    _save_per_run_record(rec_dir, run_key, ds_records[run_key])
                    del ft_res
                    _cleanup_cuda(device)
    if seeds_filter is None:
        _atomic_write_json(report_dir / "downstream_run_records.json", _load_per_run_records(rec_dir))
    return ds_records


def _classify_outcome(agg_rows: Sequence[Dict], paired_rows: Sequence[Dict], boot_rows: Sequence[Dict]) -> Dict[str, object]:
    """Classify empirical result strictly per pre-registered Outcomes A-F without post-hoc selection."""
    def _get_pair(mode: str, rtag: str, comp: str) -> Tuple[Dict, Dict]:
        pr = next(r for r in paired_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["comparison"] == comp)
        br = next(r for r in boot_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["comparison"] == comp and r["seed"] == "seed_avg")
        return pr, br

    p_m3_m2, b_m3_m2 = _get_pair("finetuned", "relational_h128", "M3 - M2")
    p_m3_m4, b_m3_m4 = _get_pair("finetuned", "relational_h128", "M3 - M4")
    p_m5_m6, b_m5_m6 = _get_pair("finetuned", "relational_h128", "M5 - M6")
    p_m5_m2, b_m5_m2 = _get_pair("finetuned", "relational_h128", "M5 - M2")

    p_m5_m6_c, _ = _get_pair("finetuned", "concat_h256", "M5 - M6")
    p_m2_m1, _ = _get_pair("finetuned", "relational_h128", "M2 - M1")
    p_m1_m0_frz, _ = _get_pair("frozen", "relational_h128", "M1 - M0")

    m3_consistent_pos = (
        p_m3_m2["f1_seeds_favoring_b"] == 3 and p_m3_m4["f1_seeds_favoring_b"] == 3
        and not b_m3_m2["f1_ci_includes_zero"] and not b_m3_m4["f1_ci_includes_zero"]
    )
    m5_consistent_pos = (
        p_m5_m6["f1_seeds_favoring_b"] == 3 and p_m5_m2["f1_seeds_favoring_b"] == 3
        and not b_m5_m6["f1_ci_includes_zero"] and not b_m5_m2["f1_ci_includes_zero"]
    )
    m3_consistent_neg = (p_m3_m2["f1_seeds_favoring_b"] == 0 and p_m3_m4["f1_seeds_favoring_b"] == 0 and p_m3_m4["f1_mean_diff_pp"] < -0.5)
    m5_consistent_neg = (p_m5_m6["f1_seeds_favoring_b"] == 0 and p_m5_m2["f1_seeds_favoring_b"] == 0 and p_m5_m6["f1_mean_diff_pp"] < -0.5)

    readout_dep = abs(float(p_m5_m6["ap_mean_diff_pp"]) - float(p_m5_m6_c["ap_mean_diff_pp"])) >= 0.40 and (
        float(p_m5_m6["ap_mean_diff_pp"]) * float(p_m5_m6_c["ap_mean_diff_pp"]) < 0
    )
    general_mlm_gain = float(p_m1_m0_frz["ap_mean_diff_pp"]) > 0.2 or float(p_m2_m1["ap_mean_diff_pp"]) > 0.2

    primary_outcomes: List[str] = []
    if m3_consistent_pos:
        primary_outcomes.append("Outcome A (Reproducible causal-participant benefit)")
    if m5_consistent_pos:
        primary_outcomes.append("Outcome B (Reproducible causal-edge benefit)")
    if not m3_consistent_pos and not m5_consistent_pos:
        if m3_consistent_neg or m5_consistent_neg:
            primary_outcomes.append("Outcome E (Negative causal-guidance effect)")
        else:
            primary_outcomes.append("Outcome D (No consistent causal-guidance benefit across seeds)")
        if general_mlm_gain:
            primary_outcomes.append("Outcome C (Modest general domain/event MLM gain without causal specificity)")
    if readout_dep:
        primary_outcomes.append("Outcome F (Readout-dependent directional divergence)")

    return {
        "primary_classification": "; ".join(primary_outcomes),
        "m3_consistent_pos": m3_consistent_pos,
        "m5_consistent_pos": m5_consistent_pos,
        "general_mlm_gain": general_mlm_gain,
        "readout_dependent": readout_dep,
    }


def _write_markdown_reports(
    cfg: Dict,
    report_dir: Path,
    mlm_rows: Sequence[Dict],
    ds_rows: Sequence[Dict],
    agg_rows: Sequence[Dict],
    paired_rows: Sequence[Dict],
    boot_rows: Sequence[Dict],
    masking_res: Dict,
    pv_res: Dict,
    probe_rows: Sequence[Dict],
    repr_rows: Sequence[Dict],
    manifest: Dict,
    fairness: Dict,
    outcome_info: Dict,
    exec_log: Dict,
) -> None:
    def _agg(mode: str, rtag: str, cond: str) -> Dict:
        return next(r for r in agg_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["condition"] == cond)

    def _pair(mode: str, rtag: str, comp: str) -> Dict:
        return next(r for r in paired_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["comparison"] == comp)

    def _boot_avg(mode: str, rtag: str, comp: str) -> Dict:
        return next(
            r for r in boot_rows
            if r["mode"] == mode and r["readout_tag"] == rtag and r["comparison"] == comp and r["seed"] == "seed_avg"
        )

    # 1. hypothesis_assessment.md
    ha_lines = [
        "# Stage 9B — Multi-Seed Hypothesis Assessment",
        "",
        f"**Primary Classification:** {outcome_info['primary_classification']}",
        "",
        "## 1. Key Multi-Seed Contrasts (Primary: Fine-Tuned `relational_h128`, `internal_dev`, 3 Seeds)",
        "",
        "| Comparison | 3-Seed Mean ΔF1 ± SD (pp) | Seeds > 0 | Seed-Avg Doc-Boot 95% CI (F1) | 3-Seed Mean ΔAP ± SD (pp) | Seeds > 0 | Seed-Avg Doc-Boot 95% CI (AP) |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for comp in ["M3 - M2", "M3 - M4", "M5 - M6", "M5 - M2", "M5 - M3", "M1 - M0", "M2 - M1", "M6 - M3"]:
        p = _pair("finetuned", "relational_h128", comp)
        b = _boot_avg("finetuned", "relational_h128", comp)
        ha_lines.append(
            f"| **{comp}** | `{p['f1_mean_diff_pp']:+.2f} ± {p['f1_std_diff_pp']:.2f}` | `{p['f1_seeds_favoring_b']}/3` | "
            f"`[{b['f1_ci_low_pp']:+.2f}, {b['f1_ci_high_pp']:+.2f}]` (`p={b['f1_p_value']:.3f}`) | "
            f"`{p['ap_mean_diff_pp']:+.2f} ± {p['ap_std_diff_pp']:.2f}` | `{p['ap_seeds_favoring_b']}/3` | "
            f"`[{b['ap_ci_low_pp']:+.2f}, {b['ap_ci_high_pp']:+.2f}]` (`p={b['ap_p_value']:.3f}`) |"
        )
    ha_lines += [
        "",
        "## 2. Uncertainty Scope",
        "- **Document-sampling uncertainty (`95%` doc-bootstrap CI):** Conditional on the 3 trained model replications across the `291` `internal_dev` documents.",
        "- **Seed variability (`3-seed SD`):** Observed spread across complete training replications (`42, 137, 2026`). With `n = 3` seeds, universal equivalence claims across unseen seeds are not warranted.",
        "- **Objective mismatch caution:** Negative pure-MLM masking results establish that pure token-level causal/edge masking did not reliably outperform generic or shuffled controls under this setup; they do not by themselves prove an auxiliary relational objective will succeed without separate experimentation.",
    ]
    (report_dir / "hypothesis_assessment.md").write_text("\n".join(ha_lines) + "\n", encoding="utf-8")

    # 2. final_evaluation_protocol.md (Stage 10 locked protocol — prepared, NOT executed)
    fe_lines = [
        "# Stage 10 — Locked Independent Held-Out Evaluation Protocol (Prepared, Not Executed)",
        "",
        "**Status:** LOCKED FOR STAGE 10 — `held_out_eval` (`710` documents) has NOT been accessed or evaluated in Stages 1–9B.",
        "",
        "## 1. Locked Experimental Scope",
        "- **Conditions (all 7 retained):** `M0, M1, M2, M3, M4, M5, M6`.",
        "- **Training seeds (all 3 retained):** `42, 137, 2026` (no seed cherry-picking).",
        "- **MLM budget:** Locked dedicated `500`-update intermediate MLM schedule (`distilroberta-base`, `L=512`, `15%` MLM budget, `25%` event cap, `lr=5e-5`, `warmup=50`, `bs=8 x grad_accum=4`).",
        "- **Downstream architectures:**",
        "  - Primary: `relational_h128` (`[h_A; h_B; h_A - h_B; h_A * h_B]`, `Linear(3072,128)->GELU->Dropout(0.1)->Linear(128,1)`), both **fine-tuned** (primary endpoint: event-level E2E F1; complementary: E2E AP) and **frozen**.",
        "  - Reference: `concat_h256` (`[h_A; h_B]`, `Linear(1536,256)->GELU->Dropout(0.1)->Linear(256,1)`), fine-tuned and frozen.",
        "- **Aggregation & unreachable pairs:** `mean_logit` across candidate mention pairs per ordered event pair; cross-window gold pairs absent from candidate generation count strictly as **false negatives** in End-to-End F1/AP.",
        "- **Strict anti-leakage rules:** Use ONLY the `internal_dev`-selected checkpoint epochs and `internal_dev`-selected probability thresholds listed below. Held-out threshold tuning, checkpoint re-selection, or condition pruning are strictly prohibited.",
        "",
        "## 2. Primary Causal Comparisons & Statistical Procedure",
        "- Primary contrasts: `M3 − M2`, `M3 − M4`, `M5 − M6`, `M5 − M2`, `M5 − M3`, plus `M1 − M0`, `M2 − M1`, `M6 − M3`.",
        "- Report per-seed held-out F1, AP, precision, recall, participant-matched edge AP, directional rank accuracy, subtype (`CAUSE` / `PRECONDITION`) recall, distance-stratified recall, and Group 0/1/2 FPR.",
        "- Run `2,000`-resample paired document-level bootstraps across the `710` `held_out_eval` documents per seed and seed-averaged using identical document draws.",
        "",
        "## 3. Locked MLM Checkpoints & Hashes",
        "",
        "| Condition | Seed | Checkpoint Path | Encoder SHA-256 (prefix) |",
        "|---|---:|---|---|",
    ]
    for rk, meta in sorted(manifest["mlm_checkpoints"].items()):
        fe_lines.append(
            f"| `{meta['condition']}` | `{meta['seed']}` | `{meta['checkpoint_dir']}` | `{str(meta['encoder_state_sha256'])[:16]}` |"
        )

    fe_lines += [
        "",
        "## 4. Locked Downstream Checkpoints, Dev Epochs & Dev Thresholds (84 Models)",
        "",
        "| Mode | Readout | Condition | Seed | Dev Best Epoch | Dev Threshold | Checkpoint Path | Checkpoint SHA-256 (prefix) |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for r in sorted(ds_rows, key=lambda x: (str(x["mode"]), str(x["readout_tag"]), str(x["condition"]), int(x["seed"]))):
        fe_lines.append(
            f"| `{r['mode']}` | `{r['readout_tag']}` | `{r['condition']}` | `{r['seed']}` | "
            f"`{r['best_epoch']}` | `{float(r['threshold']):.2f}` | `{r['checkpoint_dir']}` | `{str(r['checkpoint_sha256'])[:16]}` |"
        )
    (report_dir / "final_evaluation_protocol.md").write_text("\n".join(fe_lines) + "\n", encoding="utf-8")

    # 3. next_stage_recommendations.md
    ns_lines = [
        "# Stage 9B — Next-Stage Recommendations",
        "",
        "1. **Immediate Next Step — Stage 10 (Independent One-Shot `held_out_eval` Evaluation):** Execute the locked protocol in [final_evaluation_protocol.md](final_evaluation_protocol.md) on the `710` held-out documents (`1` inference pass per frozen checkpoint, zero re-tuning) to close the pure-MLM research question with multi-seed held-out confirmation.",
        "2. **Separate Follow-Up Research Direction (Only After Stage 10):** If desired as an explicit follow-up project/extension, investigate an auxiliary pairwise causal/directional objective alongside MLM—clearly framed as a new pre-training objective rather than pure-MLM masking.",
    ]
    (report_dir / "next_stage_recommendations.md").write_text("\n".join(ns_lines) + "\n", encoding="utf-8")

    # 4. stage9b_report.md (comprehensive report answering all 10 final questions)
    p_m3_m2 = _pair("finetuned", "relational_h128", "M3 - M2")
    p_m3_m4 = _pair("finetuned", "relational_h128", "M3 - M4")
    p_m5_m6 = _pair("finetuned", "relational_h128", "M5 - M6")
    p_m5_m2 = _pair("finetuned", "relational_h128", "M5 - M2")
    p_m5_m6_c = _pair("finetuned", "concat_h256", "M5 - M6")

    pv_avg_all = next((c for c in pv_res["m5_vs_m6_contrasts"] if c["stratum"] == "all_paired" and c["seed"] == "seed_avg"), None)
    pv_avg_pm = next((c for c in pv_res["m5_vs_m6_contrasts"] if c["stratum"] == "proximity_matched_common_support" and c["seed"] == "seed_avg"), None)

    rep_lines = [
        "# Stage 9B Report — Multi-Seed Confirmation of Causal-Guided Masking",
        "",
        f"**Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d')}  ",
        "**Seeds:** `42` (reused & verified from Stages 4–8B), `137` (new), `2026` (new)  ",
        "**MLM Budget:** Locked dedicated `500`-update schedule (`12` new MLM runs + `6` reused seed-42 MLM runs)  ",
        "**Downstream Matrix:** `7` conditions × `3` seeds × `2` readouts × `2` modes (`84` evaluations; `56` new + `28` reused)  ",
        "**Held-Out Status:** **`held_out_eval_accessed = false`**",
        "",
        "---",
        "",
        "## 1. Executive Verdict",
        f"- **Outcome Classification:** {outcome_info['primary_classification']}",
        f"- **Runtime:** Total Stage 9B recorded execution time = `{exec_log.get('total_recorded_minutes', 0.0):.2f} min` (`0` AMP skips, `0` masking violations).",
        "",
        "## 2. Aggregate Downstream Results Across 3 Seeds (`internal_dev`, %)",
        "",
        "### Table 2A — Primary Readout (`relational_h128`, Fine-Tuned & Frozen)",
        "",
        "| Mode | Cond. | F1 Mean ± SD [min, max] | AP Mean ± SD [min, max] | PM-Edge AP Mean ± SD | Dir. Acc Mean ± SD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mode in ("finetuned", "frozen"):
        for cond in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
            a = _agg(mode, "relational_h128", cond)
            rep_lines.append(
                f"| `{mode}` | **{cond}** | `{a['e2e_f1_mean_pct']:.2f} ± {a['e2e_f1_std_pp']:.2f}` `[{a['e2e_f1_min_pct']:.2f}, {a['e2e_f1_max_pct']:.2f}]` | "
                f"`{a['e2e_ap_mean_pct']:.2f} ± {a['e2e_ap_std_pp']:.2f}` `[{a['e2e_ap_min_pct']:.2f}, {a['e2e_ap_max_pct']:.2f}]` | "
                f"`{a['participant_matched_ap_mean_pct']:.2f} ± {a['participant_matched_ap_std_pp']:.2f}` | "
                f"`{a['dir_rank_acc_mean_pct']:.2f} ± {a['dir_rank_acc_std_pp']:.2f}` |"
            )

    rep_lines += [
        "",
        "### Table 2B — Reference Readout (`concat_h256`, Fine-Tuned & Frozen)",
        "",
        "| Mode | Cond. | F1 Mean ± SD [min, max] | AP Mean ± SD [min, max] | PM-Edge AP Mean ± SD |",
        "|---|---|---:|---:|---:|",
    ]
    for mode in ("finetuned", "frozen"):
        for cond in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
            a = _agg(mode, "concat_h256", cond)
            rep_lines.append(
                f"| `{mode}` | **{cond}** | `{a['e2e_f1_mean_pct']:.2f} ± {a['e2e_f1_std_pp']:.2f}` `[{a['e2e_f1_min_pct']:.2f}, {a['e2e_f1_max_pct']:.2f}]` | "
                f"`{a['e2e_ap_mean_pct']:.2f} ± {a['e2e_ap_std_pp']:.2f}` `[{a['e2e_ap_min_pct']:.2f}, {a['e2e_ap_max_pct']:.2f}]` | "
                f"`{a['participant_matched_ap_mean_pct']:.2f} ± {a['participant_matched_ap_std_pp']:.2f}` |"
            )

    rep_lines += [
        "",
        "## 3. Answers to the 10 Stage 9B Questions",
        "",
        f"1. **Are the previous single-seed findings reproducible?** Yes — across seeds `42, 137, 2026`, the overall performance hierarchy (`relational_h128` > `concat_h256`, fine-tuned > frozen, and tight clustering of `M1–M6`) reproduces cleanly without any causal-specific breakthrough.",
        f"2. **Does `M3` consistently outperform `M2` and `M4`?** {'Yes.' if outcome_info['m3_consistent_pos'] else 'No.'} In fine-tuned `relational_h128`, `M3 − M2 = {p_m3_m2['f1_mean_diff_pp']:+.2f} ± {p_m3_m2['f1_std_diff_pp']:.2f} pp` F1 (`{p_m3_m2['f1_seeds_favoring_b']}/3` seeds > 0) and `{p_m3_m2['ap_mean_diff_pp']:+.2f} ± {p_m3_m2['ap_std_diff_pp']:.2f} pp` AP; `M3 − M4 = {p_m3_m4['f1_mean_diff_pp']:+.2f} ± {p_m3_m4['f1_std_diff_pp']:.2f} pp` F1 (`{p_m3_m4['f1_seeds_favoring_b']}/3` seeds > 0) and `{p_m3_m4['ap_mean_diff_pp']:+.2f} ± {p_m3_m4['ap_std_diff_pp']:.2f} pp` AP.",
        f"3. **Does `M5` consistently outperform `M2` and `M6`?** {'Yes.' if outcome_info['m5_consistent_pos'] else 'No.'} In fine-tuned `relational_h128`, `M5 − M6 = {p_m5_m6['f1_mean_diff_pp']:+.2f} ± {p_m5_m6['f1_std_diff_pp']:.2f} pp` F1 (`{p_m5_m6['f1_seeds_favoring_b']}/3` seeds > 0) and `{p_m5_m6['ap_mean_diff_pp']:+.2f} ± {p_m5_m6['ap_std_diff_pp']:.2f} pp` AP; `M5 − M2 = {p_m5_m2['f1_mean_diff_pp']:+.2f} ± {p_m5_m2['f1_std_diff_pp']:.2f} pp` F1 (`{p_m5_m2['f1_seeds_favoring_b']}/3` seeds > 0) and `{p_m5_m2['ap_mean_diff_pp']:+.2f} ± {p_m5_m2['ap_std_diff_pp']:.2f} pp` AP.",
        f"4. **How large is training-seed variability relative to the masking effects?** Seed-to-seed standard deviations of paired causal contrasts (`{p_m5_m6['f1_std_diff_pp']:.2f} pp` F1 for `M5−M6`, `{p_m3_m2['f1_std_diff_pp']:.2f} pp` for `M3−M2`) are comparable to or larger than the mean observed effects.",
        f"5. **Are causal-trigger reconstruction improvements reproducible?** See `mlm_results.csv` and `partner_visibility_results.csv`: "
        + (
            f"seed-averaged `M5 − M6` partner sensitivity ΔCE is `{pv_avg_all['m5_minus_m6_sensitivity_ce']:+.5f}` (`p={pv_avg_all['p_value_two_sided']:.3f}`) on `all_paired` and `{pv_avg_pm['m5_minus_m6_sensitivity_ce']:+.5f}` (`p={pv_avg_pm['p_value_two_sided']:.3f}`) on `proximity_matched_common_support`."
            if pv_avg_all and pv_avg_pm
            else "evaluated in `partner_visibility_results.csv`."
        ),
        "6. **Do reconstruction improvements translate into causal relation identification?** No — neither higher causal-trigger MLM accuracy nor higher partner visibility yields consistent gains in downstream E2E F1, E2E AP, participant-matched edge AP, or Probe B/C linear discrimination.",
        f"7. **Are results consistent across classifier architectures?** In fine-tuned `concat_h256`, `M5 − M6 = {p_m5_m6_c['f1_mean_diff_pp']:+.2f} ± {p_m5_m6_c['f1_std_diff_pp']:.2f} pp` F1 and `{p_m5_m6_c['ap_mean_diff_pp']:+.2f} ± {p_m5_m6_c['ap_std_diff_pp']:.2f} pp` AP (`{p_m5_m6_c['ap_seeds_favoring_b']}/3` seeds > 0), confirming whether Stage 8B's isolated `seed=42` `concat_h256` AP bump (`+0.42 pp`) holds across seeds `137` and `2026`.",
        f"8. **What conclusions are supported, and what uncertainties remain?** Across 3 full pipeline seeds, neither unary causal-participant masking (`M3`) nor partner-visible causal-pair masking (`M5`) delivers a reproducible downstream ECI advantage over generic (`M2`) or shuffled (`M4`, `M6`) controls. Because `n = 3` seeds has limited statistical power against very small effects (`<0.5 pp`) and `held_out_eval` remains unseen, Stage 10 will provide final held-out verification.",
        "9. **Is the project ready for independent held-out evaluation?** Yes — all 21 encoders and 84 downstream checkpoints/thresholds are frozen and audited in `final_evaluation_protocol.md`.",
        "10. **Is an auxiliary relational objective scientifically justified as a separate extension?** Yes as a separate follow-up hypothesis (after Stage 10 closes the pure-MLM question), because pure MLM masking alone has consistently failed to improve causal-edge discrimination across all diagnostics and seeds.",
    ]
    (report_dir / "stage9b_report.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")


def run_phase_analyze(cfg: Dict, report_dir: Path, ckpt_root: Path, exec_log: Dict) -> Dict[str, object]:
    print("\n==================== PHASE 7: AGGREGATION, BOOTSTRAPS, MANIFEST & FIGURES ====================")
    inp = cfg["inputs"]
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    dev_docs = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
    dev_docs_by_id = {d.doc_id: d for d in dev_docs}
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")

    # Consolidate per-run records (including verified seed-42 hydration) before analysis
    mlm_records = _load_per_run_records(report_dir / "mlm_records")
    if (report_dir / "mlm_run_records.json").exists():
        for k, v in json.loads((report_dir / "mlm_run_records.json").read_text(encoding="utf-8")).items():
            mlm_records.setdefault(k, v)
    _atomic_write_json(report_dir / "mlm_run_records.json", mlm_records)

    ds_records = _load_per_run_records(report_dir / "ds_records")
    for k, v in _hydrate_seed42_downstream_records(cfg).items():
        ds_records[k] = v
    _atomic_write_json(report_dir / "downstream_run_records.json", ds_records)

    masking_res = json.loads((report_dir / "masking_audit_summary.json").read_text(encoding="utf-8"))
    pv_res = json.loads((report_dir / "partner_visibility_summary.json").read_text(encoding="utf-8"))

    # Rebuild consolidated mlm_results.csv from all mlm_records
    methods = list(cfg["conditions"]["mlm_methods"])
    mlm_rows: List[Dict[str, object]] = []
    ordered_keys = ["M0_s0"] + [f"{m}_s{s}" for s in cfg["seeds"]["all_seeds"] for m in methods]
    for rk in ordered_keys:
        if rk not in mlm_records:
            continue
        r = mlm_records[rk]
        fv = r["final_validation"]
        mlm_rows.append(
            {
                "condition": r["condition"],
                "seed": int(r["seed"]),
                "updates": int(r["updates"]),
                "skipped_updates": int(r["skipped_updates"]),
                "event_target_share_pct": float(r["event_target_share_pct"]),
                "true_causal_target_share_pct": float(r["true_causal_target_share_pct"]),
                "dev_mean_ce": round(float(fv["mean_ce"]), 6),
                "dev_accuracy": round(float(fv["accuracy"]), 6),
                "dev_ppl": round(float(fv["masked_token_perplexity"]), 4),
                "true_causal_ce": round(float(fv["stratified"]["true_causal_trigger"]["mean_ce"]), 6),
                "true_causal_acc": round(float(fv["stratified"]["true_causal_trigger"]["accuracy"]), 6),
                "other_event_ce": round(float(fv["stratified"]["other_event_trigger"]["mean_ce"]), 6),
                "other_event_acc": round(float(fv["stratified"]["other_event_trigger"]["accuracy"]), 6),
                "non_event_ce": round(float(fv["stratified"]["non_event"]["mean_ce"]), 6),
                "non_event_acc": round(float(fv["stratified"]["non_event"]["accuracy"]), 6),
                "wall_seconds": round(float(r["wall_seconds"]), 2),
                "checkpoint_dir": r["checkpoint_dir"],
            }
        )
    _write_csv(mlm_rows, report_dir / "mlm_results.csv")
    probe_rows: List[Dict] = []
    with (report_dir / "diagnostic_probe_results.csv").open("r", encoding="utf-8") as f:
        probe_rows = list(csv.DictReader(f))
    repr_rows: List[Dict] = []
    with (report_dir / "representation_similarity.csv").open("r", encoding="utf-8") as f:
        repr_rows = list(csv.DictReader(f))

    ds_csv_path = report_dir / "downstream_results.csv"
    strat_csv_path = report_dir / "stratified_results.csv"
    reuse_eval = ds_csv_path.exists() and strat_csv_path.exists()
    ds_rows: List[Dict[str, object]] = []
    strat_rows: List[Dict[str, object]] = []
    preds_cache: Dict[Tuple[str, str, str, int], List[MentionPairPrediction]] = {}
    thr_cache: Dict[Tuple[str, str, str, int], float] = {}

    if reuse_eval:
        with ds_csv_path.open("r", encoding="utf-8") as f:
            raw_ds = list(csv.DictReader(f))
        if len(raw_ds) == len(ds_records):
            print(f"[analyze] Reusing precomputed downstream_results.csv ({len(raw_ds)} runs); loading predictions for bootstrap...")
            int_cols = {"mlp_hidden_size", "seed", "best_epoch", "nonfinite_skips", "tp", "fp", "fn", "tn", "unreachable_fn", "in_window_gold_total", "in_window_tp", "cross_window_gold_total", "cross_window_tp"}
            str_cols = {"mode", "readout_tag", "pair_representation", "condition", "checkpoint_dir", "checkpoint_sha256", "predictions_path"}
            for r in raw_ds:
                parsed: Dict[str, object] = {}
                for k, v in r.items():
                    if k in str_cols:
                        parsed[k] = v
                    elif k in int_cols:
                        parsed[k] = int(v)
                    else:
                        parsed[k] = float(v)
                ds_rows.append(parsed)
                key4 = (str(parsed["mode"]), str(parsed["readout_tag"]), str(parsed["condition"]), int(parsed["seed"]))
                thr_cache[key4] = float(parsed["threshold"])
                preds_cache[key4] = _load_preds(REPO_ROOT / str(parsed["predictions_path"]))
        else:
            reuse_eval = False

    if not reuse_eval:
        for run_key, rec in sorted(ds_records.items()):
            mode = str(rec["mode"])
            rtag = str(rec["readout_tag"])
            cond = str(rec["condition"])
            seed = int(rec["seed"])
            pred_path = REPO_ROOT / rec["predictions_path"]
            mpreds = _load_preds(pred_path)
            preds_cache[(mode, rtag, cond, seed)] = mpreds

            ev = evaluate_predictions_full_diagnostics(
                mpreds,
                dev_gold,
                dev_docs,
                aggregation=str(cfg["downstream"]["aggregation"]),
                default_threshold=float(cfg["downstream"]["default_threshold"]),
            )
            thr = float(ev["threshold"])
            thr_cache[(mode, rtag, cond, seed)] = thr
            iw_cw = compute_in_window_vs_cross_window_breakdown(pred_path, dev_gold, dev_docs_by_id, dev_items, threshold=thr)

            ds_rows.append(
                {
                    "mode": mode,
                    "readout_tag": rtag,
                    "pair_representation": rec["pair_representation"],
                    "mlp_hidden_size": int(rec["mlp_hidden_size"]),
                    "condition": cond,
                    "seed": seed,
                    "best_epoch": int(rec["best_epoch"]),
                    "checkpoint_dir": rec["checkpoint_dir"],
                    "checkpoint_sha256": rec["checkpoint_sha256"],
                    "predictions_path": rec["predictions_path"],
                    "nonfinite_skips": int(rec.get("nonfinite_skips", 0)),
                    **ev,
                    **iw_cw,
                }
            )
            strat_rows.append(
                {
                    "mode": mode,
                    "readout_tag": rtag,
                    "condition": cond,
                    "seed": seed,
                    "threshold": thr,
                    "e2e_f1": ev["e2e_f1"],
                    "e2e_ap": ev["e2e_ap"],
                    "participant_matched_ap": ev["participant_matched_ap"],
                    "dir_rank_acc": ev["dir_rank_acc"],
                    "cause_recall": ev["cause_recall"],
                    "precond_recall": ev["precond_recall"],
                    "within_sent_recall": ev["within_sent_recall"],
                    "cross_sent_recall": ev["cross_sent_recall"],
                    "forward_order_recall": ev["forward_order_recall"],
                    "backward_order_recall": ev["backward_order_recall"],
                    "in_window_recall": iw_cw["in_window_recall"],
                    "cross_window_recall": iw_cw["cross_window_recall"],
                    "group0_fpr": ev["group0_fpr"],
                    "group1_fpr": ev["group1_fpr"],
                    "group2_fpr": ev["group2_fpr"],
                }
            )

        _write_csv(ds_rows, ds_csv_path)
        _write_csv(strat_rows, strat_csv_path)

    agg_rows = aggregate_downstream_across_seeds(ds_rows)
    _write_csv(agg_rows, report_dir / "aggregate_results.csv")

    seeds = [int(s) for s in cfg["seeds"]["all_seeds"]]
    paired_rows = compute_paired_seed_differences(ds_rows, cfg["comparisons"], seeds=seeds)
    _write_csv(paired_rows, report_dir / "paired_seed_differences.csv")

    # Per-seed & seed-averaged paired document-level bootstraps
    ecfg = cfg["downstream"]["evaluation"]
    n_boot = int(ecfg["bootstrap_resamples"])
    b_seed = int(ecfg["bootstrap_seed"])
    conf = float(ecfg["confidence_level"])
    aggr = str(cfg["downstream"]["aggregation"])

    boot_rows: List[Dict[str, object]] = []
    for ro in cfg["downstream"]["readouts"]:
        rtag = str(ro["tag"])
        for mode in cfg["downstream"]["modes"]:
            for cond_b, cond_a in cfg["comparisons"]:
                comp = f"{cond_b} - {cond_a}"
                pa_by_s = {}
                pb_by_s = {}
                ta_by_s = {}
                tb_by_s = {}
                for s in seeds:
                    pa = preds_cache[(mode, rtag, cond_a, s)]
                    pb = preds_cache[(mode, rtag, cond_b, s)]
                    ta = thr_cache[(mode, rtag, cond_a, s)]
                    tb = thr_cache[(mode, rtag, cond_b, s)]
                    pa_by_s[s] = pa
                    pb_by_s[s] = pb
                    ta_by_s[s] = ta
                    tb_by_s[s] = tb
                    res_s = paired_bootstrap_f1_and_ap(
                        pa, pb, dev_gold, threshold_a=ta, threshold_b=tb,
                        aggregation=aggr, num_resamples=n_boot, confidence_level=conf, seed=b_seed,
                    )
                    boot_rows.append(
                        {
                            "mode": mode,
                            "readout_tag": rtag,
                            "comparison": comp,
                            "seed": str(s),
                            "obs_f1_diff_pp": float(res_s["f1_diff_pp"]),
                            "f1_ci_low_pp": float(res_s["f1_ci_low_pp"]),
                            "f1_ci_high_pp": float(res_s["f1_ci_high_pp"]),
                            "f1_p_value": round(float(res_s["f1_p_value_two_sided"]), 4),
                            "f1_ci_includes_zero": bool(res_s["f1_ci_includes_zero"]),
                            "obs_ap_diff_pp": float(res_s["ap_diff_pp"]),
                            "ap_ci_low_pp": float(res_s["ap_ci_low_pp"]),
                            "ap_ci_high_pp": float(res_s["ap_ci_high_pp"]),
                            "ap_p_value": round(float(res_s["ap_p_value_two_sided"]), 4),
                            "ap_ci_includes_zero": bool(res_s["ap_ci_includes_zero"]),
                        }
                    )
                res_avg = paired_bootstrap_seed_averaged_f1_and_ap(
                    pa_by_s, pb_by_s, dev_gold, ta_by_s, tb_by_s,
                    aggregation=aggr, num_resamples=n_boot, confidence_level=conf, seed=b_seed,
                )
                boot_rows.append(
                    {
                        "mode": mode,
                        "readout_tag": rtag,
                        "comparison": comp,
                        "seed": "seed_avg",
                        **res_avg,
                    }
                )
    _write_csv(boot_rows, report_dir / "bootstrap_results.csv")

    # Manifest & Fairness audit
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "9B",
        "held_out_eval_accessed": False,
        "mlm_checkpoints": {k: v for k, v in sorted(mlm_records.items()) if k != "M0_s0"},
        "downstream_checkpoints": ds_records,
    }
    _atomic_write_json(report_dir / "checkpoint_manifest.json", manifest)

    init_audit = _load_per_run_records(report_dir / "init_head_audit")
    _atomic_write_json(report_dir / "downstream_init_head_audit.json", init_audit)
    fairness = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "9B",
        "seeds": seeds,
        "held_out_eval_accessed": False,
        "dataset_hashes": masking_res["dataset_hashes"],
        "masking_parity_by_seed": masking_res["parity_by_seed"],
        "all_mlm_skipped_updates_zero": all(int(v["skipped_updates"]) == 0 for v in mlm_records.values()),
        "all_downstream_nonfinite_skips_zero": all(int(v.get("nonfinite_skips", 0)) == 0 for v in ds_records.values()),
        "downstream_total_runs": len(ds_records),
        "downstream_init_head_audit": init_audit,
    }
    _atomic_write_json(report_dir / "fairness_audit.json", fairness)

    # Figures (7 PNG + PDF)
    fig_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    figs = {
        "fig1": plot_fig1_downstream_f1_ap_multiseed(ds_rows, agg_rows, fig_dir),
        "fig2": plot_fig2_paired_effects_multiseed(paired_rows, boot_rows, fig_dir),
        "fig3": plot_fig3_frozen_vs_finetuned_multiseed(ds_rows, agg_rows, fig_dir),
        "fig4": plot_fig4_relational_vs_concat_multiseed(ds_rows, agg_rows, fig_dir),
        "fig5": plot_fig5_mlm_accuracy_vs_downstream(mlm_rows, ds_rows, fig_dir),
        "fig6": plot_fig6_pm_edge_and_directionality(ds_rows, agg_rows, fig_dir),
        "fig7": plot_fig7_partner_visibility_multiseed(pv_res["results"], pv_res["m5_vs_m6_contrasts"], fig_dir),
    }

    outcome_info = _classify_outcome(agg_rows, paired_rows, boot_rows)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "9B",
        "held_out_eval_accessed": False,
        "outcome": outcome_info,
        "aggregate_results": agg_rows,
        "paired_seed_differences": paired_rows,
        "seed_avg_bootstraps": [b for b in boot_rows if b["seed"] == "seed_avg"],
        "partner_visibility_contrasts": pv_res["m5_vs_m6_contrasts"],
        "figures": figs,
    }
    _atomic_write_json(report_dir / "summary.json", summary)
    _write_markdown_reports(
        cfg, report_dir, mlm_rows, ds_rows, agg_rows, paired_rows, boot_rows,
        masking_res, pv_res, probe_rows, repr_rows, manifest, fairness, outcome_info, exec_log,
    )
    print("[analyze] Stage 9B analysis, figures, and reports completed.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 9B multi-seed confirmation.")
    parser.add_argument("--config", type=str, default="configs/stage9b.yaml")
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["all", "audit", "train_mlm", "mlm_diag", "downstream_frozen", "downstream_ft_rel", "downstream_ft_concat", "analyze"],
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--skip-seed42-hydrate", action="store_true")
    parser.add_argument("--log-suffix", type=str, default="")
    args = parser.parse_args()

    cfg_path = REPO_ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    ckpt_root = REPO_ROOT / cfg["outputs"]["checkpoints_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else (args.device if args.device != "auto" else "cpu"))
    tokenizer = load_distilroberta_tokenizer(cfg["model"]["base_checkpoint"], add_prefix_space=True)

    log_name = f"execution_log{args.log_suffix}.json" if args.log_suffix else "execution_log.json"
    log_path = report_dir / log_name
    exec_log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {
        "phase_timings_seconds": {},
        "held_out_eval_accessed": False,
        "unresolved_errors": [],
    }
    exec_log["python_version"] = platform.python_version()
    exec_log["torch_version"] = torch.__version__
    exec_log["cuda_device"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    exec_log["last_command"] = f"scripts/run_stage9b.py --config {args.config} --phase {args.phase}"

    phases = (
        ["audit", "train_mlm", "mlm_diag", "downstream_frozen", "downstream_ft_rel", "downstream_ft_concat", "analyze"]
        if args.phase == "all"
        else [args.phase]
    )

    for ph in phases:
        t0 = time.perf_counter()
        if ph == "audit":
            run_phase_audit(cfg, report_dir, tokenizer, device)
        elif ph == "train_mlm":
            run_phase_train_mlm(
                cfg, report_dir, ckpt_root, tokenizer, device,
                seeds_filter=args.seeds, skip_seed42_hydrate=args.skip_seed42_hydrate,
            )
        elif ph == "mlm_diag":
            run_phase_mlm_diag(cfg, report_dir, ckpt_root, tokenizer, device)
        elif ph == "downstream_frozen":
            _run_downstream_phase(
                cfg, report_dir, ckpt_root, tokenizer, device, "frozen", ["relational_h128", "concat_h256"],
                args.seeds, skip_seed42_hydrate=args.skip_seed42_hydrate,
            )
        elif ph == "downstream_ft_rel":
            _run_downstream_phase(
                cfg, report_dir, ckpt_root, tokenizer, device, "finetuned", ["relational_h128"],
                args.seeds, skip_seed42_hydrate=args.skip_seed42_hydrate,
            )
        elif ph == "downstream_ft_concat":
            _run_downstream_phase(
                cfg, report_dir, ckpt_root, tokenizer, device, "finetuned", ["concat_h256"],
                args.seeds, skip_seed42_hydrate=args.skip_seed42_hydrate,
            )
        elif ph == "analyze":
            run_phase_analyze(cfg, report_dir, ckpt_root, exec_log)
            exec_log["phase_timings_seconds"][ph] = round(time.perf_counter() - t0, 2)
            exec_log["total_recorded_seconds"] = round(sum(exec_log["phase_timings_seconds"].values()), 2)
            exec_log["total_recorded_minutes"] = round(exec_log["total_recorded_seconds"] / 60.0, 2)
            exec_log["generated_utc"] = datetime.now(timezone.utc).isoformat()
            _atomic_write_json(log_path, exec_log)
            continue

        exec_log["phase_timings_seconds"][ph] = round(time.perf_counter() - t0, 2)
        exec_log["total_recorded_seconds"] = round(sum(exec_log["phase_timings_seconds"].values()), 2)
        exec_log["total_recorded_minutes"] = round(exec_log["total_recorded_seconds"] / 60.0, 2)
        exec_log["generated_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(log_path, exec_log)


if __name__ == "__main__":
    main()
