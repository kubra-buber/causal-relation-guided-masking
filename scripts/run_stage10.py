#!/usr/bin/env python3
"""Stage 10 runner: Locked held-out evaluation (held_out_eval, 710 docs) and statistical analysis.

Phases:
  - ``verify``: Pre-access integrity audit (split disjointness, held-out file hashes, 18 MLM
                encoder hashes, 84 downstream checkpoint hashes & exact locked thresholds).
                Does NOT read held-out document contents or run inference.
  - ``infer``:  Resumable locked inference across all 84 checkpoints on ``held_out_eval``
                (requires ``--allow-held-out``).
  - ``analyze``: Paired seed differences, 2,000-resample paired document bootstraps (with
                Holm-Bonferroni adjustment for the 4 primary contrasts), stratified error
                analysis, real-data error examples, dev-vs-heldout comparison, and all 7 figures
                (requires ``--allow-held-out``).
  - ``all``:    Execute ``verify`` -> ``infer`` -> ``analyze`` sequentially.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import transformers
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_parsed_documents
from src.downstream_dataset import load_gold_event_pairs
from src.stage9b_analysis import aggregate_downstream_across_seeds, compute_paired_seed_differences
from src.stage10_evaluation import (
    build_dev_vs_heldout_comparison,
    compute_all_paired_bootstraps_fast,
    compute_shared_errors_and_examples,
    load_event_predictions_gz,
    load_locked_checkpoint_registry,
    run_locked_heldout_inference,
    verify_stage10_prerequisites,
)
from src.stage10_plotting import generate_all_stage10_figures


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_csv(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _append_execution_log(log_path: Path, entry: Dict[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object]
    if log_path.exists():
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "stage": "10",
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "platform": platform.platform(),
            },
            "runs": [],
        }
    payload["runs"].append(entry)
    log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_stratified_table(downstream_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Aggregate stratified recall, FPR, and directional metrics across seeds per (mode, readout, cond)."""
    strat_keys = [
        ("cause_recall", "recall", "CAUSE gold recall"),
        ("precond_recall", "recall", "PRECONDITION gold recall"),
        ("within_sent_recall", "recall", "Intra-sentence gold recall"),
        ("cross_sent_recall", "recall", "Cross-sentence gold recall"),
        ("forward_order_recall", "recall", "Forward-order gold recall"),
        ("backward_order_recall", "recall", "Backward-order gold recall"),
        ("dist_near_0_15_recall", "distance_recall", "Trigger distance 0-15 words recall"),
        ("dist_mid_16_60_recall", "distance_recall", "Trigger distance 16-60 words recall"),
        ("dist_far_61_plus_recall", "distance_recall", "Trigger distance 61+ words recall"),
        ("group0_fpr", "negative_fpr", "Group 0 (neither causal) negative FPR"),
        ("group1_fpr", "negative_fpr", "Group 1 (one causal) negative FPR"),
        ("group2_fpr", "negative_fpr", "Group 2 (both causal) negative FPR"),
        ("reverse_fpr", "directional", "Reverse-direction negative FPR"),
        ("dir_rank_acc", "directional", "Directional ranking accuracy"),
        ("participant_matched_ap", "edge_discrim", "Participant-matched edge AP"),
        ("participant_matched_f1", "edge_discrim", "Participant-matched edge F1"),
        ("participant_matched_auroc", "edge_discrim", "Participant-matched edge AUROC"),
    ]
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for r in downstream_rows:
        grouped[(str(r["mode"]), str(r["readout_tag"]), str(r["condition"]))].append(r)

    out: List[Dict[str, object]] = []
    for (mode, rtag, cond), rs in sorted(grouped.items()):
        rs_s = sorted(rs, key=lambda x: int(x["seed"]))
        for skey, sgroup, desc in strat_keys:
            vals = np.array([float(x[skey]) * 100.0 for x in rs_s], dtype=np.float64)
            row: Dict[str, object] = {
                "mode": mode,
                "readout_tag": rtag,
                "condition": cond,
                "stratum_group": sgroup,
                "stratum": skey,
                "description": desc,
                "num_seeds": len(rs_s),
                "mean_pct": round(float(np.mean(vals)), 4),
                "std_pp": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "min_pct": round(float(np.min(vals)), 4),
                "max_pct": round(float(np.max(vals)), 4),
            }
            for x in rs_s:
                row[f"seed_{int(x['seed'])}_pct"] = round(float(x[skey]) * 100.0, 4)
            out.append(row)
    return out


def run_analyze_phase(cfg: Dict[str, object], repo_root: Path) -> Dict[str, object]:
    """Run all statistical analyses, error analyses, dev-vs-heldout tables, and 7 figures."""
    t0 = time.perf_counter()
    inputs = cfg["inputs"]
    lp = cfg["locked_protocol"]
    ev_cfg = cfg["evaluation"]
    outs = cfg["outputs"]

    pred_dir = repo_root / outs["predictions_dir"]
    entries, _ = load_locked_checkpoint_registry(
        repo_root=repo_root,
        stage9b_downstream_csv=repo_root / inputs["stage9b_downstream_csv"],
        stage9b_manifest_json=repo_root / inputs["stage9b_manifest_json"],
    )

    # Load all 84 cached metrics & event-level predictions (zero model inference!)
    downstream_rows: List[Dict[str, object]] = []
    agg_by_key: Dict[str, Dict[Tuple[str, str, str], object]] = {}
    thresholds_by_key: Dict[str, float] = {}

    for e in entries:
        rk = str(e["run_key"])
        meta_p = pred_dir / f"{rk}_metrics.json"
        pred_p = pred_dir / f"{rk}_event_preds.jsonl.gz"
        if not meta_p.exists() or not pred_p.exists():
            raise FileNotFoundError(f"Missing inference output for {rk}: {meta_p} / {pred_p}")
        rec = json.loads(meta_p.read_text(encoding="utf-8"))
        downstream_rows.append(rec)
        agg_by_key[rk] = load_event_predictions_gz(pred_p)
        thresholds_by_key[rk] = float(rec["threshold"])

    # Verify exact 84 completeness & candidate parity across loaded prediction files
    assert len(downstream_rows) == int(lp["expected_checkpoints"]), (
        f"Expected {lp['expected_checkpoints']} runs, found {len(downstream_rows)}"
    )
    ref_keys = sorted(next(iter(agg_by_key.values())).keys())
    for rk, ag in agg_by_key.items():
        if sorted(ag.keys()) != ref_keys:
            raise ValueError(f"Loaded candidate parity mismatch on {rk}!")

    # 1. Write downstream_results.csv (scalar columns)
    ds_cols = [
        "mode",
        "readout_tag",
        "pair_representation",
        "mlp_hidden_size",
        "condition",
        "seed",
        "best_epoch",
        "checkpoint_dir",
        "checkpoint_sha256",
        "predictions_path",
        "threshold",
        "e2e_f1",
        "e2e_ap",
        "e2e_precision",
        "e2e_recall",
        "e2e_f1_thr05",
        "cand_f1",
        "cand_ap",
        "cand_precision",
        "cand_recall",
        "tp",
        "fp",
        "fn",
        "tn",
        "total_gold",
        "reachable_gold",
        "unreachable_fn",
        "num_event_candidates",
        "cause_recall",
        "precond_recall",
        "within_sent_recall",
        "cross_sent_recall",
        "forward_order_recall",
        "backward_order_recall",
        "dist_near_0_15_recall",
        "dist_mid_16_60_recall",
        "dist_far_61_plus_recall",
        "dir_rank_acc",
        "reverse_fpr",
        "both_directions_pred_pos",
        "group0_fpr",
        "group1_fpr",
        "group2_fpr",
        "participant_matched_ap",
        "participant_matched_f1",
        "participant_matched_auroc",
        "infer_seconds",
    ]
    _write_csv(repo_root / outs["downstream_results_csv"], downstream_rows, fieldnames=ds_cols)

    # 2. Aggregate across seeds
    agg_rows = aggregate_downstream_across_seeds(downstream_rows)
    _write_csv(repo_root / outs["aggregate_results_csv"], agg_rows)

    # 3. Paired seed differences (all 8 comparisons: 4 primary + 4 secondary)
    primary_comps = [list(c) for c in ev_cfg["primary_comparisons"]]
    secondary_comps = [list(c) for c in ev_cfg["secondary_comparisons"]]
    all_comps = primary_comps + secondary_comps
    paired_rows = compute_paired_seed_differences(
        downstream_rows, comparisons=all_comps, seeds=lp["seeds"]
    )
    prim_set = {f"{b} - {a}" for b, a in primary_comps}
    for pr in paired_rows:
        pr["family"] = "primary" if pr["comparison"] in prim_set else "secondary"
    _write_csv(repo_root / outs["paired_seed_differences_csv"], paired_rows)

    # 4. Exact paired document-level bootstraps (per-seed & seed-averaged + Holm-Bonferroni)
    ho_gold = load_gold_event_pairs(repo_root / inputs["held_out_gold_event_pairs_jsonl"])
    ho_parsed = load_parsed_documents(repo_root / inputs["held_out_parsed_jsonl"])

    t_boot = time.perf_counter()
    print("[stage10] Running exact 2,000-resample paired document bootstraps across 84 checkpoints...", flush=True)
    bootstrap_rows = compute_all_paired_bootstraps_fast(
        agg_by_key=agg_by_key,
        thresholds_by_key=thresholds_by_key,
        gold_event_pairs=ho_gold,
        modes=lp["modes"],
        readouts=[r["tag"] for r in lp["readouts"]],
        seeds=lp["seeds"],
        primary_comparisons=primary_comps,
        secondary_comparisons=secondary_comps,
        num_resamples=int(ev_cfg["bootstrap_resamples"]),
        confidence_level=float(ev_cfg["confidence_level"]),
        bootstrap_seed=int(ev_cfg["bootstrap_seed"]),
        num_workers=int(ev_cfg.get("num_bootstrap_workers", 4)),
    )
    boot_sec = round(time.perf_counter() - t_boot, 3)
    print(f"[stage10] Bootstraps complete in {boot_sec:.2f}s ({len(bootstrap_rows)} rows).", flush=True)
    _write_csv(repo_root / outs["bootstrap_results_csv"], bootstrap_rows)

    # 5. Stratified results
    strat_rows = build_stratified_table(downstream_rows)
    _write_csv(repo_root / outs["stratified_results_csv"], strat_rows)

    # 6. Dev vs Held-Out comparison
    dev_agg = _read_csv(repo_root / inputs["stage9b_aggregate_csv"])
    dev_paired = _read_csv(repo_root / inputs["stage9b_paired_diffs_csv"])
    dev_boot = _read_csv(repo_root / inputs["stage9b_bootstrap_csv"])
    dev_vs_ho_rows = build_dev_vs_heldout_comparison(
        dev_agg_rows=dev_agg,
        ho_agg_rows=agg_rows,
        dev_paired_rows=dev_paired,
        ho_paired_rows=paired_rows,
        dev_boot_rows=dev_boot,
        ho_boot_rows=bootstrap_rows,
    )
    _write_csv(repo_root / outs["dev_vs_heldout_csv"], dev_vs_ho_rows)

    # 7. Shared errors & real-data qualitative examples (primary finetuned relational_h128)
    error_examples = compute_shared_errors_and_examples(
        agg_by_key=agg_by_key,
        thresholds_by_key=thresholds_by_key,
        gold_event_pairs=ho_gold,
        parsed_docs=ho_parsed,
        mode="finetuned",
        readout_tag="relational_h128",
        conditions=lp["conditions"],
        seeds=lp["seeds"],
        max_per_category=3,
    )
    (repo_root / outs["error_examples_json"]).write_text(
        json.dumps(error_examples, indent=2), encoding="utf-8"
    )

    # 8. Generate all 7 publication figures (PNG + PDF)
    mlm_rows = _read_csv(repo_root / inputs["stage9b_mlm_csv"])
    fig_manifest = generate_all_stage10_figures(
        downstream_rows=downstream_rows,
        agg_rows=agg_rows,
        paired_rows=paired_rows,
        bootstrap_rows=bootstrap_rows,
        strat_rows=strat_rows,
        dev_vs_ho_rows=dev_vs_ho_rows,
        mlm_rows=mlm_rows,
        figures_dir=repo_root / outs["figures_dir"],
    )

    # 9. Summary JSON
    ft_rel_agg = {
        r["condition"]: r
        for r in agg_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }
    ft_rel_boot_avg = {
        r["comparison"]: r
        for r in bootstrap_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128" and str(r["seed"]) == "seed_avg"
    }
    ft_rel_paired = {
        r["comparison"]: r
        for r in paired_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }

    # Readout gain & frozen-vs-finetuned summary across M0-M6
    agg_map = {(r["mode"], r["readout_tag"], r["condition"]): r for r in agg_rows}
    readout_gain_ft_f1 = float(
        np.mean(
            [
                float(agg_map[("finetuned", "relational_h128", c)]["e2e_f1_mean_pct"])
                - float(agg_map[("finetuned", "concat_h256", c)]["e2e_f1_mean_pct"])
                for c in lp["conditions"]
            ]
        )
    )
    readout_gain_ft_ap = float(
        np.mean(
            [
                float(agg_map[("finetuned", "relational_h128", c)]["e2e_ap_mean_pct"])
                - float(agg_map[("finetuned", "concat_h256", c)]["e2e_ap_mean_pct"])
                for c in lp["conditions"]
            ]
        )
    )
    ft_vs_frz_rel_f1 = float(
        np.mean(
            [
                float(agg_map[("finetuned", "relational_h128", c)]["e2e_f1_mean_pct"])
                - float(agg_map[("frozen", "relational_h128", c)]["e2e_f1_mean_pct"])
                for c in lp["conditions"]
            ]
        )
    )
    ft_vs_frz_rel_ap = float(
        np.mean(
            [
                float(agg_map[("finetuned", "relational_h128", c)]["e2e_ap_mean_pct"])
                - float(agg_map[("frozen", "relational_h128", c)]["e2e_ap_mean_pct"])
                for c in lp["conditions"]
            ]
        )
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "10",
        "split": "held_out_eval",
        "num_held_out_docs": len(ho_parsed),
        "num_gold_event_pairs": len(ho_gold),
        "num_event_candidates": len(ref_keys),
        "unreachable_gold_event_pairs": int(downstream_rows[0]["unreachable_fn"]),
        "total_checkpoints_evaluated": len(downstream_rows),
        "candidate_parity_verified": True,
        "bootstrap_seconds": boot_sec,
        "total_analyze_seconds": round(time.perf_counter() - t0, 3),
        "primary_setting": lp["primary_setting"],
        "primary_condition_means": {
            c: {
                "e2e_f1_mean_pct": ft_rel_agg[c]["e2e_f1_mean_pct"],
                "e2e_f1_std_pp": ft_rel_agg[c]["e2e_f1_std_pp"],
                "e2e_ap_mean_pct": ft_rel_agg[c]["e2e_ap_mean_pct"],
                "e2e_ap_std_pp": ft_rel_agg[c]["e2e_ap_std_pp"],
                "e2e_precision_mean_pct": ft_rel_agg[c]["e2e_precision_mean_pct"],
                "e2e_recall_mean_pct": ft_rel_agg[c]["e2e_recall_mean_pct"],
                "cand_f1_mean_pct": ft_rel_agg[c]["cand_f1_mean_pct"],
                "cand_ap_mean_pct": ft_rel_agg[c]["cand_ap_mean_pct"],
                "participant_matched_ap_mean_pct": ft_rel_agg[c]["participant_matched_ap_mean_pct"],
                "dir_rank_acc_mean_pct": ft_rel_agg[c]["dir_rank_acc_mean_pct"],
            }
            for c in lp["conditions"]
        },
        "primary_seed_avg_contrasts": {
            comp: {
                "family": ft_rel_boot_avg[comp]["family"],
                "f1_diff_pp": ft_rel_boot_avg[comp]["f1_diff_pp"],
                "f1_seed_std_pp": ft_rel_paired[comp]["f1_std_diff_pp"],
                "f1_seeds_favoring_b": ft_rel_paired[comp]["f1_seeds_favoring_b"],
                "f1_ci_low_pp": ft_rel_boot_avg[comp]["f1_ci_low_pp"],
                "f1_ci_high_pp": ft_rel_boot_avg[comp]["f1_ci_high_pp"],
                "f1_p_value": ft_rel_boot_avg[comp]["f1_p_value"],
                "f1_p_holm": ft_rel_boot_avg[comp]["f1_p_holm"],
                "ap_diff_pp": ft_rel_boot_avg[comp]["ap_diff_pp"],
                "ap_seed_std_pp": ft_rel_paired[comp]["ap_std_diff_pp"],
                "ap_seeds_favoring_b": ft_rel_paired[comp]["ap_seeds_favoring_b"],
                "ap_ci_low_pp": ft_rel_boot_avg[comp]["ap_ci_low_pp"],
                "ap_ci_high_pp": ft_rel_boot_avg[comp]["ap_ci_high_pp"],
                "ap_p_value": ft_rel_boot_avg[comp]["ap_p_value"],
                "ap_p_holm": ft_rel_boot_avg[comp]["ap_p_holm"],
            }
            for comp in [f"{b} - {a}" for b, a in all_comps]
        },
        "architecture_and_mode_summaries": {
            "mean_readout_gain_finetuned_f1_pp": round(readout_gain_ft_f1, 4),
            "mean_readout_gain_finetuned_ap_pp": round(readout_gain_ft_ap, 4),
            "mean_finetuned_minus_frozen_relational_f1_pp": round(ft_vs_frz_rel_f1, 4),
            "mean_finetuned_minus_frozen_relational_ap_pp": round(ft_vs_frz_rel_ap, 4),
        },
        "shared_error_summary": error_examples["shared_error_summary"],
        "figures": fig_manifest,
    }
    (repo_root / outs["summary_json"]).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 10 Locked Held-Out Evaluation Runner")
    parser.add_argument("--config", type=str, default="configs/stage10.yaml")
    parser.add_argument(
        "--phase",
        type=str,
        choices=["verify", "infer", "analyze", "all"],
        default="verify",
    )
    parser.add_argument(
        "--allow-held-out",
        action="store_true",
        help="Explicit safety guard required to read held_out_eval data or run inference/analysis.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    cfg_path = (REPO_ROOT / args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    outs = cfg["outputs"]
    exec_log_path = REPO_ROOT / outs["execution_log_json"]

    if args.phase in ("infer", "analyze", "all") and not args.allow_held_out:
        raise SystemExit(
            "ERROR: Refusing to access held_out_eval without --allow-held-out. "
            "Run --phase verify first, then explicitly pass --allow-held-out."
        )

    if args.phase in ("verify", "all"):
        print("[stage10] Phase VERIFY: checking splits, file hashes, 18 MLM & 84 downstream checkpoints...", flush=True)
        ver = verify_stage10_prerequisites(cfg, REPO_ROOT, verify_mlm_encoder_hashes=True)
        ver_path = REPO_ROOT / outs["checkpoint_verification_json"]
        ver_path.parent.mkdir(parents=True, exist_ok=True)
        ver_path.write_text(json.dumps(ver, indent=2), encoding="utf-8")
        _append_execution_log(
            exec_log_path,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "phase": "verify",
                "all_checks_passed": ver["all_checks_passed"],
                "elapsed_seconds": ver["elapsed_seconds"],
                "downstream_verified": ver["downstream_checkpoint_summary"]["verified_count"],
                "mlm_verified": ver["mlm_checkpoint_summary"]["verified_count"],
            },
        )
        print(
            f"[stage10] VERIFY {'PASSED' if ver['all_checks_passed'] else 'FAILED'} in {ver['elapsed_seconds']:.2f}s | "
            f"downstream={ver['downstream_checkpoint_summary']['verified_count']}/84 | "
            f"mlm={ver['mlm_checkpoint_summary']['verified_count']}/18 | "
            f"remapped={ver['downstream_checkpoint_summary']['remapped_remote_encoder_paths']}",
            flush=True,
        )
        if not ver["all_checks_passed"]:
            raise SystemExit("ERROR: Pre-access verification failed! Inspect checkpoint_verification.json.")

    if args.phase in ("infer", "all"):
        device = torch.device(args.device)
        print(f"[stage10] Phase INFER on device={device} (84 locked checkpoints)...", flush=True)
        inf_res = run_locked_heldout_inference(cfg, REPO_ROOT, device=device, allow_held_out=args.allow_held_out)
        _append_execution_log(
            exec_log_path,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "phase": "infer",
                "device": str(device),
                "total_checkpoints": inf_res["total_checkpoints"],
                "completed_new": inf_res["completed_new"],
                "skipped_cached": inf_res["skipped_cached"],
                "num_event_candidates": inf_res["num_event_candidates"],
                "deterministic_repeat_check": inf_res["deterministic_repeat_check"],
                "elapsed_seconds": inf_res["elapsed_seconds"],
            },
        )
        print(
            f"[stage10] INFER complete in {inf_res['elapsed_seconds']:.2f}s "
            f"(new={inf_res['completed_new']}, cached={inf_res['skipped_cached']}, "
            f"det_check={inf_res['deterministic_repeat_check']})",
            flush=True,
        )

    if args.phase in ("analyze", "all"):
        print("[stage10] Phase ANALYZE: computing tables, bootstraps, error examples, and 7 figures...", flush=True)
        summary = run_analyze_phase(cfg, REPO_ROOT)
        _append_execution_log(
            exec_log_path,
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "phase": "analyze",
                "bootstrap_seconds": summary["bootstrap_seconds"],
                "total_analyze_seconds": summary["total_analyze_seconds"],
                "figures_generated": len(summary["figures"]),
            },
        )
        print(
            f"[stage10] ANALYZE complete in {summary['total_analyze_seconds']:.2f}s | "
            f"figures={len(summary['figures'])}",
            flush=True,
        )


if __name__ == "__main__":
    main()
