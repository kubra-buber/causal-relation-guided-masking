"""Standalone Stage 8A analysis, paired effect sizes, readout interactions, diagnostics, and 7 figures."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_parsed_documents
from src.downstream_dataset import load_gold_event_pairs
from src.downstream_trainer import load_predictions_jsonl
from src.relational_readout import count_pair_head_parameters
from src.stage6_analysis import paired_bootstrap_f1_and_ap
from src.stage8a_analysis import (
    compute_pair_prediction_agreement,
    compute_readout_gain_and_interactions,
    evaluate_predictions_full_diagnostics,
    summarize_paired_differences_across_draws,
)
from src.stage8a_plotting import (
    plot_fig1_f1_vs_supervision,
    plot_fig2_ap_vs_supervision,
    plot_fig3_paired_effects_supervision,
    plot_fig4_relational_readout_comparison,
    plot_fig5_readout_gain_vs_interaction,
    plot_fig6_participant_matched_edge_stage8a,
    plot_fig7_subset_draw_variability,
)


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_stage8a_analysis(config_path: Path) -> Dict:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    figures_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    raw_path = report_dir / "raw_run_records.json"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}; run scripts/run_stage8a.py first.")
    raw_rec = json.loads(raw_path.read_text(encoding="utf-8"))

    ds_dir = REPO_ROOT / inp["downstream_dir"]
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_parsed = load_parsed_documents(REPO_ROOT / inp["internal_dev_parsed_jsonl"])
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in dev_gold}
    conds = list(cfg["conditions"]["order"])

    # Cache loaded predictions to avoid reloading the same JSONL repeatedly
    pred_cache: Dict[str, List] = {}

    def _get_preds(rel_path: str) -> List:
        if rel_path not in pred_cache:
            pred_cache[rel_path] = load_predictions_jsonl(REPO_ROOT / rel_path)
        return pred_cache[rel_path]

    # =========================================================================
    # 1. Experiment A — Reduced Downstream Supervision (10%, 25%, 100%)
    # =========================================================================
    sup_rows: List[Dict] = []
    strat_rows: List[Dict] = []

    for run in raw_rec["experiment_a_runs"]:
        preds = _get_preds(run["predictions_path"])
        diag = evaluate_predictions_full_diagnostics(preds, dev_gold, dev_parsed)
        row = {
            "protocol": run["protocol"],
            "mode": run["mode"],
            "fraction_pct": int(run["fraction_pct"]),
            "draw_id": int(run["draw_id"]),
            "condition": run["condition"],
            "num_docs": int(run["num_docs"]),
            "num_windows": int(run["num_windows"]),
            "num_train_pairs": int(run["num_train_pairs"]),
            "best_epoch": int(run["best_epoch"]),
            "epochs_run": int(run["epochs_run"]),
            "optimizer_steps_total": int(run["optimizer_steps_total"]),
            "optimizer_steps_at_best": int(run["optimizer_steps_at_best"]),
            "train_seconds": round(float(run["train_seconds"]), 3),
            "threshold": diag["threshold"],
            "e2e_f1": round(diag["e2e_f1"], 6),
            "e2e_ap": round(diag["e2e_ap"], 6),
            "e2e_precision": round(diag["e2e_precision"], 6),
            "e2e_recall": round(diag["e2e_recall"], 6),
            "e2e_f1_thr05": round(diag["e2e_f1_thr05"], 6),
            "cand_f1": round(diag["cand_f1"], 6),
            "cand_ap": round(diag["cand_ap"], 6),
            "tp": diag["tp"],
            "fp": diag["fp"],
            "fn": diag["fn"],
            "unreachable_fn": diag["unreachable_fn"],
            "participant_matched_ap": round(diag["participant_matched_ap"], 6),
            "participant_matched_f1": round(diag["participant_matched_f1"], 6),
            "participant_matched_auroc": round(diag["participant_matched_auroc"], 6),
            "dir_rank_acc": round(diag["dir_rank_acc"], 6),
            "reverse_fpr": round(diag["reverse_fpr"], 6),
            "group0_fpr": round(diag["group0_fpr"], 6),
            "group1_fpr": round(diag["group1_fpr"], 6),
            "group2_fpr": round(diag["group2_fpr"], 6),
            "cause_recall": round(diag["cause_recall"], 6),
            "precond_recall": round(diag["precond_recall"], 6),
            "within_sent_recall": round(diag["within_sent_recall"], 6),
            "cross_sent_recall": round(diag["cross_sent_recall"], 6),
            "forward_order_recall": round(diag["forward_order_recall"], 6),
            "backward_order_recall": round(diag["backward_order_recall"], 6),
            "predictions_path": run["predictions_path"],
        }
        sup_rows.append(row)

    _write_csv(report_dir / "supervision_results.csv", sup_rows)

    # Compact Experiment A summary table (mean ± std across draws per fraction)
    exp_a_summary_table: Dict[str, List[Dict]] = {"frozen": [], "finetuned": []}
    for mode in ("frozen", "finetuned"):
        for c in conds:
            entry: Dict[str, object] = {"condition": c, "mode": mode}
            for fr in (10, 25, 100):
                sub = [
                    r for r in sup_rows
                    if r["mode"] == mode and r["condition"] == c and int(r["fraction_pct"]) == fr and r["protocol"] == "primary"
                ]
                f1s = [r["e2e_f1"] * 100.0 for r in sub]
                aps = [r["e2e_ap"] * 100.0 for r in sub]
                entry[f"f1_{fr}pct_mean"] = round(float(np.mean(f1s)), 4)
                entry[f"f1_{fr}pct_std"] = round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else 0.0
                entry[f"ap_{fr}pct_mean"] = round(float(np.mean(aps)), 4)
                entry[f"ap_{fr}pct_std"] = round(float(np.std(aps, ddof=1)), 4) if len(aps) > 1 else 0.0
            exp_a_summary_table[mode].append(entry)

    # Paired differences across draws for Experiment A
    paired_effect_rows: List[Dict] = []
    for mode in ("frozen", "finetuned"):
        for fr in (10, 25, 100):
            paired_effect_rows.extend(
                summarize_paired_differences_across_draws(sup_rows, mode=mode, fraction_pct=fr)
            )

    # Matched-update sensitivity paired differences (10% Draw 0)
    sens_by_c = {
        r["condition"]: r
        for r in sup_rows
        if r["protocol"] == "matched_update_sensitivity" and r["mode"] == "finetuned"
    }
    for mb, ma in (("M3", "M2"), ("M3", "M4")):
        if mb in sens_by_c and ma in sens_by_c:
            paired_effect_rows.append(
                {
                    "experiment": "exp_a_matched_update_sensitivity_10pct_draw0",
                    "mode": "finetuned",
                    "fraction_pct": 10,
                    "comparison": f"{mb} - {ma}",
                    "model_b": mb,
                    "model_a": ma,
                    "num_draws": 1,
                    "f1_diff_mean_pp": round((sens_by_c[mb]["e2e_f1"] - sens_by_c[ma]["e2e_f1"]) * 100.0, 4),
                    "f1_diff_std_pp": 0.0,
                    "f1_diff_min_pp": round((sens_by_c[mb]["e2e_f1"] - sens_by_c[ma]["e2e_f1"]) * 100.0, 4),
                    "f1_diff_max_pp": round((sens_by_c[mb]["e2e_f1"] - sens_by_c[ma]["e2e_f1"]) * 100.0, 4),
                    "ap_diff_mean_pp": round((sens_by_c[mb]["e2e_ap"] - sens_by_c[ma]["e2e_ap"]) * 100.0, 4),
                    "ap_diff_std_pp": 0.0,
                    "ap_diff_min_pp": round((sens_by_c[mb]["e2e_ap"] - sens_by_c[ma]["e2e_ap"]) * 100.0, 4),
                    "ap_diff_max_pp": round((sens_by_c[mb]["e2e_ap"] - sens_by_c[ma]["e2e_ap"]) * 100.0, 4),
                    "pm_ap_diff_mean_pp": round((sens_by_c[mb]["participant_matched_ap"] - sens_by_c[ma]["participant_matched_ap"]) * 100.0, 4),
                    "pm_ap_diff_std_pp": 0.0,
                }
            )

    # =========================================================================
    # 2. Experiment B — Relational Classifier Ablation (100% Data)
    # =========================================================================
    rel_rows: List[Dict] = []
    for run in raw_rec["experiment_b_runs"]:
        preds = _get_preds(run["predictions_path"])
        diag = evaluate_predictions_full_diagnostics(preds, dev_gold, dev_parsed)
        pinfo = count_pair_head_parameters(768, int(run["mlp_hidden_size"]), run["pair_representation"])
        rel_rows.append(
            {
                "mode": run["mode"],
                "readout_tag": run["readout_tag"],
                "pair_representation": run["pair_representation"],
                "mlp_hidden_size": int(run["mlp_hidden_size"]),
                "pair_head_params": pinfo["total_pair_head_params"],
                "condition": run["condition"],
                "best_epoch": int(run["best_epoch"]),
                "epochs_run": int(run["epochs_run"]),
                "optimizer_steps_total": int(run["optimizer_steps_total"]),
                "train_seconds": round(float(run["train_seconds"]), 3),
                "threshold": diag["threshold"],
                "e2e_f1": round(diag["e2e_f1"], 6),
                "e2e_ap": round(diag["e2e_ap"], 6),
                "e2e_precision": round(diag["e2e_precision"], 6),
                "e2e_recall": round(diag["e2e_recall"], 6),
                "e2e_f1_thr05": round(diag["e2e_f1_thr05"], 6),
                "cand_f1": round(diag["cand_f1"], 6),
                "cand_ap": round(diag["cand_ap"], 6),
                "tp": diag["tp"],
                "fp": diag["fp"],
                "fn": diag["fn"],
                "unreachable_fn": diag["unreachable_fn"],
                "participant_matched_ap": round(diag["participant_matched_ap"], 6),
                "participant_matched_f1": round(diag["participant_matched_f1"], 6),
                "participant_matched_auroc": round(diag["participant_matched_auroc"], 6),
                "dir_rank_acc": round(diag["dir_rank_acc"], 6),
                "reverse_fpr": round(diag["reverse_fpr"], 6),
                "group0_fpr": round(diag["group0_fpr"], 6),
                "group1_fpr": round(diag["group1_fpr"], 6),
                "group2_fpr": round(diag["group2_fpr"], 6),
                "cause_recall": round(diag["cause_recall"], 6),
                "precond_recall": round(diag["precond_recall"], 6),
                "within_sent_recall": round(diag["within_sent_recall"], 6),
                "cross_sent_recall": round(diag["cross_sent_recall"], 6),
                "forward_order_recall": round(diag["forward_order_recall"], 6),
                "backward_order_recall": round(diag["backward_order_recall"], 6),
                "predictions_path": run["predictions_path"],
            }
        )

    _write_csv(report_dir / "relational_readout_results.csv", rel_rows)

    # Readout gain & interaction table (both primary H=128 and capacity diag H=256)
    interaction_rows: List[Dict] = []
    boot_rel_results: List[Dict] = []
    n_boot = int(cfg["bootstrap"]["num_resamples"])
    b_seed = int(cfg["bootstrap"]["seed"])

    for mode in ("frozen", "finetuned"):
        orig_map = {
            r["condition"]: r
            for r in rel_rows
            if r["mode"] == mode and r["readout_tag"] == "concat_h256"
        }
        for rtag in ("relational_h128", "relational_h256"):
            rel_map = {
                r["condition"]: r
                for r in rel_rows
                if r["mode"] == mode and r["readout_tag"] == rtag
            }
            if not rel_map:
                continue
            pc_rows, inter = compute_readout_gain_and_interactions(orig_map, rel_map, conditions=conds)
            for pcr in pc_rows:
                c = pcr["condition"]
                # Paired bootstrap for Relational - Original within each condition
                boot_ro = paired_bootstrap_f1_and_ap(
                    _get_preds(orig_map[c]["predictions_path"]),
                    _get_preds(rel_map[c]["predictions_path"]),
                    dev_gold,
                    threshold_a=orig_map[c]["threshold"],
                    threshold_b=rel_map[c]["threshold"],
                    num_resamples=n_boot,
                    seed=b_seed,
                )
                interaction_rows.append(
                    {
                        "row_type": "per_condition",
                        "mode": mode,
                        "readout_tag": rtag,
                        "condition": c,
                        "comparison": f"{rtag} - concat_h256",
                        **pcr,
                        "f1_ci_low_pp": boot_ro["f1_ci_low_pp"],
                        "f1_ci_high_pp": boot_ro["f1_ci_high_pp"],
                        "f1_p_value": round(boot_ro["f1_p_value_two_sided"], 4),
                        "ap_ci_low_pp": boot_ro["ap_ci_low_pp"],
                        "ap_ci_high_pp": boot_ro["ap_ci_high_pp"],
                        "ap_p_value": round(boot_ro["ap_p_value_two_sided"], 4),
                    }
                )
            for ikey, label in [
                ("interaction_M2", "M3_gain - M2_gain"),
                ("interaction_M4", "M3_gain - M4_gain"),
            ]:
                if f"{ikey}_f1_pp" in inter:
                    interaction_rows.append(
                        {
                            "row_type": "interaction",
                            "mode": mode,
                            "readout_tag": rtag,
                            "condition": "M3",
                            "comparison": ikey,
                            "original_f1": None,
                            "relational_f1": None,
                            "delta_f1": round(inter[f"{ikey}_f1_pp"] / 100.0, 6),
                            "delta_f1_pp": inter[f"{ikey}_f1_pp"],
                            "original_ap": None,
                            "relational_ap": None,
                            "delta_ap": round(inter[f"{ikey}_ap_pp"] / 100.0, 6),
                            "delta_ap_pp": inter[f"{ikey}_ap_pp"],
                            "f1_ci_low_pp": None,
                            "f1_ci_high_pp": None,
                            "f1_p_value": None,
                            "ap_ci_low_pp": None,
                            "ap_ci_high_pp": None,
                            "ap_p_value": None,
                        }
                    )

            # Paired M3 vs M2 and M3 vs M4 bootstrap inside relational readout
            for mb, ma in (("M3", "M2"), ("M3", "M4"), ("M2", "M1"), ("M1", "M0")):
                if mb in rel_map and ma in rel_map:
                    boot = paired_bootstrap_f1_and_ap(
                        _get_preds(rel_map[ma]["predictions_path"]),
                        _get_preds(rel_map[mb]["predictions_path"]),
                        dev_gold,
                        threshold_a=rel_map[ma]["threshold"],
                        threshold_b=rel_map[mb]["threshold"],
                        num_resamples=n_boot,
                        seed=b_seed,
                    )
                    boot_rel_results.append(
                        {"mode": mode, "readout_tag": rtag, "comparison": f"{mb} - {ma}", **boot}
                    )
                    paired_effect_rows.append(
                        {
                            "experiment": f"exp_b_{rtag}",
                            "mode": mode,
                            "fraction_pct": 100,
                            "comparison": f"{mb} - {ma}",
                            "model_b": mb,
                            "model_a": ma,
                            "num_draws": 1,
                            "f1_diff_mean_pp": boot["f1_diff_pp"],
                            "f1_diff_std_pp": 0.0,
                            "f1_diff_min_pp": boot["f1_ci_low_pp"],
                            "f1_diff_max_pp": boot["f1_ci_high_pp"],
                            "ap_diff_mean_pp": boot["ap_diff_pp"],
                            "ap_diff_std_pp": 0.0,
                            "ap_diff_min_pp": boot["ap_ci_low_pp"],
                            "ap_diff_max_pp": boot["ap_ci_high_pp"],
                            "pm_ap_diff_mean_pp": round(
                                (rel_map[mb]["participant_matched_ap"] - rel_map[ma]["participant_matched_ap"]) * 100.0, 4
                            ),
                            "pm_ap_diff_std_pp": 0.0,
                        }
                    )

    _write_csv(report_dir / "readout_interactions.csv", interaction_rows)
    _write_csv(report_dir / "paired_effect_sizes.csv", paired_effect_rows)

    # =========================================================================
    # 3. Stratified & Prediction Agreement Diagnostics on Most Informative Settings
    # =========================================================================
    # Include: 10% FT (draw-mean), 25% FT (draw-mean), 100% FT concat, 100% FT relational_h128, 100% Frozen relational_h128
    for mode, tag_label, src_rows in [
        ("finetuned", "10pct_concat_draw_mean", [r for r in sup_rows if r["mode"] == "finetuned" and int(r["fraction_pct"]) == 10 and r["protocol"] == "primary"]),
        ("finetuned", "25pct_concat_draw_mean", [r for r in sup_rows if r["mode"] == "finetuned" and int(r["fraction_pct"]) == 25 and r["protocol"] == "primary"]),
        ("finetuned", "100pct_concat_h256", [r for r in rel_rows if r["mode"] == "finetuned" and r["readout_tag"] == "concat_h256"]),
        ("finetuned", "100pct_relational_h128", [r for r in rel_rows if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"]),
        ("frozen", "100pct_relational_h128", [r for r in rel_rows if r["mode"] == "frozen" and r["readout_tag"] == "relational_h128"]),
    ]:
        for c in conds:
            sub = [r for r in src_rows if r["condition"] == c]
            if not sub:
                continue
            metric_keys = [
                "e2e_f1", "e2e_ap", "cause_recall", "precond_recall",
                "within_sent_recall", "cross_sent_recall",
                "forward_order_recall", "backward_order_recall",
                "dir_rank_acc", "reverse_fpr",
                "group0_fpr", "group1_fpr", "group2_fpr",
                "participant_matched_ap", "participant_matched_f1", "participant_matched_auroc",
            ]
            srow = {"setting": tag_label, "mode": mode, "condition": c, "n_runs": len(sub)}
            for mk in metric_keys:
                srow[mk] = round(float(np.mean([r[mk] for r in sub])), 6)
            strat_rows.append(srow)
    _write_csv(report_dir / "stratified_results.csv", strat_rows)

    # Prediction agreement for key settings (10% Draw 0 FT, 100% FT relational_h128, 100% Frozen relational_h128)
    agreement_summary: Dict[str, Dict] = {}
    for s_label, r_map in [
        (
            "exp_a_10pct_draw0_finetuned",
            {r["condition"]: r for r in sup_rows if r["mode"] == "finetuned" and int(r["fraction_pct"]) == 10 and int(r["draw_id"]) == 0 and r["protocol"] == "primary"},
        ),
        (
            "exp_b_relational_h128_finetuned",
            {r["condition"]: r for r in rel_rows if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"},
        ),
        (
            "exp_b_relational_h128_frozen",
            {r["condition"]: r for r in rel_rows if r["mode"] == "frozen" and r["readout_tag"] == "relational_h128"},
        ),
    ]:
        agreement_summary[s_label] = {}
        for mb, ma in (("M3", "M2"), ("M3", "M4"), ("M2", "M4")):
            if mb in r_map and ma in r_map:
                agreement_summary[s_label][f"{mb}_vs_{ma}"] = compute_pair_prediction_agreement(
                    _get_preds(r_map[ma]["predictions_path"]),
                    _get_preds(r_map[mb]["predictions_path"]),
                    thr_a=r_map[ma]["threshold"],
                    thr_b=r_map[mb]["threshold"],
                    gold_keys=gold_keys,
                )

    # =========================================================================
    # 4. Generate all 7 publication-ready PNG + PDF figures
    # =========================================================================
    figures = {
        "fig1_f1_vs_supervision": plot_fig1_f1_vs_supervision(sup_rows, figures_dir),
        "fig2_ap_vs_supervision": plot_fig2_ap_vs_supervision(sup_rows, figures_dir),
        "fig3_paired_effects_supervision": plot_fig3_paired_effects_supervision(sup_rows, figures_dir),
        "fig4_relational_readout_comparison": plot_fig4_relational_readout_comparison(rel_rows, figures_dir),
        "fig5_readout_gain_vs_interaction": plot_fig5_readout_gain_vs_interaction(interaction_rows, figures_dir),
        "fig6_participant_matched_edge_stage8a": plot_fig6_participant_matched_edge_stage8a(sup_rows, rel_rows, figures_dir),
        "fig7_subset_draw_variability": plot_fig7_subset_draw_variability(sup_rows, figures_dir),
    }

    # =========================================================================
    # 5. Master summary.json
    # =========================================================================
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "8A",
        "held_out_eval_accessed": False,
        "seed": int(cfg["experiment_a"]["seed"]),
        "pair_head_parameter_counts": {
            "concat_h256": count_pair_head_parameters(768, 256, "concat"),
            "relational_h128": count_pair_head_parameters(768, 128, "relational"),
            "relational_h256": count_pair_head_parameters(768, 256, "relational"),
        },
        "experiment_a_summary_table": exp_a_summary_table,
        "experiment_a_matched_update_sensitivity": [
            r for r in sup_rows if r["protocol"] == "matched_update_sensitivity"
        ],
        "paired_effect_sizes": paired_effect_rows,
        "experiment_b_results": rel_rows,
        "experiment_b_readout_interactions": interaction_rows,
        "experiment_b_paired_bootstraps": boot_rel_results,
        "prediction_agreement_summary": agreement_summary,
        "figures": figures,
        "analysis_seconds": round(time.perf_counter() - t0, 2),
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[analyze_stage8a] Complete in {summary['analysis_seconds']}s! Generated 7 PNG+PDF figures and all CSV/JSON artifacts.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Stage 8A results and generate figures.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage8a.yaml")
    args = parser.parse_args()
    run_stage8a_analysis(args.config)


if __name__ == "__main__":
    main()
