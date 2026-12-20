"""Standalone Stage 6 comparative analysis, bootstrap CIs, diagnostics, and figure generator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_parsed_documents
from src.downstream_dataset import load_gold_event_pairs
from src.downstream_trainer import load_predictions_jsonl
from src.evaluation import (
    evaluate_event_level_predictions,
    evaluate_mention_level_predictions,
    select_best_threshold_on_dev,
)
from src.stage6_analysis import (
    compute_directional_discrimination,
    compute_overlapping_and_waterfall_fn_analysis,
    compute_participant_group_fpr_and_matched_edge_metrics,
    extract_qualitative_paired_examples,
    find_threshold_matching_target_metric,
    paired_bootstrap_f1_and_ap,
    save_event_pair_predictions_jsonl,
    validate_and_align_event_predictions,
)
from src.stage6_plotting import (
    plot_fig1_main_f1_comparison,
    plot_fig2_ap_comparison,
    plot_fig3_paired_effect_sizes,
    plot_fig4_pr_curves_finetuned,
    plot_fig5_training_convergence,
    plot_fig6_stratified_recall,
    plot_fig7_participant_group_fpr,
    plot_fig8_directional_discrimination,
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


def run_stage6_analysis(config_path: Path) -> Dict:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    figures_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    run_records_path = report_dir / "raw_run_records.json"
    if not run_records_path.exists():
        raise FileNotFoundError(
            f"Missing {run_records_path}; run scripts/run_stage6.py first."
        )
    run_records = json.loads(run_records_path.read_text(encoding="utf-8"))

    conds: List[str] = list(cfg["conditions"]["order"])
    seed = int(cfg["experiment"]["seed"])
    agg_mode = str(cfg["experiment"]["aggregation"])
    def_thr = float(cfg["experiment"]["default_threshold"])

    ds_dir = REPO_ROOT / cfg["inputs"]["downstream_dir"]
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_parsed = load_parsed_documents(REPO_ROOT / cfg["inputs"]["internal_dev_parsed_jsonl"])
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in dev_gold}

    stage4_summary = json.loads(
        (REPO_ROOT / cfg["inputs"]["stage4_summary_json"]).read_text(encoding="utf-8")
    )
    logreg_row = next(
        r for r in stage4_summary["baseline_comparison_table"] if r["model_id"] == "logreg_dist_ord_dev_thr"
    )
    logreg_f1 = float(logreg_row["e2e_f1"])
    logreg_ap = float(logreg_row["e2e_pr_auc_ap"])

    # Load mention-level predictions & validate exact candidate alignment across M0-M4
    mention_preds: Dict[str, Dict[str, List]] = {"frozen": {}, "finetuned": {}}
    agg_preds: Dict[str, Dict[str, Dict]] = {}
    eval_default: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}
    eval_tuned: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}
    dev_thresholds: Dict[str, Dict[str, float]] = {"frozen": {}, "finetuned": {}}
    mention_eval_tuned: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}

    for mode in ("frozen", "finetuned"):
        for c in conds:
            ppath = REPO_ROOT / run_records["runs"][mode][c]["predictions_path"]
            mention_preds[mode][c] = load_predictions_jsonl(ppath)
        agg_mode_dict, ref_keys = validate_and_align_event_predictions(
            mention_preds[mode], aggregation=agg_mode
        )
        agg_preds[mode] = agg_mode_dict
        print(f"[analyze_stage6] Aligned {mode} predictions across M0-M4: {len(ref_keys):,} identical candidate event pairs.")

        for c in conds:
            mp = mention_preds[mode][c]
            thr_sel = select_best_threshold_on_dev(
                mp, dev_gold, split_name="internal_dev", aggregation=agg_mode
            )
            thr = float(thr_sel["best_threshold"])
            dev_thresholds[mode][c] = thr
            eval_default[mode][c] = evaluate_event_level_predictions(
                mp, dev_gold, threshold=def_thr, aggregation=agg_mode
            )
            eval_tuned[mode][c] = evaluate_event_level_predictions(
                mp, dev_gold, threshold=thr, aggregation=agg_mode
            )
            mention_eval_tuned[mode][c] = evaluate_mention_level_predictions(mp, threshold=thr)

            # Save machine-readable document-level event-pair predictions for Stage 7
            ev_pred_path = report_dir / "event_predictions" / f"event_preds_{c}_{mode}_seed{seed}_dev.jsonl"
            save_event_pair_predictions_jsonl(
                agg_preds[mode][c], gold_keys, threshold_dev=thr, path=ev_pred_path, default_threshold=def_thr
            )

    # 1. Baseline comparison CSV (M0-M4 x {frozen, finetuned} x {default 0.50, dev_tuned})
    baseline_rows: List[Dict] = []
    for mode in ("frozen", "finetuned"):
        for c in conds:
            r_meta = run_records["runs"][mode][c]
            for thr_type, ev_d in (("default_0.50", eval_default[mode][c]), ("dev_tuned", eval_tuned[mode][c])):
                e2e = ev_d["end_to_end"]
                cr = ev_d["candidate_restricted"]
                baseline_rows.append(
                    {
                        "condition": c,
                        "mode": mode,
                        "seed": seed,
                        "split": "internal_dev",
                        "aggregation": agg_mode,
                        "threshold_type": thr_type,
                        "threshold": ev_d["threshold"],
                        "best_epoch": r_meta["best_epoch"],
                        "epochs_run": r_meta["epochs_run"],
                        "e2e_precision": round(e2e["precision"], 6),
                        "e2e_recall": round(e2e["recall"], 6),
                        "e2e_f1": round(e2e["f1"], 6),
                        "e2e_macro_f1": round(e2e["macro_f1"], 6),
                        "e2e_pr_auc_ap": round(e2e["pr_auc_ap"], 6),
                        "e2e_tp": e2e["tp"],
                        "e2e_fp": e2e["fp"],
                        "e2e_fn": e2e["fn"],
                        "e2e_tn": e2e["tn"],
                        "unreachable_fn": e2e["unreachable_gold_positives_fn"],
                        "cand_precision": round(cr["precision"], 6),
                        "cand_recall": round(cr["recall"], 6),
                        "cand_f1": round(cr["f1"], 6),
                        "cand_pr_auc_ap": round(cr["pr_auc_ap"], 6),
                        "mention_f1_dev_thr": round(mention_eval_tuned[mode][c]["f1"], 6),
                        "mention_ap": round(mention_eval_tuned[mode][c]["pr_auc_ap"], 6),
                        "train_seconds": r_meta["total_train_seconds"],
                    }
                )
    _write_csv(report_dir / "baseline_comparison.csv", baseline_rows)

    # 2. Paired effect sizes & exploratory 2,000-resample document-level bootstrap CIs (F1 & AP)
    comp_pairs = cfg["comparisons"]["pairs"]
    n_boot = int(cfg["bootstrap"]["num_resamples"])
    boot_seed = int(cfg["bootstrap"]["seed"])
    conf_lvl = float(cfg["bootstrap"]["confidence_level"])

    effect_rows: List[Dict] = []
    bootstrap_rows: List[Dict] = []

    for mode in ("frozen", "finetuned"):
        for model_b, model_a in comp_pairs:
            comp_label = f"{model_b} - {model_a}"
            ev_a = eval_tuned[mode][model_a]["end_to_end"]
            ev_b = eval_tuned[mode][model_b]["end_to_end"]
            ev_a05 = eval_default[mode][model_a]["end_to_end"]
            ev_b05 = eval_default[mode][model_b]["end_to_end"]

            boot = paired_bootstrap_f1_and_ap(
                preds_model_a=mention_preds[mode][model_a],
                preds_model_b=mention_preds[mode][model_b],
                gold_event_pairs=dev_gold,
                threshold_a=dev_thresholds[mode][model_a],
                threshold_b=dev_thresholds[mode][model_b],
                aggregation=agg_mode,
                num_resamples=n_boot,
                confidence_level=conf_lvl,
                seed=boot_seed,
            )
            rel_f1 = (ev_b["f1"] - ev_a["f1"]) / ev_a["f1"] * 100.0 if ev_a["f1"] > 0 else 0.0
            rel_ap = (ev_b["pr_auc_ap"] - ev_a["pr_auc_ap"]) / ev_a["pr_auc_ap"] * 100.0 if ev_a["pr_auc_ap"] > 0 else 0.0

            effect_rows.append(
                {
                    "mode": mode,
                    "comparison": comp_label,
                    "model_b": model_b,
                    "model_a": model_a,
                    "f1_b_pct": round(ev_b["f1"] * 100.0, 4),
                    "f1_a_pct": round(ev_a["f1"] * 100.0, 4),
                    "f1_diff_pp": round((ev_b["f1"] - ev_a["f1"]) * 100.0, 4),
                    "f1_rel_change_pct": round(rel_f1, 2),
                    "prec_diff_pp": round((ev_b["precision"] - ev_a["precision"]) * 100.0, 4),
                    "rec_diff_pp": round((ev_b["recall"] - ev_a["recall"]) * 100.0, 4),
                    "ap_b_pct": round(ev_b["pr_auc_ap"] * 100.0, 4),
                    "ap_a_pct": round(ev_a["pr_auc_ap"] * 100.0, 4),
                    "ap_diff_pp": round((ev_b["pr_auc_ap"] - ev_a["pr_auc_ap"]) * 100.0, 4),
                    "ap_rel_change_pct": round(rel_ap, 2),
                    "f1_thr05_diff_pp": round((ev_b05["f1"] - ev_a05["f1"]) * 100.0, 4),
                    "thr_b": dev_thresholds[mode][model_b],
                    "thr_a": dev_thresholds[mode][model_a],
                    "best_epoch_b": run_records["runs"][mode][model_b]["best_epoch"],
                    "best_epoch_a": run_records["runs"][mode][model_a]["best_epoch"],
                }
            )
            bootstrap_rows.append(
                {
                    "mode": mode,
                    "comparison": comp_label,
                    "model_b": model_b,
                    "model_a": model_a,
                    **boot,
                }
            )
            print(
                f"  [boot:{mode:9s}] {comp_label}: "
                f"ΔF1={boot['f1_diff_pp']:+.2f}pp [{boot['f1_ci_low_pp']:+.2f}, {boot['f1_ci_high_pp']:+.2f}] | "
                f"ΔAP={boot['ap_diff_pp']:+.2f}pp [{boot['ap_ci_low_pp']:+.2f}, {boot['ap_ci_high_pp']:+.2f}]"
            )

    _write_csv(report_dir / "paired_effect_sizes.csv", effect_rows)
    _write_csv(report_dir / "bootstrap_intervals.csv", bootstrap_rows)

    # 3. Training history CSV + common-epoch diagnostic comparison
    hist_rows: List[Dict] = []
    finetuned_hist_by_cond: Dict[str, List[Dict]] = {}
    common_epoch_diag: Dict[str, Dict] = {}
    for mode in ("frozen", "finetuned"):
        min_ep = min(len(run_records["runs"][mode][c]["history"]) for c in conds)
        common_epoch_diag[mode] = {"max_common_epoch": min_ep, "by_epoch": {}}
        for c in conds:
            hist = run_records["runs"][mode][c]["history"]
            if mode == "finetuned":
                finetuned_hist_by_cond[c] = hist
            for h in hist:
                hist_rows.append({"condition": c, "mode": mode, **h})
        for ep_i in range(1, min_ep + 1):
            common_epoch_diag[mode]["by_epoch"][str(ep_i)] = {
                c: {
                    "dev_e2e_f1_tuned": round(run_records["runs"][mode][c]["history"][ep_i - 1]["dev_e2e_f1_tuned"], 6),
                    "dev_e2e_ap": round(run_records["runs"][mode][c]["history"][ep_i - 1]["dev_e2e_ap"], 6),
                }
                for c in conds
            }
    _write_csv(report_dir / "training_history.csv", hist_rows)

    # 4. Stratified evaluation (overlapping strata + matched-precision/recall diagnostic)
    strat_rows: List[Dict] = []
    fn_analysis: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}
    ft_strat_for_plot: Dict[str, Dict[str, float]] = {}

    # Also compute matched-precision and matched-recall thresholds for fine-tuned models relative to M0
    m0_ft_prec = eval_tuned["finetuned"]["M0"]["end_to_end"]["precision"]
    m0_ft_rec = eval_tuned["finetuned"]["M0"]["end_to_end"]["recall"]
    matched_operating_point: Dict[str, Dict] = {}

    for mode in ("frozen", "finetuned"):
        for c in conds:
            ev_t = eval_tuned[mode][c]
            fn_a = compute_overlapping_and_waterfall_fn_analysis(
                agg_preds[mode][c], dev_gold, dev_parsed, threshold=dev_thresholds[mode][c]
            )
            fn_analysis[mode][c] = fn_a
            # Combine Stage 3 distance/relation strata + overlapping forward/backward order
            combined_map: Dict[str, float] = {}
            for sname, svals in ev_t["stratified_recall"].items():
                strat_rows.append({"condition": c, "mode": mode, "stratum": sname, **svals})
                combined_map[sname] = svals["end_to_end_recall"]
            for dname in ("forward_order", "backward_order"):
                dvals = fn_a["overlapping_fn_strata"][dname]
                strat_rows.append(
                    {
                        "condition": c,
                        "mode": mode,
                        "stratum": dname,
                        "total_gold": dvals["total_gold"],
                        "reachable_gold": dvals["reachable_gold"],
                        "tp": dvals["tp"],
                        "coverage": dvals["coverage"],
                        "end_to_end_recall": dvals["end_to_end_recall"],
                        "candidate_restricted_recall": dvals["candidate_restricted_recall"],
                    }
                )
                combined_map[dname] = dvals["end_to_end_recall"]
            if mode == "finetuned":
                ft_strat_for_plot[c] = combined_map

                # Matched-precision & matched-recall supplementary check
                thr_mp = find_threshold_matching_target_metric(
                    agg_preds["finetuned"][c], gold_keys, "precision", m0_ft_prec
                )
                thr_mr = find_threshold_matching_target_metric(
                    agg_preds["finetuned"][c], gold_keys, "recall", m0_ft_rec
                )
                ev_mp = evaluate_event_level_predictions(mention_preds["finetuned"][c], dev_gold, threshold=thr_mp, aggregation=agg_mode)
                ev_mr = evaluate_event_level_predictions(mention_preds["finetuned"][c], dev_gold, threshold=thr_mr, aggregation=agg_mode)
                fn_mp = compute_overlapping_and_waterfall_fn_analysis(agg_preds["finetuned"][c], dev_gold, dev_parsed, threshold=thr_mp)
                matched_operating_point[c] = {
                    "matched_m0_precision": {
                        "threshold": round(thr_mp, 6),
                        "overall_precision": round(ev_mp["end_to_end"]["precision"], 6),
                        "overall_recall": round(ev_mp["end_to_end"]["recall"], 6),
                        "overall_f1": round(ev_mp["end_to_end"]["f1"], 6),
                        "cross_sentence_recall": round(ev_mp["stratified_recall"]["cross_sentence"]["end_to_end_recall"], 6),
                        "backward_order_recall": round(fn_mp["overlapping_fn_strata"]["backward_order"]["end_to_end_recall"], 6),
                    },
                    "matched_m0_recall": {
                        "threshold": round(thr_mr, 6),
                        "overall_precision": round(ev_mr["end_to_end"]["precision"], 6),
                        "overall_recall": round(ev_mr["end_to_end"]["recall"], 6),
                        "overall_f1": round(ev_mr["end_to_end"]["f1"], 6),
                    },
                }

    _write_csv(report_dir / "stratified_results.csv", strat_rows)

    # 5. Normalized causal-participant group FPR & participant-matched edge discrimination
    part_diag: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}
    part_rows: List[Dict] = []
    for mode in ("frozen", "finetuned"):
        for c in conds:
            pd_res = compute_participant_group_fpr_and_matched_edge_metrics(
                agg_preds[mode][c],
                dev_gold,
                dev_parsed,
                threshold=dev_thresholds[mode][c],
                default_threshold=def_thr,
            )
            part_diag[mode][c] = pd_res
            pm = pd_res["participant_matched_subset"]
            for gname, gvals in pd_res["groups"].items():
                part_rows.append(
                    {
                        "condition": c,
                        "mode": mode,
                        "threshold": dev_thresholds[mode][c],
                        "group": gname,
                        **gvals,
                        "participant_matched_ap": round(pm["pr_auc_ap"], 6),
                        "participant_matched_f1": round(pm["f1"], 6),
                        "participant_matched_auroc": round(pm["auroc"], 6),
                    }
                )
    _write_csv(report_dir / "participant_group_fpr.csv", part_rows)

    # 6. Directional relation discrimination
    dir_diag: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}
    dir_rows: List[Dict] = []
    for mode in ("frozen", "finetuned"):
        for c in conds:
            dd = compute_directional_discrimination(
                agg_preds[mode][c],
                dev_gold,
                threshold=dev_thresholds[mode][c],
                default_threshold=def_thr,
            )
            dir_diag[mode][c] = dd
            dir_rows.append({"condition": c, "mode": mode, "threshold": dev_thresholds[mode][c], **dd})
    _write_csv(report_dir / "directional_diagnostics.csv", dir_rows)

    # 7. Qualitative paired error analysis (end-to-end fine-tuned primary)
    qual_examples = extract_qualitative_paired_examples(
        agg_by_cond=agg_preds["finetuned"],
        thresholds=dev_thresholds["finetuned"],
        gold_event_pairs=dev_gold,
        parsed_docs=dev_parsed,
        per_category=2,
    )
    error_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "split": "internal_dev",
        "primary_mode": "finetuned",
        "overlapping_and_waterfall_fn_analysis": fn_analysis,
        "participant_group_fpr_and_matched_edge": part_diag,
        "directional_discrimination": dir_diag,
        "matched_operating_point_diagnostics": matched_operating_point,
        "qualitative_paired_examples": qual_examples,
    }
    (report_dir / "error_analysis.json").write_text(
        json.dumps(error_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 8. Generate all 8 figures (PNG + PDF)
    frozen_f1_map = {c: eval_tuned["frozen"][c]["end_to_end"]["f1"] for c in conds}
    finetuned_f1_map = {c: eval_tuned["finetuned"][c]["end_to_end"]["f1"] for c in conds}
    frozen_ap_map = {c: eval_tuned["frozen"][c]["end_to_end"]["pr_auc_ap"] for c in conds}
    finetuned_ap_map = {c: eval_tuned["finetuned"][c]["end_to_end"]["pr_auc_ap"] for c in conds}

    figures = {
        "fig1_main_f1_comparison": plot_fig1_main_f1_comparison(
            frozen_f1_map, finetuned_f1_map, logreg_f1, figures_dir
        ),
        "fig2_ap_comparison": plot_fig2_ap_comparison(
            frozen_ap_map, finetuned_ap_map, logreg_ap, figures_dir
        ),
        "fig3_paired_effect_sizes": plot_fig3_paired_effect_sizes(bootstrap_rows, figures_dir),
        "fig4_pr_curves_finetuned": plot_fig4_pr_curves_finetuned(
            agg_preds["finetuned"],
            finetuned_ap_map,
            dev_gold,
            recall_ceiling=eval_tuned["finetuned"]["M0"]["end_to_end_recall_ceiling"],
            out_dir=figures_dir,
        ),
        "fig5_training_convergence": plot_fig5_training_convergence(
            finetuned_hist_by_cond, figures_dir
        ),
        "fig6_stratified_recall": plot_fig6_stratified_recall(ft_strat_for_plot, figures_dir),
        "fig7_participant_group_fpr": plot_fig7_participant_group_fpr(
            part_diag["finetuned"], figures_dir
        ),
        "fig8_directional_discrimination": plot_fig8_directional_discrimination(
            dir_diag["finetuned"], figures_dir
        ),
    }

    # 9. Master summary.json
    primary_table = [
        {
            "condition": c,
            "frozen_f1": round(frozen_f1_map[c], 6),
            "frozen_ap": round(frozen_ap_map[c], 6),
            "frozen_thr": dev_thresholds["frozen"][c],
            "frozen_best_epoch": run_records["runs"]["frozen"][c]["best_epoch"],
            "finetuned_f1": round(finetuned_f1_map[c], 6),
            "finetuned_ap": round(finetuned_ap_map[c], 6),
            "finetuned_thr": dev_thresholds["finetuned"][c],
            "finetuned_best_epoch": run_records["runs"]["finetuned"][c]["best_epoch"],
        }
        for c in conds
    ]

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 6,
        "seed": seed,
        "split": "internal_dev",
        "primary_results_table": primary_table,
        "paired_effect_sizes": effect_rows,
        "bootstrap_intervals": bootstrap_rows,
        "common_epoch_diagnostic": common_epoch_diag,
        "matched_operating_point_diagnostics": matched_operating_point,
        "participant_group_fpr_summary": {
            mode: {
                c: {
                    "groups": {
                        g: {
                            "n_neg": v["n_eligible_negatives"],
                            "fp_dev_thr": v["fp_dev_thr"],
                            "fpr_dev_thr": round(v["fpr_dev_thr"], 6),
                            "mean_prob": round(v["mean_prob"], 6),
                        }
                        for g, v in part_diag[mode][c]["groups"].items()
                    },
                    "participant_matched_subset": part_diag[mode][c]["participant_matched_subset"],
                }
                for c in conds
            }
            for mode in ("frozen", "finetuned")
        },
        "directional_discrimination_summary": dir_diag,
        "qualitative_category_counts": qual_examples["category_total_counts"],
        "run_metadata": run_records,
        "figures": figures,
        "analysis_seconds": round(time.perf_counter() - t0, 3),
    }
    (report_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[analyze_stage6] Completed all diagnostics, bootstrap CIs & 8 figures in {summary['analysis_seconds']:.1f}s -> {report_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 6 analysis, diagnostics, bootstrap CIs, and figures.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage6.yaml")
    args = parser.parse_args()
    run_stage6_analysis(args.config)


if __name__ == "__main__":
    main()
