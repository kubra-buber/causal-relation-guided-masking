"""Stage 8A statistical aggregation, readout interaction math, paired bootstrap, and diagnostics."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr

from src.dataset import ParsedDocument
from src.downstream_dataset import GoldEventPair
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    evaluate_event_level_predictions,
    select_best_threshold_on_dev,
)
from src.stage6_analysis import (
    compute_directional_discrimination,
    compute_overlapping_and_waterfall_fn_analysis,
    compute_participant_group_fpr_and_matched_edge_metrics,
    paired_bootstrap_f1_and_ap,
)


def compute_readout_gain_and_interactions(
    orig_metrics_by_cond: Dict[str, Dict[str, float]],
    rel_metrics_by_cond: Dict[str, Dict[str, float]],
    conditions: Sequence[str] = ("M0", "M1", "M2", "M3", "M4"),
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """Compute per-encoder readout_gain(Mi) and M3-specific interaction_M2 / interaction_M4.

    - ``readout_gain(Mi) = metric_relational(Mi) - metric_original(Mi)``
    - ``interaction_M2 = readout_gain(M3) - readout_gain(M2)``
    - ``interaction_M4 = readout_gain(M3) - readout_gain(M4)``
    """
    per_cond_rows: List[Dict[str, object]] = []
    gain_f1: Dict[str, float] = {}
    gain_ap: Dict[str, float] = {}
    for c in conditions:
        if c not in orig_metrics_by_cond or c not in rel_metrics_by_cond:
            continue
        of1 = float(orig_metrics_by_cond[c]["e2e_f1"])
        rf1 = float(rel_metrics_by_cond[c]["e2e_f1"])
        oap = float(orig_metrics_by_cond[c]["e2e_ap"])
        rap = float(rel_metrics_by_cond[c]["e2e_ap"])
        df1 = rf1 - of1
        dap = rap - oap
        gain_f1[c] = df1
        gain_ap[c] = dap
        per_cond_rows.append(
            {
                "condition": c,
                "original_f1": round(of1, 6),
                "relational_f1": round(rf1, 6),
                "delta_f1": round(df1, 6),
                "delta_f1_pp": round(df1 * 100.0, 4),
                "original_ap": round(oap, 6),
                "relational_ap": round(rap, 6),
                "delta_ap": round(dap, 6),
                "delta_ap_pp": round(dap * 100.0, 4),
            }
        )

    interactions: Dict[str, float] = {}
    if "M3" in gain_f1 and "M2" in gain_f1:
        interactions["interaction_M2_f1_pp"] = round((gain_f1["M3"] - gain_f1["M2"]) * 100.0, 4)
        interactions["interaction_M2_ap_pp"] = round((gain_ap["M3"] - gain_ap["M2"]) * 100.0, 4)
    if "M3" in gain_f1 and "M4" in gain_f1:
        interactions["interaction_M4_f1_pp"] = round((gain_f1["M3"] - gain_f1["M4"]) * 100.0, 4)
        interactions["interaction_M4_ap_pp"] = round((gain_ap["M3"] - gain_ap["M4"]) * 100.0, 4)
    if "M2" in gain_f1 and "M1" in gain_f1:
        interactions["interaction_M2_vs_M1_f1_pp"] = round((gain_f1["M2"] - gain_f1["M1"]) * 100.0, 4)
        interactions["interaction_M2_vs_M1_ap_pp"] = round((gain_ap["M2"] - gain_ap["M1"]) * 100.0, 4)
    return per_cond_rows, interactions


def evaluate_predictions_full_diagnostics(
    mention_preds: Sequence[MentionPairPrediction],
    dev_gold: Sequence[GoldEventPair],
    dev_parsed: Sequence[ParsedDocument],
    aggregation: str = "mean_logit",
    default_threshold: float = 0.50,
) -> Dict[str, object]:
    """Run complete Stage 6/7 diagnostic bundle for one prediction list on internal_dev."""
    agg = aggregate_mention_predictions_to_event_pairs(mention_preds, aggregation=aggregation)
    thr_sel = select_best_threshold_on_dev(
        mention_preds, dev_gold, split_name="internal_dev", aggregation=aggregation
    )
    thr = float(thr_sel["best_threshold"])
    ev_t = evaluate_event_level_predictions(
        mention_preds, dev_gold, threshold=thr, aggregation=aggregation
    )
    ev_05 = evaluate_event_level_predictions(
        mention_preds, dev_gold, threshold=default_threshold, aggregation=aggregation
    )
    pm = compute_participant_group_fpr_and_matched_edge_metrics(
        agg, dev_gold, dev_parsed, threshold=thr, default_threshold=default_threshold
    )
    dd = compute_directional_discrimination(
        agg, dev_gold, threshold=thr, default_threshold=default_threshold
    )
    fn_a = compute_overlapping_and_waterfall_fn_analysis(
        agg, dev_gold, dev_parsed, threshold=thr
    )
    e2e = ev_t["end_to_end"]
    cr = ev_t["candidate_restricted"]
    pm_s = pm["participant_matched_subset"]
    return {
        "threshold": thr,
        "e2e_f1": float(e2e["f1"]),
        "e2e_ap": float(e2e["pr_auc_ap"]),
        "e2e_precision": float(e2e["precision"]),
        "e2e_recall": float(e2e["recall"]),
        "e2e_f1_thr05": float(ev_05["end_to_end"]["f1"]),
        "cand_f1": float(cr["f1"]),
        "cand_ap": float(cr["pr_auc_ap"]),
        "tp": int(e2e["tp"]),
        "fp": int(e2e["fp"]),
        "fn": int(e2e["fn"]),
        "tn": int(e2e["tn"]),
        "unreachable_fn": int(e2e["unreachable_gold_positives_fn"]),
        "cause_recall": float(ev_t["stratified_recall"]["relation_CAUSE"]["end_to_end_recall"]),
        "precond_recall": float(ev_t["stratified_recall"]["relation_PRECONDITION"]["end_to_end_recall"]),
        "within_sent_recall": float(ev_t["stratified_recall"]["within_sentence"]["end_to_end_recall"]),
        "cross_sent_recall": float(ev_t["stratified_recall"]["cross_sentence"]["end_to_end_recall"]),
        "forward_order_recall": float(fn_a["overlapping_fn_strata"]["forward_order"]["end_to_end_recall"]),
        "backward_order_recall": float(fn_a["overlapping_fn_strata"]["backward_order"]["end_to_end_recall"]),
        "dir_rank_acc": float(dd["correct_direction_rank_rate"]),
        "reverse_fpr": float(dd["reverse_fpr_dev_thr"]),
        "group0_fpr": float(pm["groups"]["group_0_neither_causal"]["fpr_dev_thr"]),
        "group1_fpr": float(pm["groups"]["group_1_one_causal"]["fpr_dev_thr"]),
        "group2_fpr": float(pm["groups"]["group_2_both_causal"]["fpr_dev_thr"]),
        "participant_matched_ap": float(pm_s["pr_auc_ap"]),
        "participant_matched_f1": float(pm_s["f1"]),
        "participant_matched_auroc": float(pm_s["auroc"]),
    }


def compute_pair_prediction_agreement(
    preds_a: Sequence[MentionPairPrediction],
    preds_b: Sequence[MentionPairPrediction],
    thr_a: float,
    thr_b: float,
    gold_keys: set,
    aggregation: str = "mean_logit",
) -> Dict[str, float | int]:
    """Compute logit Pearson r, dev-thr & matched-topK Jaccard, and TP turnover (B vs A)."""
    agg_a = aggregate_mention_predictions_to_event_pairs(preds_a, aggregation=aggregation)
    agg_b = aggregate_mention_predictions_to_event_pairs(preds_b, aggregation=aggregation)
    keys = sorted(agg_a.keys())
    assert keys == sorted(agg_b.keys()), "Candidate event-pair mismatch!"

    la = np.array([agg_a[k].aggregated_logit for k in keys], dtype=np.float64)
    lb = np.array([agg_b[k].aggregated_logit for k in keys], dtype=np.float64)
    pa = np.array([agg_a[k].probability for k in keys], dtype=np.float64)
    pb = np.array([agg_b[k].probability for k in keys], dtype=np.float64)
    pos = np.array([1 if k in gold_keys else 0 for k in keys], dtype=bool)

    r_logit = float(pearsonr(la, lb).statistic)
    ya = pa >= thr_a
    yb = pb >= thr_b
    jacc_dev = int((ya & yb).sum()) / max(1, int((ya | yb).sum()))

    k_match = int(yb.sum())
    oa = np.argsort(-pa, kind="mergesort")
    ob = np.argsort(-pb, kind="mergesort")
    ka = np.zeros(len(keys), dtype=bool)
    kb = np.zeros(len(keys), dtype=bool)
    ka[oa[:k_match]] = True
    kb[ob[:k_match]] = True
    jacc_topk = int((ka & kb).sum()) / max(1, int((ka | kb).sum()))

    return {
        "pearson_r_logits": round(r_logit, 6),
        "jaccard_dev_thr": round(jacc_dev, 6),
        "jaccard_matched_topk": round(jacc_topk, 6),
        "b_tp_a_fn_dev_thr": int((yb & ~ya & pos).sum()),
        "a_tp_b_fn_dev_thr": int((ya & ~yb & pos).sum()),
        "b_tp_a_fn_matched_topk": int((kb & ~ka & pos).sum()),
        "a_tp_b_fn_matched_topk": int((ka & ~kb & pos).sum()),
    }


def summarize_paired_differences_across_draws(
    run_rows: Sequence[Dict],
    mode: str,
    fraction_pct: int,
    comparisons: Sequence[Tuple[str, str]] = (("M3", "M2"), ("M3", "M4"), ("M2", "M1"), ("M1", "M0")),
) -> List[Dict[str, object]]:
    """Aggregate paired differences (Model B - Model A) with mean & sample std across subset draws."""
    by_draw: Dict[int, Dict[str, Dict]] = defaultdict(dict)
    for r in run_rows:
        if r["mode"] == mode and int(r["fraction_pct"]) == int(fraction_pct) and r["protocol"] == "primary":
            by_draw[int(r["draw_id"])][r["condition"]] = r

    out_rows: List[Dict[str, object]] = []
    for mb, ma in comparisons:
        f1_diffs = []
        ap_diffs = []
        pm_ap_diffs = []
        draw_ids = sorted(by_draw.keys())
        for d in draw_ids:
            if mb in by_draw[d] and ma in by_draw[d]:
                f1_diffs.append((float(by_draw[d][mb]["e2e_f1"]) - float(by_draw[d][ma]["e2e_f1"])) * 100.0)
                ap_diffs.append((float(by_draw[d][mb]["e2e_ap"]) - float(by_draw[d][ma]["e2e_ap"])) * 100.0)
                pm_ap_diffs.append(
                    (float(by_draw[d][mb]["participant_matched_ap"]) - float(by_draw[d][ma]["participant_matched_ap"])) * 100.0
                )
        if not f1_diffs:
            continue
        ddof = 1 if len(f1_diffs) > 1 else 0
        out_rows.append(
            {
                "experiment": "exp_a_supervision",
                "mode": mode,
                "fraction_pct": int(fraction_pct),
                "comparison": f"{mb} - {ma}",
                "model_b": mb,
                "model_a": ma,
                "num_draws": len(f1_diffs),
                "f1_diff_mean_pp": round(float(np.mean(f1_diffs)), 4),
                "f1_diff_std_pp": round(float(np.std(f1_diffs, ddof=ddof)), 4),
                "f1_diff_min_pp": round(float(np.min(f1_diffs)), 4),
                "f1_diff_max_pp": round(float(np.max(f1_diffs)), 4),
                "ap_diff_mean_pp": round(float(np.mean(ap_diffs)), 4),
                "ap_diff_std_pp": round(float(np.std(ap_diffs, ddof=ddof)), 4),
                "ap_diff_min_pp": round(float(np.min(ap_diffs)), 4),
                "ap_diff_max_pp": round(float(np.max(ap_diffs)), 4),
                "pm_ap_diff_mean_pp": round(float(np.mean(pm_ap_diffs)), 4),
                "pm_ap_diff_std_pp": round(float(np.std(pm_ap_diffs, ddof=ddof)), 4),
            }
        )
    return out_rows
