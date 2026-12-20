"""Stage 6 scientific diagnostics: paired bootstrap (F1 & AP), group FPR, directional & error analysis.

Strictly operates on ``internal_dev`` predictions and gold annotations for post-hoc analysis.
Corrects the two Stage 4 reporting limitations without modifying prior Stage 4 artifacts:
  1. Separates overlapping diagnostic FN strata from mutually exclusive waterfall partitions.
  2. Computes normalized group-specific False Positive Rates (FPR = FP_g / N_neg_g) across
     disjoint causal-participant negative groups (0, 1, 2 true causal participants) without
     excluding reversed-direction negatives from Group 2.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.dataset import ParsedDocument
from src.downstream_dataset import GoldEventPair
from src.evaluation import (
    EventPairPrediction,
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
    evaluate_event_level_predictions,
    paired_bootstrap_event_f1,
)


def validate_and_align_event_predictions(
    preds_by_condition: Dict[str, Sequence[MentionPairPrediction]],
    aggregation: str = "mean_logit",
) -> Tuple[Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]], List[Tuple[str, str, str]]]:
    """Aggregate mention predictions to event pairs and assert identical candidate sets across all models."""
    agg_by_cond: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]] = {}
    ref_keys: Optional[List[Tuple[str, str, str]]] = None
    ref_name: Optional[str] = None
    for cond, mpreds in preds_by_condition.items():
        agg = aggregate_mention_predictions_to_event_pairs(mpreds, aggregation=aggregation)
        keys = sorted(agg.keys())
        if ref_keys is None:
            ref_keys = keys
            ref_name = cond
        else:
            if keys != ref_keys:
                raise ValueError(
                    f"Candidate event-pair set mismatch between {ref_name} ({len(ref_keys)}) "
                    f"and {cond} ({len(keys)})!"
                )
        agg_by_cond[cond] = agg
    assert ref_keys is not None
    return agg_by_cond, ref_keys


def save_event_pair_predictions_jsonl(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_keys: Set[Tuple[str, str, str]],
    threshold_dev: float,
    path: Path,
    default_threshold: float = 0.50,
) -> None:
    """Save aggregated document-level event-pair predictions in machine-readable JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for key in sorted(agg_preds.keys()):
            ep = agg_preds[key]
            f.write(
                json.dumps(
                    {
                        "doc_id": ep.doc_id,
                        "src_event_id": ep.src_event_id,
                        "tgt_event_id": ep.tgt_event_id,
                        "aggregated_logit": ep.aggregated_logit,
                        "probability": ep.probability,
                        "num_mention_pairs": ep.num_mention_pairs,
                        "gold_label": 1 if key in gold_keys else 0,
                        "pred_dev_thr": int(ep.probability >= threshold_dev),
                        "pred_thr05": int(ep.probability >= default_threshold),
                    }
                )
                + "\n"
            )


def _weighted_exact_ap(
    sorted_y: np.ndarray,
    sorted_doc_idx: np.ndarray,
    group_end_indices: np.ndarray,
    doc_weights: np.ndarray,
    total_gold_pos: float,
) -> float:
    """Exact tie-aware step-wise Average Precision under integer document bootstrap weights."""
    if total_gold_pos <= 0.0:
        return 0.0
    w = doc_weights[sorted_doc_idx]
    w_pos = w * sorted_y
    cum_pred_all = np.cumsum(w)
    cum_tp_all = np.cumsum(w_pos)

    cum_pred = cum_pred_all[group_end_indices]
    cum_tp = cum_tp_all[group_end_indices]

    # Only distinct score groups with non-zero weight contribute a step
    prev_pred = np.empty_like(cum_pred)
    prev_pred[0] = 0
    prev_pred[1:] = cum_pred[:-1]
    active = cum_pred > prev_pred
    if not np.any(active):
        return 0.0

    tp_act = cum_tp[active]
    pred_act = cum_pred[active]
    rec = tp_act / total_gold_pos
    prev_rec = np.empty_like(rec)
    prev_rec[0] = 0.0
    prev_rec[1:] = rec[:-1]
    prec = tp_act / pred_act
    return float(np.sum((rec - prev_rec) * prec))


def _prepare_fast_ap_arrays(
    agg: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_keys: Set[Tuple[str, str, str]],
    doc_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-sort candidate probabilities descending with tie-group end indices for fast exact AP."""
    n = len(agg)
    scores = np.empty(n, dtype=np.float64)
    ys = np.empty(n, dtype=np.int64)
    didxs = np.empty(n, dtype=np.int64)
    for i, (key, ep) in enumerate(agg.items()):
        scores[i] = ep.probability
        ys[i] = 1 if key in gold_keys else 0
        didxs[i] = doc_to_idx[key[0]]
    # Stable descending sort
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = ys[order]
    d_sorted = didxs[order]
    # End index of each distinct score group
    change = np.nonzero(s_sorted[:-1] != s_sorted[1:])[0]
    group_ends = np.concatenate([change, np.array([n - 1], dtype=np.int64)])
    return y_sorted, d_sorted, group_ends


def paired_bootstrap_f1_and_ap(
    preds_model_a: Sequence[MentionPairPrediction],
    preds_model_b: Sequence[MentionPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    threshold_a: float,
    threshold_b: float,
    aggregation: str = "mean_logit",
    num_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float | int | bool]:
    """Document-level paired bootstrap 95% CIs for both E2E F1 and E2E AP (Model B - Model A).

    Uses the EXACT same resampled document draws for both models and both metrics.
    """
    # Reuse Stage 3's validated F1 bootstrap directly for F1 consistency check, AND run unified
    # paired draws so F1 and AP share the exact same bootstrap document samples.
    f1_res = paired_bootstrap_event_f1(
        preds_model_a=preds_model_a,
        preds_model_b=preds_model_b,
        gold_event_pairs=gold_event_pairs,
        threshold_a=threshold_a,
        threshold_b=threshold_b,
        aggregation=aggregation,
        num_resamples=num_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )

    agg_a = aggregate_mention_predictions_to_event_pairs(preds_model_a, aggregation=aggregation)
    agg_b = aggregate_mention_predictions_to_event_pairs(preds_model_b, aggregation=aggregation)
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}

    doc_ids_set: Set[str] = {gp.doc_id for gp in gold_event_pairs}
    doc_ids_set.update(k[0] for k in agg_a.keys())
    doc_ids_set.update(k[0] for k in agg_b.keys())
    doc_ids = sorted(doc_ids_set)
    n_docs = len(doc_ids)
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}

    g_pos = np.zeros(n_docs, dtype=np.int64)
    for gp in gold_event_pairs:
        g_pos[doc_to_idx[gp.doc_id]] += 1

    ya, da, gea = _prepare_fast_ap_arrays(agg_a, gold_keys, doc_to_idx)
    yb, db, geb = _prepare_fast_ap_arrays(agg_b, gold_keys, doc_to_idx)

    ones = np.ones(n_docs, dtype=np.int64)
    total_g = float(g_pos.sum())
    obs_ap_a = _weighted_exact_ap(ya, da, gea, ones, total_g)
    obs_ap_b = _weighted_exact_ap(yb, db, geb, ones, total_g)
    obs_ap_diff = obs_ap_b - obs_ap_a

    # Identical RNG seed & resample sequence as paired_bootstrap_event_f1
    rng = np.random.default_rng(seed)
    ap_diffs = np.empty(num_resamples, dtype=np.float64)
    for r in range(num_resamples):
        idxs = rng.integers(0, n_docs, size=n_docs)
        doc_w = np.bincount(idxs, minlength=n_docs)
        g_s = float(np.dot(doc_w, g_pos))
        ap_a = _weighted_exact_ap(ya, da, gea, doc_w, g_s)
        ap_b = _weighted_exact_ap(yb, db, geb, doc_w, g_s)
        ap_diffs[r] = ap_b - ap_a

    alpha = 1.0 - confidence_level
    ap_ci_low = float(np.percentile(ap_diffs, 100.0 * (alpha / 2.0)))
    ap_ci_high = float(np.percentile(ap_diffs, 100.0 * (1.0 - alpha / 2.0)))
    ap_p_le = float(np.mean(ap_diffs <= 0.0))
    ap_p_ge = float(np.mean(ap_diffs >= 0.0))
    ap_p_two = float(min(1.0, 2.0 * min(ap_p_le, ap_p_ge)))

    return {
        "num_documents": int(n_docs),
        "num_resamples": int(num_resamples),
        "confidence_level": float(confidence_level),
        "f1_a": float(f1_res["observed_f1_a"]),
        "f1_b": float(f1_res["observed_f1_b"]),
        "f1_diff_b_minus_a": float(f1_res["observed_diff_b_minus_a"]),
        "f1_diff_pp": round(100.0 * float(f1_res["observed_diff_b_minus_a"]), 4),
        "f1_ci_low": float(f1_res["ci_low"]),
        "f1_ci_high": float(f1_res["ci_high"]),
        "f1_ci_low_pp": round(100.0 * float(f1_res["ci_low"]), 4),
        "f1_ci_high_pp": round(100.0 * float(f1_res["ci_high"]), 4),
        "f1_ci_includes_zero": bool(f1_res["ci_low"] <= 0.0 <= f1_res["ci_high"]),
        "f1_p_value_two_sided": float(f1_res["p_value_two_sided"]),
        "ap_a": float(obs_ap_a),
        "ap_b": float(obs_ap_b),
        "ap_diff_b_minus_a": float(obs_ap_diff),
        "ap_diff_pp": round(100.0 * float(obs_ap_diff), 4),
        "ap_ci_low": ap_ci_low,
        "ap_ci_high": ap_ci_high,
        "ap_ci_low_pp": round(100.0 * ap_ci_low, 4),
        "ap_ci_high_pp": round(100.0 * ap_ci_high, 4),
        "ap_ci_includes_zero": bool(ap_ci_low <= 0.0 <= ap_ci_high),
        "ap_p_value_two_sided": ap_p_two,
    }


def compute_participant_group_fpr_and_matched_edge_metrics(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    threshold: float,
    default_threshold: float = 0.50,
) -> Dict[str, object]:
    """Compute normalized group-specific FPRs (Groups 0, 1, 2) and participant-matched edge discrimination.

    Disjoint negative groups (using document-level gold causal participation strictly for diagnosis):
      - Group 0: neither endpoint is a true causal participant.
      - Group 1: exactly one endpoint is a true causal participant.
      - Group 2: both endpoints are true causal participants, but no directed gold causal edge
        exists for the candidate (INCLUDES reversed-direction negatives — not excluded!).
    """
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}

    group_probs: Dict[str, List[float]] = {
        "group_0_neither_causal": [],
        "group_1_one_causal": [],
        "group_2_both_causal": [],
    }
    group_fp_dev: Counter = Counter()
    group_fp_050: Counter = Counter()

    # Participant-matched subset: all reachable gold positives (both endpoints are necessarily
    # causal participants!) vs Group 2 negatives (both endpoints are causal participants, no direct edge)
    matched_scores: List[float] = []
    matched_labels: List[int] = []
    matched_tp = matched_fp = matched_fn = matched_tn = 0

    total_eligible_negatives = 0
    total_fp_dev = 0

    for key, ep in agg_preds.items():
        did, src_eid, tgt_eid = key
        doc = doc_by_id[did]
        src_c = doc.events[src_eid].is_causal_participant
        tgt_c = doc.events[tgt_eid].is_causal_participant
        is_gold = key in gold_keys
        pred_pos = ep.probability >= threshold

        if is_gold:
            # Verify gold edge endpoints are true causal participants
            assert src_c and tgt_c, f"Gold causal pair {key} missing causal participant flag!"
            matched_scores.append(ep.probability)
            matched_labels.append(1)
            if pred_pos:
                matched_tp += 1
            else:
                matched_fn += 1
        else:
            total_eligible_negatives += 1
            if src_c and tgt_c:
                gname = "group_2_both_causal"
                matched_scores.append(ep.probability)
                matched_labels.append(0)
                if pred_pos:
                    matched_fp += 1
                else:
                    matched_tn += 1
            elif src_c or tgt_c:
                gname = "group_1_one_causal"
            else:
                gname = "group_0_neither_causal"

            group_probs[gname].append(ep.probability)
            if pred_pos:
                group_fp_dev[gname] += 1
                total_fp_dev += 1
            if ep.probability >= default_threshold:
                group_fp_050[gname] += 1

    # Verify strict partition of all eligible negatives
    assert sum(len(v) for v in group_probs.values()) == total_eligible_negatives

    groups_out: Dict[str, Dict[str, float | int]] = {}
    for gname in ("group_0_neither_causal", "group_1_one_causal", "group_2_both_causal"):
        arr = np.array(group_probs[gname], dtype=np.float64)
        n_neg = int(arr.size)
        fp_d = int(group_fp_dev[gname])
        fp_05 = int(group_fp_050[gname])
        groups_out[gname] = {
            "n_eligible_negatives": n_neg,
            "share_of_eligible_negatives": float(n_neg / max(1, total_eligible_negatives)),
            "fp_dev_thr": fp_d,
            "fpr_dev_thr": float(fp_d / max(1, n_neg)),
            "fp_share_of_all_fps_dev_thr": float(fp_d / max(1, total_fp_dev)),
            "fp_thr05": fp_05,
            "fpr_thr05": float(fp_05 / max(1, n_neg)),
            "mean_prob": float(np.mean(arr)) if n_neg > 0 else 0.0,
            "median_prob": float(np.median(arr)) if n_neg > 0 else 0.0,
            "p90_prob": float(np.percentile(arr, 90)) if n_neg > 0 else 0.0,
            "p95_prob": float(np.percentile(arr, 95)) if n_neg > 0 else 0.0,
        }

    # Participant-matched edge discrimination metrics (both endpoints are causal participants)
    mp = matched_tp / (matched_tp + matched_fp) if (matched_tp + matched_fp) > 0 else 0.0
    mr = matched_tp / (matched_tp + matched_fn) if (matched_tp + matched_fn) > 0 else 0.0
    mf1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0 else 0.0
    matched_ap = compute_average_precision(matched_scores, matched_labels)

    # Exact Mann-Whitney U / AUROC on participant-matched subset
    ms_arr = np.array(matched_scores, dtype=np.float64)
    ml_arr = np.array(matched_labels, dtype=np.int64)
    pos_sc = ms_arr[ml_arr == 1]
    neg_sc = ms_arr[ml_arr == 0]
    if pos_sc.size > 0 and neg_sc.size > 0:
        # Tie-aware exact AUROC via average ranks
        order = np.argsort(ms_arr, kind="mergesort")
        s_sorted = ms_arr[order]
        y_sorted = ml_arr[order]
        n_tot = s_sorted.size
        ranks = np.empty(n_tot, dtype=np.float64)
        i = 0
        while i < n_tot:
            j = i
            while j + 1 < n_tot and s_sorted[j + 1] == s_sorted[i]:
                j += 1
            avg_rank = 0.5 * (i + j) + 1.0
            ranks[i : j + 1] = avg_rank
            i = j + 1
        sum_pos_ranks = float(ranks[y_sorted == 1].sum())
        n_p = float(pos_sc.size)
        n_n = float(neg_sc.size)
        matched_auroc = float((sum_pos_ranks - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))
    else:
        matched_auroc = 0.0

    return {
        "total_eligible_negatives": total_eligible_negatives,
        "total_fp_dev_thr": total_fp_dev,
        "groups": groups_out,
        "participant_matched_subset": {
            "n_reachable_gold_positives": int(matched_tp + matched_fn),
            "n_group2_negatives": int(matched_fp + matched_tn),
            "positive_prevalence": float(
                (matched_tp + matched_fn) / max(1, matched_tp + matched_fn + matched_fp + matched_tn)
            ),
            "precision": float(mp),
            "recall": float(mr),
            "f1": float(mf1),
            "pr_auc_ap": float(matched_ap),
            "auroc": float(matched_auroc),
            "tp": int(matched_tp),
            "fp": int(matched_fp),
            "fn": int(matched_fn),
            "tn": int(matched_tn),
        },
    }


def compute_directional_discrimination(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    threshold: float,
    default_threshold: float = 0.50,
) -> Dict[str, float | int]:
    """Evaluate directional discrimination on all reachable gold A->B whose reverse B->A is an eligible negative."""
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}

    n_total_gold = len(gold_keys)
    n_reachable_gold = 0
    n_bidirectional_gold = 0
    n_reverse_missing = 0
    n_eligible_reverse_neg = 0

    fwd_probs: List[float] = []
    rev_probs: List[float] = []
    prob_margins: List[float] = []
    logit_margins: List[float] = []
    n_fwd_gt_rev = 0
    n_fwd_eq_rev = 0
    rev_fp_dev = 0
    rev_fp_050 = 0
    both_pred_pos_dev = 0

    for key in sorted(gold_keys):
        if key not in agg_preds:
            continue
        n_reachable_gold += 1
        did, src, tgt = key
        rev_key = (did, tgt, src)
        if rev_key in gold_keys:
            n_bidirectional_gold += 1
            continue
        if rev_key not in agg_preds:
            n_reverse_missing += 1
            continue

        n_eligible_reverse_neg += 1
        ep_f = agg_preds[key]
        ep_r = agg_preds[rev_key]
        fwd_probs.append(ep_f.probability)
        rev_probs.append(ep_r.probability)
        prob_margins.append(ep_f.probability - ep_r.probability)
        logit_margins.append(ep_f.aggregated_logit - ep_r.aggregated_logit)

        if ep_f.aggregated_logit > ep_r.aggregated_logit:
            n_fwd_gt_rev += 1
        elif ep_f.aggregated_logit == ep_r.aggregated_logit:
            n_fwd_eq_rev += 1

        if ep_r.probability >= threshold:
            rev_fp_dev += 1
            if ep_f.probability >= threshold:
                both_pred_pos_dev += 1
        if ep_r.probability >= default_threshold:
            rev_fp_050 += 1

    denom = max(1, n_eligible_reverse_neg)
    return {
        "n_total_gold": n_total_gold,
        "n_reachable_gold": n_reachable_gold,
        "n_bidirectional_gold": n_bidirectional_gold,
        "n_reverse_missing_candidate": n_reverse_missing,
        "n_eligible_reverse_negatives": n_eligible_reverse_neg,
        "correct_direction_count": n_fwd_gt_rev,
        "tied_direction_count": n_fwd_eq_rev,
        "correct_direction_rank_rate": float(n_fwd_gt_rev / denom),
        "mean_fwd_prob": float(np.mean(fwd_probs)) if fwd_probs else 0.0,
        "mean_rev_prob": float(np.mean(rev_probs)) if rev_probs else 0.0,
        "mean_prob_margin": float(np.mean(prob_margins)) if prob_margins else 0.0,
        "median_prob_margin": float(np.median(prob_margins)) if prob_margins else 0.0,
        "mean_logit_margin": float(np.mean(logit_margins)) if logit_margins else 0.0,
        "reverse_fp_dev_thr": rev_fp_dev,
        "reverse_fpr_dev_thr": float(rev_fp_dev / denom),
        "both_directions_predicted_pos_dev_thr": both_pred_pos_dev,
        "reverse_fp_thr05": rev_fp_050,
        "reverse_fpr_thr05": float(rev_fp_050 / denom),
    }


def compute_overlapping_and_waterfall_fn_analysis(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    threshold: float,
) -> Dict[str, object]:
    """Separately compute overlapping FN strata and Stage-4-style mutually exclusive waterfall FNs."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_map = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id): gp for gp in gold_event_pairs}

    overlap_total: Counter = Counter()
    overlap_reach: Counter = Counter()
    overlap_tp: Counter = Counter()
    overlap_fn: Counter = Counter()
    waterfall_fn: Counter = Counter()

    total_fn = 0
    for key, gp in sorted(gold_map.items()):
        doc = doc_by_id[gp.doc_id]
        src_ev = doc.events[gp.src_event_id]
        tgt_ev = doc.events[gp.tgt_event_id]
        src_first = min(m.doc_word_offset[0] for m in src_ev.mentions)
        tgt_first = min(m.doc_word_offset[0] for m in tgt_ev.mentions)
        dkey = "forward_order" if src_first < tgt_first else "backward_order"

        ep = agg_preds.get(key)
        is_reach = ep is not None
        is_tp = is_reach and (ep.probability >= threshold)

        tags = [
            "within_sentence" if gp.is_within_sentence else "cross_sentence",
            dkey,
            "multi_mention_pair" if gp.is_multi_mention_pair else "single_mention_pair",
        ]
        if "CAUSE" in gp.relation_types:
            tags.append("relation_CAUSE")
        if "PRECONDITION" in gp.relation_types:
            tags.append("relation_PRECONDITION")
        if not is_reach:
            tags.append("unreachable_cross_window")

        for t in tags:
            overlap_total[t] += 1
            if is_reach:
                overlap_reach[t] += 1
            if is_tp:
                overlap_tp[t] += 1
            else:
                overlap_fn[t] += 1

        if not is_tp:
            total_fn += 1
            if not is_reach:
                wcat = "unreachable_cross_window"
            elif dkey == "backward_order":
                wcat = "backward_order_fn"
            elif gp.is_multi_mention_pair:
                wcat = "multi_mention_coref_fn"
            elif gp.min_sentence_distance >= 3:
                wcat = "long_distance_cross_sentence_fn"
            elif not gp.is_within_sentence:
                wcat = "short_cross_sentence_fn"
            else:
                wcat = "within_sentence_fn"
            waterfall_fn[wcat] += 1

    assert sum(waterfall_fn.values()) == total_fn

    overlapping_strata = {}
    for t in sorted(overlap_total.keys()):
        tot = overlap_total[t]
        rch = overlap_reach[t]
        tp = overlap_tp[t]
        fn = overlap_fn[t]
        overlapping_strata[t] = {
            "total_gold": tot,
            "reachable_gold": rch,
            "tp": tp,
            "fn": fn,
            "share_of_all_fns": float(fn / max(1, total_fn)),
            "coverage": float(rch / max(1, tot)),
            "end_to_end_recall": float(tp / max(1, tot)),
            "candidate_restricted_recall": float(tp / max(1, rch)),
        }

    return {
        "total_gold": len(gold_map),
        "total_fn": total_fn,
        "overlapping_fn_strata": overlapping_strata,
        "mutually_exclusive_waterfall_fn_counts": dict(waterfall_fn),
    }


def find_threshold_matching_target_metric(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_keys: Set[Tuple[str, str, str]],
    target_metric: str,
    target_value: float,
) -> float:
    """Find threshold on internal_dev matching a target precision or recall (supplementary diagnostic)."""
    assert target_metric in ("precision", "recall")
    total_gold = len(gold_keys)
    # Sort descending by probability
    items = sorted(agg_preds.items(), key=lambda kv: (-kv[1].probability, kv[0]))
    best_thr = 0.50
    best_err = float("inf")
    tp = fp = 0
    for idx, (key, ep) in enumerate(items):
        if key in gold_keys:
            tp += 1
        else:
            fp += 1
        # Evaluate only at the end of tied probability blocks
        if idx + 1 < len(items) and items[idx + 1][1].probability == ep.probability:
            continue
        p = tp / (tp + fp)
        r = tp / total_gold
        val = p if target_metric == "precision" else r
        # Avoid degenerate tiny-count thresholds when matching precision
        if target_metric == "precision" and (tp + fp) < 100:
            continue
        err = abs(val - target_value)
        if err < best_err:
            best_err = err
            best_thr = ep.probability
    return float(best_thr)


def extract_qualitative_paired_examples(
    agg_by_cond: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]],
    thresholds: Dict[str, float],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    per_category: int = 2,
) -> Dict[str, object]:
    """Deterministically extract balanced favorable and unfavorable paired examples across M0-M4."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_map = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id): gp for gp in gold_event_pairs}
    all_keys = sorted(agg_by_cond["M3"].keys())
    conds = ["M0", "M1", "M2", "M3", "M4"]

    def _build_record(cat: str, key: Tuple[str, str, str]) -> Dict[str, object]:
        did, src_eid, tgt_eid = key
        doc = doc_by_id[did]
        src_ev = doc.events[src_eid]
        tgt_ev = doc.events[tgt_eid]
        gp = gold_map.get(key)
        rev_key = (did, tgt_eid, src_eid)
        s_sent = src_ev.mentions[0].sent_id
        t_sent = tgt_ev.mentions[0].sent_id
        src_first = min(m.doc_word_offset[0] for m in src_ev.mentions)
        tgt_first = min(m.doc_word_offset[0] for m in tgt_ev.mentions)
        text_order = "forward_order" if src_first < tgt_first else "backward_order"

        scores = {c: round(agg_by_cond[c][key].probability, 4) for c in conds}
        preds = {c: int(agg_by_cond[c][key].probability >= thresholds[c]) for c in conds}
        rev_scores = {
            c: (round(agg_by_cond[c][rev_key].probability, 4) if rev_key in agg_by_cond[c] else None)
            for c in conds
        }
        return {
            "category": cat,
            "doc_id": did,
            "title": doc.title,
            "src_event_id": src_eid,
            "src_triggers": [m.trigger_word for m in src_ev.mentions],
            "tgt_event_id": tgt_eid,
            "tgt_triggers": [m.trigger_word for m in tgt_ev.mentions],
            "gold_label": 1 if gp is not None else 0,
            "gold_relation_types": list(gp.relation_types) if gp is not None else [],
            "reverse_is_gold": rev_key in gold_map,
            "src_is_causal_participant": bool(src_ev.is_causal_participant),
            "tgt_is_causal_participant": bool(tgt_ev.is_causal_participant),
            "text_order": text_order,
            "min_sentence_distance": int(gp.min_sentence_distance) if gp is not None else abs(t_sent - s_sent),
            "min_subword_distance": int(gp.min_subword_distance) if gp is not None else None,
            "scores": scores,
            "predictions_at_dev_thr": preds,
            "reverse_scores": rev_scores,
            "context_excerpt": (
                doc.sentences_text[s_sent]
                if s_sent == t_sent
                else f"[S{s_sent}] {doc.sentences_text[s_sent]} ... [S{t_sent}] {doc.sentences_text[t_sent]}"
            ),
        }

    buckets: Dict[str, List[Tuple[float, Tuple[str, str, str]]]] = defaultdict(list)

    for key in all_keys:
        did, src_eid, tgt_eid = key
        doc = doc_by_id[did]
        src_c = doc.events[src_eid].is_causal_participant
        tgt_c = doc.events[tgt_eid].is_causal_participant
        gp = gold_map.get(key)

        p = {c: agg_by_cond[c][key].probability for c in conds}
        yhat = {c: p[c] >= thresholds[c] for c in conds}

        if gp is not None:
            if yhat["M3"] and not yhat["M2"]:
                buckets["1_m3_tp_m2_fn"].append((p["M3"] - p["M2"], key))
            if yhat["M2"] and not yhat["M3"]:
                buckets["2_m2_tp_m3_fn"].append((p["M2"] - p["M3"], key))
            if yhat["M3"] and not yhat["M4"]:
                buckets["3_m3_tp_m4_fn"].append((p["M3"] - p["M4"], key))
            if yhat["M4"] and not yhat["M3"]:
                buckets["4_m4_tp_m3_fn"].append((p["M4"] - p["M3"], key))
            if (not gp.is_within_sentence) and (len({yhat["M2"], yhat["M3"], yhat["M4"]}) > 1):
                spread = max(p["M2"], p["M3"], p["M4"]) - min(p["M2"], p["M3"], p["M4"])
                buckets["7_cross_sentence_disagreement"].append((spread, key))

            # Directional disagreement on backward-order gold positives or reverse-ranking split
            rev_key = (did, tgt_eid, src_eid)
            if rev_key in agg_by_cond["M3"] and rev_key not in gold_map:
                ranks_ok = {
                    c: (agg_by_cond[c][key].aggregated_logit > agg_by_cond[c][rev_key].aggregated_logit)
                    for c in ("M2", "M3", "M4")
                }
                if len(set(ranks_ok.values())) > 1:
                    spread = max(p["M2"], p["M3"], p["M4"]) - min(p["M2"], p["M3"], p["M4"])
                    buckets["8_directional_disagreement"].append((spread, key))
        else:
            if yhat["M3"] and (src_c or tgt_c) and (not yhat["M2"] or not yhat["M4"]):
                margin = p["M3"] - min(p["M2"], p["M4"])
                buckets["5_m3_causal_participant_fp"].append((margin, key))
            if (not yhat["M3"]) and (yhat["M2"] or yhat["M4"]):
                margin = max(p["M2"], p["M4"]) - p["M3"]
                buckets["6_m3_corrects_control_fp"].append((margin, key))

    category_order = [
        "1_m3_tp_m2_fn",
        "2_m2_tp_m3_fn",
        "3_m3_tp_m4_fn",
        "4_m4_tp_m3_fn",
        "5_m3_causal_participant_fp",
        "6_m3_corrects_control_fp",
        "7_cross_sentence_disagreement",
        "8_directional_disagreement",
    ]
    counts = {cat: len(buckets[cat]) for cat in category_order}
    samples: Dict[str, List[Dict[str, object]]] = {}
    for cat in category_order:
        # Sort deterministically by largest score margin, breaking ties by key
        ranked = sorted(buckets[cat], key=lambda item: (-round(item[0], 6), item[1]))
        chosen: List[Dict[str, object]] = []
        used_docs: Set[str] = set()
        # Prefer distinct documents when available for breadth
        for _, k in ranked:
            if k[0] not in used_docs or len(ranked) <= per_category:
                chosen.append(_build_record(cat, k))
                used_docs.add(k[0])
            if len(chosen) >= per_category:
                break
        if len(chosen) < per_category:
            chosen_keys = {(c["doc_id"], c["src_event_id"], c["tgt_event_id"]) for c in chosen}
            for _, k in ranked:
                if k not in chosen_keys:
                    chosen.append(_build_record(cat, k))
                if len(chosen) >= per_category:
                    break
        samples[cat] = chosen

    return {
        "thresholds_used": thresholds,
        "category_total_counts": counts,
        "sampled_examples": samples,
    }
