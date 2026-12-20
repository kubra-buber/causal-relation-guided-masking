"""Event-level coreference aggregation, downstream causality metrics, threshold tuning, and bootstrap CI.

Primary evaluation unit: unique directed document-level event pair (doc_id, src_event_id, tgt_event_id).
Primary aggregation rule: arithmetic mean of available mention-pair logits -> sigmoid.
Secondary diagnostic aggregation: max of available mention-pair logits -> sigmoid.

Distinguishes:
- End-to-end event-level evaluation (PRIMARY): ALL gold event-level positives remain in the
  denominator; unreachable cross-window gold positives are ALWAYS counted as false negatives
  and never assigned artificial predicted-positive scores.
- Candidate-restricted event-level evaluation (SECONDARY): evaluates strictly on reachable
  ordered event pairs to isolate classifier errors from window-coverage limits.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.downstream_dataset import GoldEventPair


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class MentionPairPrediction:
    """One mention-level prediction produced by a downstream model or baseline."""

    doc_id: str
    src_event_id: str
    tgt_event_id: str
    logit: float
    pair_id: str = ""
    gold_label: Optional[int] = None


@dataclass(frozen=True)
class EventPairPrediction:
    """Aggregated document-level prediction for one unique directed event pair."""

    doc_id: str
    src_event_id: str
    tgt_event_id: str
    aggregated_logit: float
    probability: float
    num_mention_pairs: int


def aggregate_mention_predictions_to_event_pairs(
    mention_predictions: Iterable[MentionPairPrediction],
    aggregation: str = "mean_logit",
) -> Dict[Tuple[str, str, str], EventPairPrediction]:
    """Aggregate mention-pair logits to unique directed document-level event pairs.

    Order-invariant across input mention predictions and windows.
    """
    if aggregation not in ("mean_logit", "max_logit"):
        raise ValueError(f"Unsupported aggregation={aggregation!r}; expected 'mean_logit' or 'max_logit'.")

    grouped: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    for pred in mention_predictions:
        key = (pred.doc_id, pred.src_event_id, pred.tgt_event_id)
        grouped[key].append(float(pred.logit))

    aggregated: Dict[Tuple[str, str, str], EventPairPrediction] = {}
    for key in sorted(grouped.keys()):
        logits = grouped[key]
        if aggregation == "mean_logit":
            # Sort before summing to guarantee bitwise reproducibility across arbitrary orderings
            agg_logit = float(math.fsum(sorted(logits)) / len(logits))
        else:
            agg_logit = float(max(logits))
        aggregated[key] = EventPairPrediction(
            doc_id=key[0],
            src_event_id=key[1],
            tgt_event_id=key[2],
            aggregated_logit=agg_logit,
            probability=sigmoid(agg_logit),
            num_mention_pairs=len(logits),
        )
    return aggregated


def compute_average_precision(
    scores: Sequence[float],
    labels: Sequence[int],
    total_positives: Optional[int] = None,
) -> float:
    """Exact step-wise Average Precision (AP / PR-AUC) with tie-aware threshold grouping.

    Convention (matches scikit-learn's ``average_precision_score``):
      ``AP = sum_k (R_k - R_{k-1}) * P_k``
    computed over distinct score thresholds in descending order.
    If ``total_positives`` > ``sum(labels)`` (e.g., end-to-end evaluation with unreachable
    gold positives that receive no candidate score), recall is divided by ``total_positives``,
    so AP is properly bounded by the end-to-end recall ceiling!
    """
    n = len(scores)
    if n != len(labels):
        raise ValueError("scores and labels must have equal length.")
    pos_in_cands = sum(1 for y in labels if y == 1)
    denom_pos = pos_in_cands if total_positives is None else int(total_positives)
    if denom_pos <= 0 or n == 0 or pos_in_cands == 0:
        return 0.0

    # Group by distinct score values in descending order (tie-safe & order-invariant)
    by_score: Dict[float, List[int]] = defaultdict(list)
    for sc, y in zip(scores, labels):
        by_score[float(sc)].append(int(y))

    ap = 0.0
    cum_tp = 0
    cum_pred = 0
    prev_recall = 0.0
    for sc in sorted(by_score.keys(), reverse=True):
        ys = by_score[sc]
        cum_tp += sum(ys)
        cum_pred += len(ys)
        recall = cum_tp / denom_pos
        precision = cum_tp / cum_pred
        ap += (recall - prev_recall) * precision
        prev_recall = recall
    return float(ap)


def _compute_binary_metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> Dict[str, float]:
    pos_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    pos_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    pos_f1 = (2.0 * pos_p * pos_r / (pos_p + pos_r)) if (pos_p + pos_r) > 0 else 0.0

    neg_p = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    neg_r = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    neg_f1 = (2.0 * neg_p * neg_r / (neg_p + neg_r)) if (neg_p + neg_r) > 0 else 0.0

    macro_f1 = 0.5 * (pos_f1 + neg_f1)
    return {
        "precision": float(pos_p),
        "recall": float(pos_r),
        "f1": float(pos_f1),
        "neg_precision": float(neg_p),
        "neg_recall": float(neg_r),
        "neg_f1": float(neg_f1),
        "macro_f1": float(macro_f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _subword_distance_bucket(dist: int) -> str:
    if dist < 25:
        return "sub_0_24"
    if dist < 100:
        return "sub_25_99"
    if dist < 250:
        return "sub_100_249"
    return "sub_250_plus"


def _sentence_distance_bucket(dist: int) -> str:
    if dist == 0:
        return "sent_0_within"
    if dist <= 2:
        return "sent_1_2"
    if dist <= 5:
        return "sent_3_5"
    return "sent_6_plus"


def evaluate_event_level_predictions(
    mention_predictions: Sequence[MentionPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    threshold: float = 0.50,
    aggregation: str = "mean_logit",
) -> Dict:
    """Evaluate predictions at the unique directed document-level event-pair unit.

    Computes BOTH:
      - ``end_to_end`` (PRIMARY): includes ALL gold event pairs (unreachable gold positives
        always counted as FN; never given artificial positive scores).
      - ``candidate_restricted`` (SECONDARY): evaluates only on reachable event pairs.
      - ``stratified_recall``: positive-relation recall by CAUSE, PRECONDITION, within/cross-sentence,
        distance ranges, and single- vs multi-mention event pairs (never relation-specific P/F1).
    """
    agg_preds = aggregate_mention_predictions_to_event_pairs(
        mention_predictions, aggregation=aggregation
    )

    gold_map: Dict[Tuple[str, str, str], GoldEventPair] = {}
    for gp in gold_event_pairs:
        key = (gp.doc_id, gp.src_event_id, gp.tgt_event_id)
        if key in gold_map:
            raise ValueError(f"Duplicate gold event pair: {key}")
        gold_map[key] = gp

    total_gold_pos = len(gold_map)
    reachable_gold_keys: Set[Tuple[str, str, str]] = set()
    unreachable_gold_keys: Set[Tuple[str, str, str]] = set()

    for key in gold_map:
        if key in agg_preds:
            reachable_gold_keys.add(key)
        else:
            unreachable_gold_keys.add(key)

    # Candidate-restricted counts over all unique predicted/reachable event pairs
    tp = fp = fn_reach = tn = 0
    cand_scores: List[float] = []
    cand_labels: List[int] = []
    pred_pos_keys: Set[Tuple[str, str, str]] = set()

    for key, ep_pred in agg_preds.items():
        is_gold = 1 if key in gold_map else 0
        pred_pos = ep_pred.probability >= threshold
        cand_scores.append(ep_pred.probability)
        cand_labels.append(is_gold)
        if pred_pos:
            pred_pos_keys.add(key)
        if is_gold and pred_pos:
            tp += 1
        elif (not is_gold) and pred_pos:
            fp += 1
        elif is_gold and (not pred_pos):
            fn_reach += 1
        else:
            tn += 1

    fn_unreachable = len(unreachable_gold_keys)
    fn_e2e = fn_reach + fn_unreachable

    cand_metrics = _compute_binary_metrics_from_counts(tp, fp, fn_reach, tn)
    e2e_metrics = _compute_binary_metrics_from_counts(tp, fp, fn_e2e, tn)

    cand_ap = compute_average_precision(cand_scores, cand_labels, total_positives=len(reachable_gold_keys))
    e2e_ap = compute_average_precision(cand_scores, cand_labels, total_positives=total_gold_pos)

    cand_metrics["pr_auc_ap"] = cand_ap
    e2e_metrics["pr_auc_ap"] = e2e_ap
    e2e_metrics["unreachable_gold_positives_fn"] = fn_unreachable

    coverage = len(reachable_gold_keys) / total_gold_pos if total_gold_pos > 0 else 1.0

    # Stratified positive-relation recall (both end-to-end and candidate-restricted)
    strata_totals: Dict[str, int] = defaultdict(int)
    strata_reach: Dict[str, int] = defaultdict(int)
    strata_tp: Dict[str, int] = defaultdict(int)

    for key, gp in gold_map.items():
        is_reach = key in reachable_gold_keys
        is_hit = key in pred_pos_keys  # Note: unreachable keys are NEVER in pred_pos_keys!

        tags = []
        if "CAUSE" in gp.relation_types:
            tags.append("relation_CAUSE")
        if "PRECONDITION" in gp.relation_types:
            tags.append("relation_PRECONDITION")
        tags.append("within_sentence" if gp.is_within_sentence else "cross_sentence")
        tags.append("multi_mention_pair" if gp.is_multi_mention_pair else "single_mention_pair")
        if gp.min_sentence_distance >= 0:
            tags.append(_sentence_distance_bucket(gp.min_sentence_distance))
        if gp.min_subword_distance >= 0:
            tags.append(_subword_distance_bucket(gp.min_subword_distance))

        for tag in tags:
            strata_totals[tag] += 1
            if is_reach:
                strata_reach[tag] += 1
            if is_hit:
                strata_tp[tag] += 1

    stratified_recall: Dict[str, Dict] = {}
    for tag in sorted(strata_totals.keys()):
        tot = strata_totals[tag]
        rch = strata_reach[tag]
        hit = strata_tp[tag]
        stratified_recall[tag] = {
            "total_gold": tot,
            "reachable_gold": rch,
            "tp": hit,
            "coverage": rch / tot if tot else 0.0,
            "end_to_end_recall": hit / tot if tot else 0.0,
            "candidate_restricted_recall": hit / rch if rch else 0.0,
        }

    return {
        "aggregation": aggregation,
        "threshold": float(threshold),
        "num_unique_candidate_event_pairs": len(agg_preds),
        "num_total_gold_event_pairs": total_gold_pos,
        "num_reachable_gold_event_pairs": len(reachable_gold_keys),
        "num_unreachable_gold_event_pairs": fn_unreachable,
        "candidate_coverage": float(coverage),
        "end_to_end_recall_ceiling": float(coverage),
        "end_to_end": e2e_metrics,
        "candidate_restricted": cand_metrics,
        "stratified_recall": stratified_recall,
    }


def evaluate_mention_level_predictions(
    mention_predictions: Sequence[MentionPairPrediction],
    threshold: float = 0.50,
) -> Dict[str, float]:
    """Secondary diagnostic evaluation over individual ordered mention-level pairs."""
    tp = fp = fn = tn = 0
    scores: List[float] = []
    labels: List[int] = []
    for pred in mention_predictions:
        if pred.gold_label is None:
            raise ValueError("Mention-level evaluation requires gold_label on every MentionPairPrediction.")
        y = int(pred.gold_label)
        p = sigmoid(pred.logit)
        scores.append(p)
        labels.append(y)
        pred_pos = p >= threshold
        if y == 1 and pred_pos:
            tp += 1
        elif y == 0 and pred_pos:
            fp += 1
        elif y == 1 and not pred_pos:
            fn += 1
        else:
            tn += 1

    metrics = _compute_binary_metrics_from_counts(tp, fp, fn, tn)
    metrics["pr_auc_ap"] = compute_average_precision(scores, labels)
    metrics["num_mention_pairs"] = len(mention_predictions)
    metrics["threshold"] = float(threshold)
    return metrics


def select_best_threshold_on_dev(
    mention_predictions: Sequence[MentionPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    split_name: str = "internal_dev",
    aggregation: str = "mean_logit",
    candidate_thresholds: Optional[Sequence[float]] = None,
) -> Dict:
    """Select the classification threshold maximizing end-to-end event-level positive F1 on internal_dev.

    Strictly forbids running on ``held_out_eval`` to prevent evaluation leakage.
    Ties are broken deterministically in favor of the threshold closest to 0.50.
    """
    if split_name == "held_out_eval":
        raise ValueError("Threshold selection is strictly forbidden on held_out_eval!")

    agg_preds = aggregate_mention_predictions_to_event_pairs(
        mention_predictions, aggregation=aggregation
    )
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}
    total_gold_pos = len(gold_keys)

    if candidate_thresholds is None:
        # Combine uniform 0.05..0.95 grid with empirical quantiles of predicted probabilities
        grid = [round(0.05 * i, 4) for i in range(1, 20)]
        probs = [ep.probability for ep in agg_preds.values()]
        if probs:
            qs = np.quantile(probs, np.linspace(0.5, 0.995, 30)).tolist()
            grid.extend(round(float(q), 6) for q in qs)
        thresholds = sorted(set(t for t in grid if 0.0 < t < 1.0))
    else:
        thresholds = sorted(set(float(t) for t in candidate_thresholds))

    best_thr = 0.50
    best_f1 = -1.0
    best_stats: Dict = {}

    probs_arr = np.fromiter((ep.probability for ep in agg_preds.values()), dtype=np.float64, count=len(agg_preds))
    gold_arr = np.fromiter((1 if k in gold_keys else 0 for k in agg_preds.keys()), dtype=np.int64, count=len(agg_preds))
    # Sort descending once so each threshold reduces to a single O(log N) searchsorted lookup
    order = np.argsort(-probs_arr, kind="mergesort")
    p_desc = probs_arr[order]
    cum_tp = np.cumsum(gold_arr[order])
    p_asc = p_desc[::-1]
    n_cands = len(p_desc)

    for thr in thresholds:
        # Count elements with p >= thr using binary search on ascending array
        idx_first = int(np.searchsorted(p_asc, thr, side="left"))
        n_pred = n_cands - idx_first
        tp = int(cum_tp[n_pred - 1]) if n_pred > 0 else 0
        fp = n_pred - tp
        fn = total_gold_pos - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / total_gold_pos if total_gold_pos > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

        if (f1 > best_f1 + 1e-12) or (
            abs(f1 - best_f1) <= 1e-12 and abs(thr - 0.50) < abs(best_thr - 0.50)
        ):
            best_f1 = f1
            best_thr = thr
            best_stats = {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}

    return {
        "split": split_name,
        "aggregation": aggregation,
        "best_threshold": float(best_thr),
        "best_end_to_end_f1": float(best_f1),
        "best_stats": best_stats,
        "num_thresholds_evaluated": len(thresholds),
    }


def paired_bootstrap_event_f1(
    preds_model_a: Sequence[MentionPairPrediction],
    preds_model_b: Sequence[MentionPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    threshold_a: float = 0.50,
    threshold_b: float = 0.50,
    aggregation: str = "mean_logit",
    num_resamples: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Document-level paired bootstrap confidence interval for ``F1(model_b) - F1(model_a)``.

    Resamples whole documents with replacement to preserve within-document event correlation.
    Includes unreachable gold positives per document in the end-to-end F1 denominator.
    """
    agg_a = aggregate_mention_predictions_to_event_pairs(preds_model_a, aggregation=aggregation)
    agg_b = aggregate_mention_predictions_to_event_pairs(preds_model_b, aggregation=aggregation)

    # Partition gold keys and predictions by doc_id
    doc_ids_set: Set[str] = set()
    gold_by_doc: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for gp in gold_event_pairs:
        doc_ids_set.add(gp.doc_id)
        gold_by_doc[gp.doc_id].add((gp.src_event_id, gp.tgt_event_id))

    pred_a_by_doc: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for (did, s, t), ep in agg_a.items():
        doc_ids_set.add(did)
        if ep.probability >= threshold_a:
            pred_a_by_doc[did].add((s, t))

    pred_b_by_doc: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    for (did, s, t), ep in agg_b.items():
        doc_ids_set.add(did)
        if ep.probability >= threshold_b:
            pred_b_by_doc[did].add((s, t))

    doc_ids = sorted(doc_ids_set)
    n_docs = len(doc_ids)
    if n_docs == 0:
        raise ValueError("Cannot run paired bootstrap on 0 documents.")

    # Precompute per-document (tp, fp, gold_pos) arrays for O(num_resamples * n_docs) vectorized speed
    tp_a = np.zeros(n_docs, dtype=np.int64)
    fp_a = np.zeros(n_docs, dtype=np.int64)
    tp_b = np.zeros(n_docs, dtype=np.int64)
    fp_b = np.zeros(n_docs, dtype=np.int64)
    g_pos = np.zeros(n_docs, dtype=np.int64)

    for idx, did in enumerate(doc_ids):
        gk = gold_by_doc[did]
        pa = pred_a_by_doc[did]
        pb = pred_b_by_doc[did]
        g_pos[idx] = len(gk)
        tp_a[idx] = len(pa & gk)
        fp_a[idx] = len(pa - gk)
        tp_b[idx] = len(pb & gk)
        fp_b[idx] = len(pb - gk)

    def _f1(tp_v: float, fp_v: float, g_v: float) -> float:
        denom = 2.0 * tp_v + fp_v + (g_v - tp_v)
        return (2.0 * tp_v / denom) if denom > 0 else 0.0

    obs_f1_a = _f1(float(tp_a.sum()), float(fp_a.sum()), float(g_pos.sum()))
    obs_f1_b = _f1(float(tp_b.sum()), float(fp_b.sum()), float(g_pos.sum()))
    obs_diff = obs_f1_b - obs_f1_a

    rng = np.random.default_rng(seed)
    diffs = np.empty(num_resamples, dtype=np.float64)
    for r in range(num_resamples):
        idxs = rng.integers(0, n_docs, size=n_docs)
        g_s = float(g_pos[idxs].sum())
        fa = _f1(float(tp_a[idxs].sum()), float(fp_a[idxs].sum()), g_s)
        fb = _f1(float(tp_b[idxs].sum()), float(fp_b[idxs].sum()), g_s)
        diffs[r] = fb - fa

    alpha = 1.0 - confidence_level
    ci_low = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    # Two-sided bootstrap p-value against null diff == 0
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "num_documents": n_docs,
        "num_resamples": int(num_resamples),
        "confidence_level": float(confidence_level),
        "observed_f1_a": float(obs_f1_a),
        "observed_f1_b": float(obs_f1_b),
        "observed_diff_b_minus_a": float(obs_diff),
        "bootstrap_mean_diff": float(np.mean(diffs)),
        "bootstrap_std_diff": float(np.std(diffs, ddof=0)),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value_two_sided": p_two_sided,
    }
