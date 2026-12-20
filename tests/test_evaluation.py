"""Unit tests for event-level coreference aggregation, metrics, threshold tuning, and bootstrap CI."""

from __future__ import annotations

import pytest

from src.downstream_dataset import GoldEventPair
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
    evaluate_event_level_predictions,
    evaluate_mention_level_predictions,
    paired_bootstrap_event_f1,
    select_best_threshold_on_dev,
)


def _make_gold(
    doc_id: str,
    src: str,
    tgt: str,
    rtypes: tuple[str, ...],
    reachable: bool = True,
    within: bool = True,
    sent_dist: int = 0,
    sub_dist: int = 5,
    multi: bool = False,
) -> GoldEventPair:
    return GoldEventPair(
        doc_id=doc_id,
        src_event_id=src,
        tgt_event_id=tgt,
        relation_types=rtypes,
        is_reachable=reachable,
        unreachable_reason="reachable" if reachable else "cross_window_split",
        num_candidate_mention_pairs=2 if (reachable and multi) else (1 if reachable else 0),
        is_within_sentence=within,
        min_sentence_distance=sent_dist,
        min_subword_distance=sub_dist,
        src_num_mentions=2 if multi else 1,
        tgt_num_mentions=1,
        is_multi_mention_pair=multi,
    )


def test_hand_calculated_metrics_unreachable_fn_and_aggregation():
    # Construct a small manually verifiable scenario:
    # Gold event pairs (3 total):
    #   G1: (d1, E1, E2) CAUSE, reachable (2 mention pairs with logits +2.0 and +0.0 -> mean +1.0 -> prob > 0.5 -> TP!)
    #   G2: (d1, E2, E3) PRECONDITION, reachable (1 mention pair with logit -1.0 -> prob < 0.5 -> FN_reachable!)
    #   G3: (d2, E1, E4) PRECONDITION, UNREACHABLE (no mention pair -> MUST be FN_unreachable in end-to-end!)
    # Reachable negative event pairs (2 total):
    #   N1: (d1, E2, E1) negative, logit +0.5 -> prob > 0.5 -> FP!
    #   N2: (d1, E3, E1) negative, logit -2.0 -> prob < 0.5 -> TN!
    gold = [
        _make_gold("d1", "E1", "E2", ("CAUSE",), reachable=True, within=True, multi=True),
        _make_gold("d1", "E2", "E3", ("PRECONDITION",), reachable=True, within=False, sent_dist=2, multi=False),
        _make_gold("d2", "E1", "E4", ("PRECONDITION",), reachable=False, within=False, sent_dist=8, multi=False),
    ]
    preds = [
        # Two mention pairs for G1 across coref / windows: mean logit = +1.0 (>0), max logit = +2.0
        MentionPairPrediction("d1", "E1", "E2", logit=2.0, pair_id="p1", gold_label=1),
        MentionPairPrediction("d1", "E1", "E2", logit=0.0, pair_id="p2", gold_label=1),
        # G2: logit = -1.0 (<0)
        MentionPairPrediction("d1", "E2", "E3", logit=-1.0, pair_id="p3", gold_label=1),
        # N1 (FP): logit = +0.5 (>0)
        MentionPairPrediction("d1", "E2", "E1", logit=0.5, pair_id="p4", gold_label=0),
        # N2 (TN): logit = -2.0 (<0)
        MentionPairPrediction("d1", "E3", "E1", logit=-2.0, pair_id="p5", gold_label=0),
    ]

    res = evaluate_event_level_predictions(preds, gold, threshold=0.50, aggregation="mean_logit")

    # Coverage: 2 / 3
    assert res["num_total_gold_event_pairs"] == 3
    assert res["num_reachable_gold_event_pairs"] == 2
    assert res["num_unreachable_gold_event_pairs"] == 1
    assert res["candidate_coverage"] == pytest.approx(2.0 / 3.0)

    # End-to-end counts: TP=1 (G1), FP=1 (N1), FN=2 (G2 + unreachable G3), TN=1 (N2)
    e2e = res["end_to_end"]
    assert (e2e["tp"], e2e["fp"], e2e["fn"], e2e["tn"]) == (1, 1, 2, 1)
    assert e2e["unreachable_gold_positives_fn"] == 1
    assert e2e["precision"] == pytest.approx(1.0 / 2.0)  # 0.5
    assert e2e["recall"] == pytest.approx(1.0 / 3.0)     # 0.3333...
    assert e2e["f1"] == pytest.approx(2.0 * 0.5 * (1.0 / 3.0) / (0.5 + 1.0 / 3.0))  # 0.4

    # Candidate-restricted counts: TP=1, FP=1, FN=1 (G2 only), TN=1
    cr = res["candidate_restricted"]
    assert (cr["tp"], cr["fp"], cr["fn"], cr["tn"]) == (1, 1, 1, 1)
    assert cr["precision"] == pytest.approx(0.5)
    assert cr["recall"] == pytest.approx(0.5)
    assert cr["f1"] == pytest.approx(0.5)

    # Exact hand-calculated Average Precision:
    # Ranked reachable event pairs by prob descending:
    #   1. G1 (logit +1.0, y=1): cum_tp=1, P=1/1=1.0
    #   2. N1 (logit +0.5, y=0): cum_tp=1, P=1/2=0.5
    #   3. G2 (logit -1.0, y=1): cum_tp=2, P=2/3
    #   4. N2 (logit -2.0, y=0): cum_tp=2, P=2/4=0.5
    # Candidate-restricted AP (denom=2): (1/2)*1.0 + (1/2)*(2/3) = 5/6
    # End-to-end AP (denom=3): (1/3)*1.0 + (1/3)*(2/3) = 5/9
    assert cr["pr_auc_ap"] == pytest.approx(5.0 / 6.0)
    assert e2e["pr_auc_ap"] == pytest.approx(5.0 / 9.0)

    # Stratified recall check
    assert res["stratified_recall"]["relation_CAUSE"]["end_to_end_recall"] == pytest.approx(1.0)
    assert res["stratified_recall"]["relation_PRECONDITION"]["end_to_end_recall"] == pytest.approx(0.0)
    assert res["stratified_recall"]["multi_mention_pair"]["end_to_end_recall"] == pytest.approx(1.0)

    # Mention-level diagnostic evaluation (5 mention pairs: p1=TP, p2=TP [prob 0.5 >= 0.5], p3=FN, p4=FP, p5=TN)
    mp = evaluate_mention_level_predictions(preds, threshold=0.50)
    assert (mp["tp"], mp["fp"], mp["fn"], mp["tn"]) == (2, 1, 1, 1)

    # Order invariance check: reversing prediction order yields BITWISE IDENTICAL metrics!
    res_rev = evaluate_event_level_predictions(list(reversed(preds)), list(reversed(gold)), threshold=0.50, aggregation="mean_logit")
    assert res == res_rev

    # Secondary max_logit aggregation test: if logits are +2.0 and -3.0, mean=-0.5 (<0) vs max=+2.0 (>0)
    preds_split = [
        MentionPairPrediction("d1", "E1", "E2", logit=2.0),
        MentionPairPrediction("d1", "E1", "E2", logit=-3.0),
    ]
    agg_mean = aggregate_mention_predictions_to_event_pairs(preds_split, aggregation="mean_logit")
    agg_max = aggregate_mention_predictions_to_event_pairs(preds_split, aggregation="max_logit")
    assert agg_mean[("d1", "E1", "E2")].aggregated_logit == pytest.approx(-0.5)
    assert agg_max[("d1", "E1", "E2")].aggregated_logit == pytest.approx(2.0)


def test_unreachable_positives_never_become_predicted_positives_even_at_threshold_zero():
    gold = [_make_gold("d_unreach", "E1", "E2", ("CAUSE",), reachable=False)]
    preds: list[MentionPairPrediction] = []
    res = evaluate_event_level_predictions(preds, gold, threshold=0.0)
    assert res["end_to_end"]["tp"] == 0
    assert res["end_to_end"]["fn"] == 1
    assert res["end_to_end"]["recall"] == 0.0


def test_threshold_selection_discipline_and_bootstrap_ci():
    gold = [_make_gold(f"d{i}", "E1", "E2", ("CAUSE",), reachable=True) for i in range(20)]
    preds_weak = []
    preds_strong = []
    for i in range(20):
        # Weak model: noisy logits around 0
        preds_weak.append(MentionPairPrediction(f"d{i}", "E1", "E2", logit=0.2 if i < 10 else -0.5))
        preds_weak.append(MentionPairPrediction(f"d{i}", "E2", "E1", logit=0.1 if i < 10 else -1.0))
        # Strong model: clear separation
        preds_strong.append(MentionPairPrediction(f"d{i}", "E1", "E2", logit=2.5))
        preds_strong.append(MentionPairPrediction(f"d{i}", "E2", "E1", logit=-2.5))

    # Threshold selection must forbid held_out_eval!
    with pytest.raises(ValueError, match="held_out_eval"):
        select_best_threshold_on_dev(preds_strong, gold, split_name="held_out_eval")

    thr_dev = select_best_threshold_on_dev(preds_strong, gold, split_name="internal_dev")
    assert thr_dev["best_end_to_end_f1"] == pytest.approx(1.0)

    # Paired document-level bootstrap CI: strong >> weak must yield CI strictly > 0 and small p-value
    boot = paired_bootstrap_event_f1(
        preds_model_a=preds_weak,
        preds_model_b=preds_strong,
        gold_event_pairs=gold,
        num_resamples=500,
        seed=42,
    )
    assert boot["observed_f1_b"] == pytest.approx(1.0)
    assert boot["observed_diff_b_minus_a"] > 0.3
    assert boot["ci_low"] > 0.0
    assert boot["p_value_two_sided"] < 0.01
    # Tie-safe AP sanity check
    assert compute_average_precision([0.5, 0.5], [1, 0]) == pytest.approx(0.5)
