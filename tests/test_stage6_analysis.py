"""Focused automated unit tests for Stage 6 comparative analysis and fairness controls."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml

from scripts.run_stage6 import _probe_initial_head_and_encoder_hashes
from src.dataset import Event, EventMention, ParsedDocument
from src.downstream_dataset import GoldEventPair
from src.evaluation import (
    EventPairPrediction,
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
)
from src.stage6_analysis import (
    compute_directional_discrimination,
    compute_overlapping_and_waterfall_fn_analysis,
    compute_participant_group_fpr_and_matched_edge_metrics,
    extract_qualitative_paired_examples,
    paired_bootstrap_f1_and_ap,
    validate_and_align_event_predictions,
)


def _make_toy_doc_and_gold():
    """Toy document with 4 events:
      - E1 (causal participant, sent 0, word 1)
      - E2 (causal participant, sent 2, word 20)
      - E3 (causal participant, sent 2, word 25)
      - E4 (non-causal event, sent 0, word 5)
    Gold directed causal edges:
      - E1 -> E2 (forward, cross-sentence, CAUSE)
      - E3 -> E1 (backward, cross-sentence, PRECONDITION, multi-mention via E3 having 2 mentions)
      - E2 -> E3 AND E3 -> E2? No, keep E2 -> E3 unreachable or let's make E2 -> E3 gold unreachable!
    """
    m1 = EventMention(doc_id="D1", event_id="E1", mention_id="m1", event_type="Disaster", event_type_id=1, sent_id=0, trigger_word="storm", word_offset=(1, 2), doc_word_offset=(1, 2), is_causal_participant=True, causal_role="both", participates_in_cause=True, participates_in_precondition=True)
    m2 = EventMention(doc_id="D1", event_id="E2", mention_id="m2", event_type="Disaster", event_type_id=1, sent_id=2, trigger_word="flood", word_offset=(2, 3), doc_word_offset=(20, 21), is_causal_participant=True, causal_role="target", participates_in_cause=True, participates_in_precondition=False)
    m3a = EventMention(doc_id="D1", event_id="E3", mention_id="m3a", event_type="Weather", event_type_id=2, sent_id=2, trigger_word="rain", word_offset=(7, 8), doc_word_offset=(25, 26), is_causal_participant=True, causal_role="source", participates_in_cause=False, participates_in_precondition=True)
    m3b = EventMention(doc_id="D1", event_id="E3", mention_id="m3b", event_type="Weather", event_type_id=2, sent_id=3, trigger_word="rainfall", word_offset=(1, 2), doc_word_offset=(35, 36), is_causal_participant=True, causal_role="source", participates_in_cause=False, participates_in_precondition=True)
    m4 = EventMention(doc_id="D1", event_id="E4", mention_id="m4", event_type="Statement", event_type_id=3, sent_id=0, trigger_word="report", word_offset=(5, 6), doc_word_offset=(5, 6), is_causal_participant=False, causal_role="neither", participates_in_cause=False, participates_in_precondition=False)

    events = {
        "E1": Event(doc_id="D1", event_id="E1", event_type="Disaster", event_type_id=1, mentions=[m1], is_causal_participant=True, causal_role="both", participates_in_cause=True, participates_in_precondition=True),
        "E2": Event(doc_id="D1", event_id="E2", event_type="Disaster", event_type_id=1, mentions=[m2], is_causal_participant=True, causal_role="target", participates_in_cause=True, participates_in_precondition=False),
        "E3": Event(doc_id="D1", event_id="E3", event_type="Weather", event_type_id=2, mentions=[m3a, m3b], is_causal_participant=True, causal_role="source", participates_in_cause=False, participates_in_precondition=True),
        "E4": Event(doc_id="D1", event_id="E4", event_type="Statement", event_type_id=3, mentions=[m4], is_causal_participant=False, causal_role="neither", participates_in_cause=False, participates_in_precondition=False),
    }
    sents = [
        ["A", "storm", "led", "to", "a", "report", "."],
        ["Later", "things", "worsened", "."],
        ["The", "heavy", "flood", "followed", "after", "intense", "heavy", "rain", "."],
        ["More", "rainfall", "continued", "."],
    ]
    flat = [tok for s in sents for tok in s]
    offsets = []
    cur = 0
    for s in sents:
        offsets.append((cur, cur + len(s)))
        cur += len(s)

    doc = ParsedDocument(
        doc_id="D1",
        title="Toy Storm",
        split="internal_dev",
        sentences_tokens=sents,
        sentences_text=[
            "A storm led to a report.",
            "Later things worsened.",
            "The heavy flood followed after intense heavy rain.",
            "More rainfall continued.",
        ],
        flat_words=flat,
        sentence_word_offsets=offsets,
        events=events,
        mentions=[m1, m2, m3a, m3b, m4],
        causal_relations=[],
    )
    gold = [
        GoldEventPair("D1", "E1", "E2", ("CAUSE",), True, None, 1, False, 2, 19, 1, 1, False),
        GoldEventPair("D1", "E3", "E1", ("PRECONDITION",), True, None, 2, False, 2, 24, 2, 1, True),
        # Unreachable gold positive (not present in agg_preds)
        GoldEventPair("D1", "E2", "E3", ("PRECONDITION",), False, "cross_window", 0, True, 0, 5, 1, 2, True),
    ]
    return [doc], gold


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def test_equal_initial_pair_head_and_stage5_provenance_across_M0_M4():
    s5_manifest = json.loads(Path("reports/stage5/checkpoint_manifest.json").read_text(encoding="utf-8"))
    ckpts = {
        "M0": "distilroberta-base",
        "M1": "checkpoints/stage5/M1/seed42",
        "M2": "checkpoints/stage5/M2/seed42",
        "M3": "checkpoints/stage5/M3/seed42",
        "M4": "checkpoints/stage5/M4/seed42",
    }
    head_shas = set()
    enc_shas = set()
    for c, path in ckpts.items():
        probe = _probe_initial_head_and_encoder_hashes(path, seed=42, mlp_hidden=256, mlp_dropout=0.1)
        head_shas.add(probe["init_pair_head_sha256"])
        enc_shas.add(probe["loaded_encoder_no_pooler_sha256"])
        if c == "M0":
            assert probe["loaded_encoder_no_pooler_sha256"] == s5_manifest["starting_encoder_state_sha256"]
        else:
            expected = s5_manifest["checkpoints"][c]["transfer_verification"]["reloaded_encoder_state_sha256"]
            assert probe["loaded_encoder_no_pooler_sha256"] == expected

    # All 5 models must share identical initial MLP head weights while having 5 distinct encoders
    assert len(head_shas) == 1
    assert len(enc_shas) == 5


def test_candidate_alignment_passes_and_detects_mismatch():
    p_a = [
        MentionPairPrediction("D1", "E1", "E2", 1.0, "p1", 1),
        MentionPairPrediction("D1", "E2", "E1", -1.0, "p2", 0),
    ]
    p_b = [
        MentionPairPrediction("D1", "E2", "E1", -0.5, "p2", 0),
        MentionPairPrediction("D1", "E1", "E2", 1.5, "p1", 1),
    ]
    agg, keys = validate_and_align_event_predictions({"M0": p_a, "M1": p_b})
    assert keys == [("D1", "E1", "E2"), ("D1", "E2", "E1")]
    assert set(agg["M0"].keys()) == set(agg["M1"].keys())

    with pytest.raises(ValueError, match="Candidate event-pair set mismatch"):
        validate_and_align_event_predictions({"M0": p_a, "M1": p_a[:1]})


def test_participant_group_fpr_denominators_and_matched_subset():
    docs, gold = _make_toy_doc_and_gold()
    # Add a second non-causal event E5 so Group 0 (neither causal) is non-empty!
    m5 = EventMention(doc_id="D1", event_id="E5", mention_id="m5", event_type="Time", event_type_id=4, sent_id=1, trigger_word="later", word_offset=(0, 1), doc_word_offset=(8, 9), is_causal_participant=False, causal_role="neither", participates_in_cause=False, participates_in_precondition=False)
    docs[0].events["E5"] = Event(doc_id="D1", event_id="E5", event_type="Time", event_type_id=4, mentions=[m5], is_causal_participant=False, causal_role="neither", participates_in_cause=False, participates_in_precondition=False)
    docs[0].mentions.append(m5)

    # Candidate pairs:
    # Positives (reachable): E1->E2 (p=0.90, TP), E3->E1 (p=0.30, FN)
    # Negatives:
    #   Group 2 (both causal): E2->E1 (reverse of gold E1->E2! p=0.80 -> FP), E1->E3 (reverse of gold E3->E1! p=0.20 -> TN), E3->E2 (p=0.10 -> TN)
    #   Group 1 (one causal):  E1->E4 (p=0.70 -> FP), E4->E1 (p=0.10 -> TN)
    #   Group 0 (neither):     E4->E5 (p=0.60 -> FP), E5->E4 (p=0.05 -> TN)
    mp = [
        MentionPairPrediction("D1", "E1", "E2", _logit(0.90), "1", 1),
        MentionPairPrediction("D1", "E3", "E1", _logit(0.30), "2", 1),
        MentionPairPrediction("D1", "E2", "E1", _logit(0.80), "3", 0),
        MentionPairPrediction("D1", "E1", "E3", _logit(0.20), "4", 0),
        MentionPairPrediction("D1", "E3", "E2", _logit(0.10), "5", 0),
        MentionPairPrediction("D1", "E1", "E4", _logit(0.70), "6", 0),
        MentionPairPrediction("D1", "E4", "E1", _logit(0.10), "7", 0),
        MentionPairPrediction("D1", "E4", "E5", _logit(0.60), "8", 0),
        MentionPairPrediction("D1", "E5", "E4", _logit(0.05), "9", 0),
    ]
    agg = aggregate_mention_predictions_to_event_pairs(mp)
    res = compute_participant_group_fpr_and_matched_edge_metrics(agg, gold, docs, threshold=0.50)

    assert res["total_eligible_negatives"] == 7
    g0 = res["groups"]["group_0_neither_causal"]
    g1 = res["groups"]["group_1_one_causal"]
    g2 = res["groups"]["group_2_both_causal"]

    assert g0["n_eligible_negatives"] == 2 and g0["fp_dev_thr"] == 1
    assert g0["fpr_dev_thr"] == pytest.approx(0.50)
    assert g1["n_eligible_negatives"] == 2 and g1["fp_dev_thr"] == 1
    assert g1["fpr_dev_thr"] == pytest.approx(0.50)
    # Group 2 MUST include reversed-direction negatives E2->E1 and E1->E3 (total 3 negatives, 1 FP)!
    assert g2["n_eligible_negatives"] == 3 and g2["fp_dev_thr"] == 1
    assert g2["fpr_dev_thr"] == pytest.approx(1.0 / 3.0)

    # Participant-matched subset: 2 reachable gold positives vs 3 Group-2 negatives
    pm = res["participant_matched_subset"]
    assert pm["n_reachable_gold_positives"] == 2
    assert pm["n_group2_negatives"] == 3
    assert pm["tp"] == 1 and pm["fp"] == 1 and pm["fn"] == 1 and pm["tn"] == 2
    assert pm["f1"] == pytest.approx(0.50)
    # Scores: pos=[0.90, 0.30], neg=[0.80, 0.20, 0.10] -> AUROC: 0.90 beats 3/3, 0.30 beats 2/3 -> 5/6
    assert pm["auroc"] == pytest.approx(5.0 / 6.0)


def test_directional_discrimination_and_bidirectional_exclusion():
    docs, gold = _make_toy_doc_and_gold()
    # Make E1->E2 reachable with eligible reverse E2->E1 (fwd 0.90 > rev 0.80, rev FP!)
    # Make E3->E1 reachable with eligible reverse E1->E3 (fwd 0.30 < rev 0.40, wrong direction, rev TN!)
    # Add a bidirectional gold pair E4->E1 & E1->E4 to verify it is excluded from negative-reverse denominator
    gold_with_bi = list(gold) + [
        GoldEventPair("D1", "E1", "E4", ("CAUSE",), True, None, 1, True, 0, 4, 1, 1, False),
        GoldEventPair("D1", "E4", "E1", ("CAUSE",), True, None, 1, True, 0, 4, 1, 1, False),
    ]
    mp = [
        MentionPairPrediction("D1", "E1", "E2", _logit(0.90), "1", 1),
        MentionPairPrediction("D1", "E2", "E1", _logit(0.80), "2", 0),
        MentionPairPrediction("D1", "E3", "E1", _logit(0.30), "3", 1),
        MentionPairPrediction("D1", "E1", "E3", _logit(0.40), "4", 0),
        MentionPairPrediction("D1", "E1", "E4", _logit(0.85), "5", 1),
        MentionPairPrediction("D1", "E4", "E1", _logit(0.75), "6", 1),
    ]
    agg = aggregate_mention_predictions_to_event_pairs(mp)
    dd = compute_directional_discrimination(agg, gold_with_bi, threshold=0.50)

    assert dd["n_total_gold"] == 5
    assert dd["n_reachable_gold"] == 4
    assert dd["n_bidirectional_gold"] == 2
    assert dd["n_eligible_reverse_negatives"] == 2
    assert dd["correct_direction_count"] == 1
    assert dd["correct_direction_rank_rate"] == pytest.approx(0.50)
    assert dd["reverse_fp_dev_thr"] == 1
    assert dd["reverse_fpr_dev_thr"] == pytest.approx(0.50)


def test_overlapping_vs_mutually_exclusive_fn_strata():
    docs, gold = _make_toy_doc_and_gold()
    # E1->E2 predicted TP (0.90); E3->E1 predicted FN (0.20, backward + cross-sentence + multi-mention);
    # E2->E3 unreachable FN (within-sentence + multi-mention).
    mp = [
        MentionPairPrediction("D1", "E1", "E2", _logit(0.90), "1", 1),
        MentionPairPrediction("D1", "E3", "E1", _logit(0.20), "2", 1),
    ]
    agg = aggregate_mention_predictions_to_event_pairs(mp)
    res = compute_overlapping_and_waterfall_fn_analysis(agg, gold, docs, threshold=0.50)

    assert res["total_fn"] == 2
    # Overlapping counts: E3->E1 is counted in BOTH backward_order AND cross_sentence AND multi_mention_pair!
    ov = res["overlapping_fn_strata"]
    assert ov["cross_sentence"]["fn"] == 1
    assert ov["backward_order"]["fn"] == 1
    assert ov["multi_mention_pair"]["fn"] == 2
    assert ov["unreachable_cross_window"]["fn"] == 1
    # Waterfall counts: E3->E1 goes ONLY to backward_order_fn, NOT short_cross_sentence_fn!
    wf = res["mutually_exclusive_waterfall_fn_counts"]
    assert wf.get("backward_order_fn", 0) == 1
    assert wf.get("unreachable_cross_window", 0) == 1
    assert wf.get("short_cross_sentence_fn", 0) == 0
    assert sum(wf.values()) == res["total_fn"]


def test_paired_bootstrap_f1_and_ap_exactness_and_reproducibility():
    # Two documents with ties and an unreachable gold positive
    gold = [
        GoldEventPair("D1", "E1", "E2", ("CAUSE",), True, None, 1, True, 0, 2, 1, 1, False),
        GoldEventPair("D1", "E2", "E3", ("CAUSE",), False, "cross_window", 0, True, 0, 2, 1, 1, False),  # unreachable
        GoldEventPair("D2", "E1", "E2", ("CAUSE",), True, None, 1, True, 0, 2, 1, 1, False),
    ]
    preds_a = [
        MentionPairPrediction("D1", "E1", "E2", _logit(0.70), "1", 1),
        MentionPairPrediction("D1", "E2", "E1", _logit(0.70), "2", 0),  # tie!
        MentionPairPrediction("D2", "E1", "E2", _logit(0.40), "3", 1),
        MentionPairPrediction("D2", "E2", "E1", _logit(0.20), "4", 0),
    ]
    preds_b = [
        MentionPairPrediction("D1", "E1", "E2", _logit(0.90), "1", 1),
        MentionPairPrediction("D1", "E2", "E1", _logit(0.10), "2", 0),
        MentionPairPrediction("D2", "E1", "E2", _logit(0.80), "3", 1),
        MentionPairPrediction("D2", "E2", "E1", _logit(0.20), "4", 0),
    ]

    r1 = paired_bootstrap_f1_and_ap(preds_a, preds_b, gold, 0.50, 0.50, num_resamples=200, seed=42)
    r2 = paired_bootstrap_f1_and_ap(preds_a, preds_b, gold, 0.50, 0.50, num_resamples=200, seed=42)
    assert r1 == r2

    # Check exact observed AP against Stage 3's compute_average_precision (including unreachable gold!)
    agg_a = aggregate_mention_predictions_to_event_pairs(preds_a)
    agg_b = aggregate_mention_predictions_to_event_pairs(preds_b)
    gkeys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in gold}
    ref_ap_a = compute_average_precision([v.probability for v in agg_a.values()], [1 if k in gkeys else 0 for k in agg_a], total_positives=3)
    ref_ap_b = compute_average_precision([v.probability for v in agg_b.values()], [1 if k in gkeys else 0 for k in agg_b], total_positives=3)
    assert r1["ap_a"] == pytest.approx(ref_ap_a, abs=1e-12)
    assert r1["ap_b"] == pytest.approx(ref_ap_b, abs=1e-12)
    assert r1["f1_diff_pp"] == pytest.approx(100.0 * (r1["f1_b"] - r1["f1_a"]), abs=1e-4)
    assert r1["ap_diff_pp"] == pytest.approx(100.0 * (ref_ap_b - ref_ap_a), abs=1e-4)
    assert r1["f1_diff_b_minus_a"] > 0.0 and r1["ap_diff_b_minus_a"] > 0.0


def test_qualitative_paired_examples_handles_absent_categories():
    docs, gold = _make_toy_doc_and_gold()
    # Identical predictions across all 5 conditions -> zero disagreements (must NOT fabricate examples!)
    base_mp = [
        MentionPairPrediction("D1", "E1", "E2", _logit(0.90), "1", 1),
        MentionPairPrediction("D1", "E2", "E1", _logit(0.10), "2", 0),
    ]
    agg = aggregate_mention_predictions_to_event_pairs(base_mp)
    agg_all = {c: agg for c in ("M0", "M1", "M2", "M3", "M4")}
    thrs = {c: 0.50 for c in ("M0", "M1", "M2", "M3", "M4")}
    qual = extract_qualitative_paired_examples(agg_all, thrs, gold, docs, per_category=2)
    assert all(cnt == 0 for cnt in qual["category_total_counts"].values())
    assert all(len(exs) == 0 for exs in qual["sampled_examples"].values())


def test_stage6_config_and_scripts_never_load_held_out_eval():
    cfg_raw = yaml.safe_load(Path("configs/stage6.yaml").read_text(encoding="utf-8"))
    for k, v in cfg_raw.get("inputs", {}).items():
        assert "held_out" not in str(k).lower()
        assert "held_out" not in str(v).lower()
    for script in ("scripts/analyze_stage6.py", "src/stage6_analysis.py", "src/stage6_plotting.py"):
        text = Path(script).read_text(encoding="utf-8")
        assert "held_out_eval" not in text
