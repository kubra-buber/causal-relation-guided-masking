"""Unit tests for causal relation coverage counting and span-aware masking feasibility."""

from __future__ import annotations

import pytest

from src.coverage import (
    compute_masking_budget_feasibility,
    compute_window_coverage_audit,
    max_complete_span_tokens,
)
from src.dataset import parse_document
from src.tokenization import align_document, load_distilroberta_tokenizer
from src.windowing import build_corpus_windows, round_half_up


@pytest.fixture(scope="module")
def tokenizer():
    return load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)


def test_round_half_up():
    assert round_half_up(0.0) == 0
    assert round_half_up(0.49) == 0
    assert round_half_up(0.5) == 1
    assert round_half_up(1.5) == 2
    assert round_half_up(2.5) == 3
    assert round_half_up(126 * 0.15) == 19  # 18.9 -> 19


def test_max_complete_span_tokens_disjoint_and_overlapping():
    # Disjoint spans: lengths 3, 4, 2 with budget 5 -> 3+2=5 exact!
    assert max_complete_span_tokens([(1, 4), (10, 14), (20, 22)], budget=5) == 5
    # Single span of length 3 cannot fit in budget 2 -> 0 (quantization gap vs token bound 2)
    assert max_complete_span_tokens([(1, 4)], budget=2) == 0
    # Overlapping spans: (1, 4) len 3 and (3, 6) len 3; union is 5 tokens -> fits budget 5!
    assert max_complete_span_tokens([(1, 4), (3, 6)], budget=5) == 5
    # With budget 4, can pick either (1,4) or (3,6) -> 3 tokens
    assert max_complete_span_tokens([(1, 4), (3, 6)], budget=4) == 3


def test_causal_relation_coverage_within_vs_cross_window(tokenizer):
    # Two sentences separated by padding words so E1 & E2 are in window 0,
    # E3 is in window 1, and E1->E2 is in common window while E2->E3 is split across windows!
    sent0 = ["Alpha", "storm", "triggered", "flood"] + ["pad"] * 12 + ["."]
    sent1 = ["Later", "recovery", "began"] + ["pad"] * 10 + ["."]
    raw = {
        "id": "cov_test_001",
        "title": "Coverage Counting Test",
        "tokens": [sent0, sent1],
        "sentences": [" ".join(sent0), " ".join(sent1)],
        "events": [
            {
                "id": "E1",
                "type": "Weather",
                "type_id": 1,
                "mention": [{"id": "M1", "trigger_word": "storm", "sent_id": 0, "offset": [1, 2]}],
            },
            {
                "id": "E2",
                "type": "Flood",
                "type_id": 2,
                "mention": [{"id": "M2", "trigger_word": "flood", "sent_id": 0, "offset": [3, 4]}],
            },
            {
                "id": "E3",
                "type": "Recovery",
                "type_id": 3,
                "mention": [{"id": "M3", "trigger_word": "recovery", "sent_id": 1, "offset": [1, 2]}],
            },
        ],
        "causal_relations": {
            "CAUSE": [["E1", "E2"]],
            "PRECONDITION": [["E2", "E3"]],
        },
    }
    doc = parse_document(raw, split="train")
    td = align_document(doc, tokenizer)

    # Window size ~20 forces sent0 into window 0 and sent1 into window 1
    wins, by_doc = build_corpus_windows([td], tokenizer, max_length=20, overlap_fraction=0.0)
    assert len(wins) == 2

    cov = compute_window_coverage_audit([td], wins, by_doc, max_length=20, overlap_fraction=0.0)
    assert cov["total_unique_causal_relations"] == 2
    assert cov["rels_both_in_common_window_count"] == 1  # E1->E2
    assert cov["rels_both_separate_never_common_count"] == 1  # E2->E3
    assert cov["rels_only_one_endpoint_visible_count"] == 0
    assert cov["within_sent_rels_common_window_frac"] == 1.0
    assert cov["cross_sent_rels_common_window_frac"] == 0.0
    assert cov["token_exposure_multiplier"] == pytest.approx(1.0)

    # Masking feasibility runs cleanly and satisfies invariants
    feas = compute_masking_budget_feasibility(
        wins, max_length=20, overlap_fraction=0.0, mlm_rate=0.15, causal_allocations=(0.50,)
    )
    assert len(feas) == 1
    row = feas[0]
    assert row["weighted_feasible_causal_span_frac_of_B"] <= row["weighted_feasible_causal_frac_of_B"] + 1e-9
    assert 0.0 <= row["weighted_feasible_causal_frac_of_B"] <= 1.0
