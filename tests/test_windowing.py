"""Unit tests for deterministic windowing, boundary handling, and special-token exclusion."""

from __future__ import annotations

import pytest

from src.dataset import parse_document
from src.tokenization import align_document, load_distilroberta_tokenizer
from src.windowing import build_document_windows, compute_window_geometry


@pytest.fixture(scope="module")
def tokenizer():
    return load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)


def test_window_geometry_calculations():
    assert compute_window_geometry(128, 0.0) == (126, 0, 126)
    assert compute_window_geometry(256, 0.0) == (254, 0, 254)
    assert compute_window_geometry(512, 0.0) == (510, 0, 510)
    assert compute_window_geometry(128, 0.25) == (126, 32, 94)
    assert compute_window_geometry(256, 0.25) == (254, 64, 190)
    assert compute_window_geometry(512, 0.25) == (510, 128, 382)


def test_boundary_crossing_complete_vs_partial_and_special_tokens(tokenizer):
    # Construct a 30-word synthetic doc and window with max_length=16 (content_length=14)
    # Place a multi-word causal trigger straddling subword index 14 so it crosses the window boundary!
    words = [f"word{i}" for i in range(10)] + ["unprecedented", "catastrophe"] + [f"tail{i}" for i in range(12)]
    raw = {
        "id": "win_edge_001",
        "title": "Window Boundary Test",
        "tokens": [words],
        "sentences": [" ".join(words)],
        "events": [
            {
                "id": "E_EARLY",
                "type": "Start",
                "type_id": 1,
                "mention": [{"id": "M_EARLY", "trigger_word": "word1", "sent_id": 0, "offset": [1, 2]}],
            },
            {
                "id": "E_BOUNDARY",
                "type": "Disaster",
                "type_id": 2,
                "mention": [
                    {
                        "id": "M_BOUND",
                        "trigger_word": "unprecedented catastrophe",
                        "sent_id": 0,
                        "offset": [10, 12],
                    }
                ],
            },
            {
                "id": "E_LATE",
                "type": "End",
                "type_id": 3,
                "mention": [{"id": "M_LATE", "trigger_word": "tail10", "sent_id": 0, "offset": [22, 23]}],
            },
        ],
        "causal_relations": {
            "CAUSE": [["E_EARLY", "E_BOUNDARY"]],
            "PRECONDITION": [],
        },
    }
    doc = parse_document(raw, split="train")
    td = align_document(doc, tokenizer)

    # Pick max_length so content_length splits right inside M_BOUND's subword span!
    m_bound = next(am for am in td.aligned_mentions if am.mention.mention_id == "M_BOUND")
    b_start, b_end = m_bound.subword_span
    assert b_end - b_start >= 2
    split_content_len = b_start + 1  # cuts strictly inside [b_start, b_end)
    max_length = split_content_len + 2

    # 1. Non-overlapping windows: M_BOUND must be PARTIAL in win 0 and win 1, NEVER complete!
    wins_0 = build_document_windows(td, tokenizer, max_length=max_length, overlap_fraction=0.0)
    assert len(wins_0) >= 2
    # All document subwords covered exactly once (no truncation)
    covered_0 = sum(w.doc_subword_span[1] - w.doc_subword_span[0] for w in wins_0)
    assert covered_0 == len(td.input_ids)
    assert wins_0[0].doc_subword_span[0] == 0
    assert wins_0[-1].doc_subword_span[1] == len(td.input_ids)

    for w in wins_0:
        assert w.seq_len <= max_length
        assert w.input_ids[0] == tokenizer.cls_token_id
        assert w.input_ids[-1] == tokenizer.sep_token_id
        assert w.special_tokens_mask[0] == 1
        assert w.special_tokens_mask[-1] == 1
        # Special tokens NEVER in eligible_positions or trigger sets
        assert 0 not in w.eligible_positions
        assert (w.seq_len - 1) not in w.eligible_positions
        assert set(w.all_event_positions).issubset(set(w.eligible_positions))
        assert set(w.causal_event_positions).isdisjoint(set(w.other_event_positions))

    # M_BOUND is partial in window 0 and excluded from causal_event_positions!
    assert any(pm.mention_id == "M_BOUND" for pm in wins_0[0].partial_mentions)
    assert not any(cm.mention_id == "M_BOUND" for cm in wins_0[0].complete_mentions)
    assert len(wins_0[0].partial_causal_positions) > 0
    assert set(wins_0[0].partial_causal_positions).isdisjoint(set(wins_0[0].causal_event_positions))

    # 2. Overlapping windows (25%): M_BOUND becomes COMPLETE in window 1!
    wins_25 = build_document_windows(td, tokenizer, max_length=max_length, overlap_fraction=0.25)
    assert any(
        any(cm.mention_id == "M_BOUND" for cm in w.complete_mentions)
        for w in wins_25
    )

    # 3. Deterministic: identical outputs on repeat call
    wins_0_repeat = build_document_windows(td, tokenizer, max_length=max_length, overlap_fraction=0.0)
    assert [w.to_compact_dict() for w in wins_0] == [w.to_compact_dict() for w in wins_0_repeat]
