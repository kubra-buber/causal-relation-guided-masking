"""Unit tests for MAVEN-ERE annotation parsing, validation, and deterministic splitting."""

from __future__ import annotations

import pytest

from src.dataset import (
    assert_splits_disjoint,
    create_deterministic_splits,
    parse_document,
)


def _make_synthetic_raw_doc() -> dict:
    return {
        "id": "synth_doc_001",
        "title": "Synthetic Test Document",
        "tokens": [
            ["Heavy", "rain", "caused", "severe", "flooding", "."],
            ["The", "flood", "damaged", "bridges", "and", "forced", "evacuations", "."],
        ],
        "sentences": [
            "Heavy rain caused severe flooding.",
            "The flood damaged bridges and forced evacuations.",
        ],
        "events": [
            {
                "id": "E1",
                "type": "Precipitation",
                "type_id": 1,
                "mention": [
                    {
                        "id": "M1",
                        "trigger_word": "Heavy rain",
                        "sent_id": 0,
                        "offset": [0, 2],
                    }
                ],
            },
            {
                "id": "E2",
                "type": "Catastrophe",
                "type_id": 2,
                "mention": [
                    {
                        "id": "M2a",
                        "trigger_word": "flooding",
                        "sent_id": 0,
                        "offset": [4, 5],
                    },
                    {
                        "id": "M2b",
                        "trigger_word": "flood",
                        "sent_id": 1,
                        "offset": [1, 2],
                    },
                ],
            },
            {
                "id": "E3",
                "type": "Damaging",
                "type_id": 3,
                "mention": [
                    {
                        "id": "M3",
                        "trigger_word": "damaged",
                        "sent_id": 1,
                        "offset": [2, 3],
                    }
                ],
            },
            {
                "id": "E4",
                "type": "Removing",
                "type_id": 4,
                "mention": [
                    {
                        "id": "M4",
                        "trigger_word": "evacuations",
                        "sent_id": 1,
                        "offset": [6, 7],
                    }
                ],
            },
        ],
        "causal_relations": {
            "CAUSE": [["E1", "E2"]],
            "PRECONDITION": [["E2", "E3"]],
        },
    }


def test_parse_event_to_mention_and_causal_propagation():
    doc = parse_document(_make_synthetic_raw_doc(), split="train")
    assert doc.issues == []
    assert len(doc.events) == 4
    assert len(doc.mentions) == 5
    assert len(doc.causal_relations) == 2

    # Sentence-to-document offset mapping: sent 0 has 6 words, sent 1 starts at 6
    assert doc.sentence_word_offsets == [(0, 6), (6, 14)]
    m_by_id = {m.mention_id: m for m in doc.mentions}
    assert m_by_id["M1"].doc_word_offset == (0, 2)
    assert m_by_id["M2a"].doc_word_offset == (4, 5)
    assert m_by_id["M2b"].doc_word_offset == (7, 8)
    assert m_by_id["M3"].doc_word_offset == (8, 9)
    assert m_by_id["M4"].doc_word_offset == (12, 13)

    # Directional endpoint metadata and propagation across coreferential mentions
    assert doc.events["E1"].is_causal_participant is True
    assert doc.events["E1"].causal_role == "source"
    assert doc.events["E1"].participates_in_cause is True
    assert doc.events["E1"].participates_in_precondition is False

    # E2 is target of CAUSE(E1, E2) and source of PRECONDITION(E2, E3) -> "both"
    assert doc.events["E2"].is_causal_participant is True
    assert doc.events["E2"].causal_role == "both"
    assert doc.events["E2"].participates_in_cause is True
    assert doc.events["E2"].participates_in_precondition is True
    # Propagated to BOTH coreferential mentions M2a and M2b
    assert m_by_id["M2a"].is_causal_participant is True
    assert m_by_id["M2a"].causal_role == "both"
    assert m_by_id["M2b"].is_causal_participant is True
    assert m_by_id["M2b"].causal_role == "both"

    assert doc.events["E3"].is_causal_participant is True
    assert doc.events["E3"].causal_role == "target"
    assert doc.events["E3"].participates_in_precondition is True

    assert doc.events["E4"].is_causal_participant is False
    assert doc.events["E4"].causal_role == "neither"
    assert m_by_id["M4"].is_causal_participant is False


def test_parse_reports_invalid_and_unresolved_annotations():
    raw = _make_synthetic_raw_doc()
    # Add an unresolved relation endpoint, a duplicate relation, a bad offset, and a text mismatch
    raw["causal_relations"]["CAUSE"].append(["E1", "E_MISSING"])
    raw["causal_relations"]["CAUSE"].append(["E1", "E2"])  # duplicate
    raw["events"][0]["mention"].append(
        {"id": "M_BAD_SENT", "trigger_word": "x", "sent_id": 99, "offset": [0, 1]}
    )
    raw["events"][0]["mention"].append(
        {"id": "M_BAD_OFF", "trigger_word": "x", "sent_id": 0, "offset": [4, 20]}
    )
    raw["events"][3]["mention"][0]["trigger_word"] = "WRONG_TEXT"

    doc = parse_document(raw, split="train")
    issue_types = {i.issue_type for i in doc.issues}
    assert "unresolved_relation_endpoint" in issue_types
    assert "duplicate_causal_relation" in issue_types
    assert "invalid_sent_id" in issue_types
    assert "out_of_bounds_offset" in issue_types
    assert "trigger_text_mismatch" in issue_types
    # Duplicate relation deduplicated cleanly
    assert len(doc.causal_relations) == 2


def test_parse_rejects_unlabeled_test_document():
    raw_test = {
        "id": "test_1",
        "title": "Test",
        "tokens": [["Hello", "world", "."]],
        "sentences": ["Hello world."],
        "event_mentions": [],
    }
    with pytest.raises(ValueError, match="lacks 'events' field"):
        parse_document(raw_test, split="test")


def test_deterministic_splits_disjoint_and_reproducible():
    train_ids = [f"tr_{i:04d}" for i in range(100)]
    valid_ids = [f"va_{i:04d}" for i in range(25)]

    s1 = create_deterministic_splits(train_ids, valid_ids, train_fraction=0.9, seed=42)
    s2 = create_deterministic_splits(
        list(reversed(train_ids)), list(reversed(valid_ids)), train_fraction=0.9, seed=42
    )
    assert s1 == s2
    assert len(s1["train"]) == 90
    assert len(s1["internal_dev"]) == 10
    assert len(s1["held_out_eval"]) == 25
    assert_splits_disjoint(s1)

    # Disjointness assertion catches leakage
    bad_splits = {
        "train": ["a", "b"],
        "internal_dev": ["b", "c"],
        "held_out_eval": ["d"],
    }
    with pytest.raises(AssertionError, match="overlap"):
        assert_splits_disjoint(bad_splits)
