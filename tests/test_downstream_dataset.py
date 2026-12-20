"""Unit and real-data tests for Stage 3 downstream directional candidate generation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.dataset import parse_document
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    build_downstream_for_document,
    build_downstream_split,
    load_downstream_jsonl_items,
    save_downstream_split,
)
from src.tokenization import align_document, load_distilroberta_tokenizer
from src.windowing import build_document_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_TRAIN = REPO_ROOT / "data" / "raw" / "maven_ere" / "MAVEN_ERE" / "train.jsonl"


@pytest.fixture(scope="module")
def tokenizer():
    return load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)


def _make_synthetic_coref_and_dual_doc() -> dict:
    # E1 has 2 coreferential mentions (M1a, M1b); E2 has 2 coreferential mentions (M2a, M2b);
    # E3 has 1 mention (M3).
    # E1 -> E2 has BOTH CAUSE and PRECONDITION (dual-labeled synthetic edge case -> single binary positive!).
    # E2 -> E3 has PRECONDITION.
    return {
        "id": "synth_ds_001",
        "title": "Downstream Synthetic Doc",
        "tokens": [
            ["The", "storm", "triggered", "flooding", "rapidly", "."],
            ["Later", "the", "cyclone", "worsened", "the", "flood", "and", "forced", "evacuation", "."],
        ],
        "sentences": [
            "The storm triggered flooding rapidly.",
            "Later the cyclone worsened the flood and forced evacuation.",
        ],
        "events": [
            {
                "id": "E1",
                "type": "Weather",
                "type_id": 1,
                "mention": [
                    {"id": "M1a", "trigger_word": "storm", "sent_id": 0, "offset": [1, 2]},
                    {"id": "M1b", "trigger_word": "cyclone", "sent_id": 1, "offset": [2, 3]},
                ],
            },
            {
                "id": "E2",
                "type": "Flood",
                "type_id": 2,
                "mention": [
                    {"id": "M2a", "trigger_word": "flooding", "sent_id": 0, "offset": [3, 4]},
                    {"id": "M2b", "trigger_word": "flood", "sent_id": 1, "offset": [5, 6]},
                ],
            },
            {
                "id": "E3",
                "type": "Removing",
                "type_id": 3,
                "mention": [
                    {"id": "M3", "trigger_word": "evacuation", "sent_id": 1, "offset": [8, 9]},
                ],
            },
        ],
        "causal_relations": {
            "CAUSE": [["E1", "E2"]],
            "PRECONDITION": [["E1", "E2"], ["E2", "E3"]],
        },
    }


def test_directional_pairs_coref_propagation_no_within_event_and_dual_label_dedup(tokenizer):
    doc = parse_document(_make_synthetic_coref_and_dual_doc(), split="train")
    td = align_document(doc, tokenizer)
    wins = build_document_windows(td, tokenizer, max_length=512, overlap_fraction=0.0)
    assert len(wins) == 1

    win_recs, gold_pairs = build_downstream_for_document(td, wins)
    assert len(win_recs) == 1
    rec = win_recs[0]

    # 5 mentions: E1(2), E2(2), E3(1).
    # Total ordered mention pairs excluding self & within-event:
    # 5*4 = 20 minus within-event (E1: 2*1=2, E2: 2*1=2) = 16 ordered pairs!
    assert len(rec.mentions) == 5
    assert len(rec.pairs) == 16
    assert len({p.pair_id for p in rec.pairs}) == 16

    # Assert NO self-pairs and NO within-event pairs
    for p in rec.pairs:
        assert p.src_idx != p.tgt_idx
        assert p.src_mention_id != p.tgt_mention_id
        assert p.src_event_id != p.tgt_event_id

    # E1 -> E2: 2*2 = 4 positive mention pairs, ALL dual-labeled ("CAUSE", "PRECONDITION") with binary label=1
    e1_to_e2 = [p for p in rec.pairs if p.src_event_id == "E1" and p.tgt_event_id == "E2"]
    e2_to_e1 = [p for p in rec.pairs if p.src_event_id == "E2" and p.tgt_event_id == "E1"]
    assert len(e1_to_e2) == 4
    assert all(p.label == 1 and p.relation_types == ("CAUSE", "PRECONDITION") for p in e1_to_e2)
    # Reverse direction E2 -> E1 must all be negative (label=0)!
    assert len(e2_to_e1) == 4
    assert all(p.label == 0 and p.relation_types == () for p in e2_to_e1)

    # E2 -> E3: 2*1 = 2 positive mention pairs (PRECONDITION)
    e2_to_e3 = [p for p in rec.pairs if p.src_event_id == "E2" and p.tgt_event_id == "E3"]
    e3_to_e2 = [p for p in rec.pairs if p.src_event_id == "E3" and p.tgt_event_id == "E2"]
    assert len(e2_to_e3) == 2
    assert all(p.label == 1 and p.relation_types == ("PRECONDITION",) for p in e2_to_e3)
    assert len(e3_to_e2) == 2
    assert all(p.label == 0 for p in e3_to_e2)

    # Gold event pairs: dual-labeled (E1, E2) counted ONCE in binary gold list -> 2 gold pairs total!
    assert len(gold_pairs) == 2
    gp_map = {(g.src_event_id, g.tgt_event_id): g for g in gold_pairs}
    assert gp_map[("E1", "E2")].relation_types == ("CAUSE", "PRECONDITION")
    assert gp_map[("E1", "E2")].is_reachable is True
    assert gp_map[("E1", "E2")].num_candidate_mention_pairs == 4
    assert gp_map[("E1", "E2")].is_multi_mention_pair is True
    assert gp_map[("E2", "E3")].num_candidate_mention_pairs == 2


def test_complete_trigger_visibility_and_unreachable_cross_window_relation(tokenizer):
    # Force E1 into window 0 and E3 into window 1, and place a multi-word E2 straddling the boundary!
    sent0 = ["Alpha", "storm", "hit"] + ["pad"] * 8 + ["massive", "catastrophe"] + ["pad"] * 8 + ["recovery", "began", "."]
    raw = {
        "id": "synth_unreach_001",
        "title": "Boundary & Cross-Window Test",
        "tokens": [sent0],
        "sentences": [" ".join(sent0)],
        "events": [
            {"id": "E1", "type": "W", "type_id": 1, "mention": [{"id": "M1", "trigger_word": "storm", "sent_id": 0, "offset": [1, 2]}]},
            {"id": "E2", "type": "D", "type_id": 2, "mention": [{"id": "M2", "trigger_word": "massive catastrophe", "sent_id": 0, "offset": [11, 13]}]},
            {"id": "E3", "type": "R", "type_id": 3, "mention": [{"id": "M3", "trigger_word": "recovery", "sent_id": 0, "offset": [21, 22]}]},
        ],
        "causal_relations": {
            "CAUSE": [["E1", "E2"]],
            "PRECONDITION": [["E1", "E3"]],
        },
    }
    doc = parse_document(raw, split="train")
    td = align_document(doc, tokenizer)
    # Choose max_length so content_length splits strictly inside M2 ("massive catastrophe")
    m2 = next(am for am in td.aligned_mentions if am.mention.mention_id == "M2")
    split_content = m2.subword_span[0] + 1
    wins = build_document_windows(td, tokenizer, max_length=split_content + 2, overlap_fraction=0.0)
    assert len(wins) >= 2

    win_recs, gold_pairs = build_downstream_for_document(td, wins)
    # M2 is partial in both windows -> NEVER appears in mentions or pairs!
    for rec in win_recs:
        assert all(m.mention_id != "M2" for m in rec.mentions)

    gp_map = {(g.src_event_id, g.tgt_event_id): g for g in gold_pairs}
    assert gp_map[("E1", "E2")].is_reachable is False
    assert gp_map[("E1", "E2")].unreachable_reason == "endpoint_partial_only"
    assert gp_map[("E1", "E3")].is_reachable is False
    assert gp_map[("E1", "E3")].unreachable_reason == "cross_window_split"


def test_reproducibility_and_no_label_leakage_in_model_facing_files(tokenizer, tmp_path):
    doc = parse_document(_make_synthetic_coref_and_dual_doc(), split="train")
    r1, g1 = build_downstream_split([doc], tokenizer, max_length=512, overlap_fraction=0.0)
    r2, g2 = build_downstream_split([doc], tokenizer, max_length=512, overlap_fraction=0.0)
    assert [x.to_model_facing_dict() for x in r1] == [x.to_model_facing_dict() for x in r2]
    assert g1 == g2

    meta = save_downstream_split("train", r1, g1, tmp_path)
    # Load model-facing ONLY (no labels)
    infer_items = load_downstream_jsonl_items(Path(meta["windows_file"]["path"]), labels_path=None)
    assert len(infer_items) == 1
    forbidden_keys = {"pair_labels", "pair_relation_types", "is_causal_participant", "causal_role", "event_type"}
    assert forbidden_keys.isdisjoint(set(infer_items[0].keys()))

    ds_infer = DownstreamCausalityDataset(infer_items, include_labels=False)
    assert "pair_labels" not in ds_infer[0]


@pytest.mark.skipif(not RAW_TRAIN.exists(), reason="Real MAVEN-ERE train.jsonl not available.")
def test_real_maven_ere_downstream_integration(tokenizer):
    docs = []
    with RAW_TRAIN.open("r", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            if raw.get("causal_relations", {}).get("CAUSE") and raw.get("causal_relations", {}).get("PRECONDITION"):
                docs.append(parse_document(raw, split="train"))
                if len(docs) == 3:
                    break
    win_recs, gold_pairs = build_downstream_split(docs, tokenizer, max_length=512, overlap_fraction=0.0)
    assert len(win_recs) >= 3
    assert len(gold_pairs) > 0
    for rec in win_recs:
        for p in rec.pairs:
            assert p.src_event_id != p.tgt_event_id
            assert p.label in (0, 1)
