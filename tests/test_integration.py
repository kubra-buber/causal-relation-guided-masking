"""End-to-end integration test on a real MAVEN-ERE training document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.coverage import compute_masking_budget_feasibility, compute_window_coverage_audit
from src.dataset import load_split_manifests, parse_document
from src.tokenization import align_document, load_distilroberta_tokenizer
from src.windowing import build_document_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_TRAIN = REPO_ROOT / "data" / "raw" / "maven_ere" / "MAVEN_ERE" / "train.jsonl"
SPLITS_DIR = REPO_ROOT / "data" / "splits"


@pytest.mark.skipif(not RAW_TRAIN.exists(), reason="Real MAVEN-ERE train.jsonl not available.")
def test_end_to_end_real_maven_ere_document():
    # Pick the first real document in the official train split that has causal relations
    raw_doc = None
    with RAW_TRAIN.open("r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("causal_relations", {}).get("CAUSE") and d.get("causal_relations", {}).get("PRECONDITION"):
                raw_doc = d
                break
    assert raw_doc is not None

    # 1. Parse
    doc = parse_document(raw_doc, split="train")
    assert doc.issues == []
    assert len(doc.events) > 0
    assert len(doc.mentions) >= len(doc.events)
    assert len(doc.causal_relations) > 0

    # Verify every causal mention belongs to a causal event and has a valid directional role
    for m in doc.mentions:
        ev = doc.events[m.event_id]
        assert m.is_causal_participant == ev.is_causal_participant
        assert m.causal_role == ev.causal_role
        if m.is_causal_participant:
            assert m.causal_role in {"source", "target", "both"}
        else:
            assert m.causal_role == "neither"

    # 2. Tokenize & align with fast DistilRoBERTa-base
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    td = align_document(doc, tokenizer)
    assert td.alignment_issues == []
    assert len(td.aligned_mentions) == len(doc.mentions)
    assert td.causal_event_subwords.isdisjoint(td.other_event_subwords)
    assert (td.causal_event_subwords | td.other_event_subwords) == td.all_event_subwords

    # Verify decoded subword spans match original trigger words (normalized whitespace)
    for am in td.aligned_mentions:
        assert am.decoded_text.replace(" ", "") == am.mention.trigger_word.replace(" ", "")

    # 3. Window construction at L=256 (O=0% and O=25%)
    wins_0 = build_document_windows(td, tokenizer, max_length=256, overlap_fraction=0.0)
    wins_25 = build_document_windows(td, tokenizer, max_length=256, overlap_fraction=0.25)
    assert len(wins_0) >= 1
    assert sum(w.num_eligible_tokens for w in wins_0) == len(td.input_ids)
    assert sum(w.num_eligible_tokens for w in wins_25) >= len(td.input_ids)

    for w in wins_0 + wins_25:
        assert w.seq_len <= 256
        assert w.input_ids[0] == tokenizer.cls_token_id
        assert w.input_ids[-1] == tokenizer.sep_token_id
        assert 0 not in w.eligible_positions
        assert (w.seq_len - 1) not in w.eligible_positions

    # 4. Coverage and masking feasibility
    cov = compute_window_coverage_audit([td], wins_0, {doc.doc_id: wins_0}, 256, 0.0)
    assert cov["total_unique_causal_relations"] == len(doc.causal_relations)
    feas = compute_masking_budget_feasibility(wins_0, 256, 0.0)
    assert len(feas) == 3

    # 5. Split manifest disjointness verification if prepared
    if (SPLITS_DIR / "split_manifest.json").exists():
        splits = load_split_manifests(SPLITS_DIR)
        assert set(splits["train"]).isdisjoint(set(splits["internal_dev"]))
        assert set(splits["train"]).isdisjoint(set(splits["held_out_eval"]))
        assert set(splits["internal_dev"]).isdisjoint(set(splits["held_out_eval"]))
