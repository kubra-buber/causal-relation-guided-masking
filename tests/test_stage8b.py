"""Unit and invariant tests for Stage 8B actual causal-pair-guided masking (M5 / M6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest
import torch
from transformers import AutoTokenizer

from src.causal_pair_masking import (
    CausalPairMLMCollator,
    build_corpus_matched_shuffled_graphs,
    build_corpus_window_causal_graphs,
    build_partner_visibility_mlm_diagnostic,
    select_causal_pair_targets_for_window,
)
from src.dataset import CausalRelation, Event, EventMention, ParsedDocument, load_parsed_documents
from src.masking import (
    MentionSpec,
    WindowMaskInput,
    compute_common_event_quota,
    normalize_window_input,
    select_targets_for_window,
)


def _make_synthetic_window_and_doc() -> tuple[WindowMaskInput, ParsedDocument]:
    """Build a synthetic 100-token window with 6 causal events (4 true edges) and 6 non-causal events."""
    n_content = 100
    input_ids = [0] + [100 + i for i in range(n_content)] + [2]
    attention_mask = [1] * len(input_ids)
    special_mask = [1] + [0] * n_content + [1]
    eligible = tuple(range(1, n_content + 1))

    # 6 causal events at positions 5, 15, 25, 35, 45, 55 and 6 other events at 65..95
    mentions_spec: List[MentionSpec] = []
    doc_mentions: List[EventMention] = []
    events: Dict[str, Event] = {}

    causal_positions: List[int] = []
    other_positions: List[int] = []

    for i in range(6):
        pos = 5 + i * 8
        eid = f"e_c{i}"
        mid = f"m_c{i}"
        sent_id = i // 2
        mentions_spec.append(
            MentionSpec(
                mention_id=mid,
                event_id=eid,
                window_subword_span=(pos, pos + 1),
                positions=(pos,),
                is_true_causal=True,
                causal_role="both",
                trigger_word=f"ctrig{i}",
            )
        )
        em = EventMention(
            doc_id="syn_doc",
            event_id=eid,
            mention_id=mid,
            event_type="Action",
            event_type_id=1,
            sent_id=sent_id,
            trigger_word=f"ctrig{i}",
            word_offset=(pos, pos + 1),
            doc_word_offset=(pos, pos + 1),
            is_causal_participant=True,
            causal_role="both",
        )
        doc_mentions.append(em)
        events[eid] = Event("syn_doc", eid, "Action", 1, [em], True, "both")
        causal_positions.append(pos)

    for i in range(6):
        pos = 55 + i * 7
        eid = f"e_o{i}"
        mid = f"m_o{i}"
        sent_id = 3 + (i // 2)
        mentions_spec.append(
            MentionSpec(
                mention_id=mid,
                event_id=eid,
                window_subword_span=(pos, pos + 1),
                positions=(pos,),
                is_true_causal=False,
                causal_role="neither",
                trigger_word=f"otrig{i}",
            )
        )
        em = EventMention(
            doc_id="syn_doc",
            event_id=eid,
            mention_id=mid,
            event_type="State",
            event_type_id=2,
            sent_id=sent_id,
            trigger_word=f"otrig{i}",
            word_offset=(pos, pos + 1),
            doc_word_offset=(pos, pos + 1),
            is_causal_participant=False,
            causal_role="neither",
        )
        doc_mentions.append(em)
        events[eid] = Event("syn_doc", eid, "State", 2, [em], False, "neither")
        other_positions.append(pos)

    rels = [
        CausalRelation("syn_doc", "CAUSE", "e_c0", "e_c1"),
        CausalRelation("syn_doc", "PRECONDITION", "e_c1", "e_c2"),
        CausalRelation("syn_doc", "CAUSE", "e_c3", "e_c4"),
        CausalRelation("syn_doc", "PRECONDITION", "e_c4", "e_c5"),
    ]
    doc = ParsedDocument(
        doc_id="syn_doc",
        title="Synthetic",
        split="train",
        sentences_tokens=[["tok"] * 20 for _ in range(5)],
        sentences_text=["tok " * 20 for _ in range(5)],
        flat_words=["tok"] * 100,
        sentence_word_offsets=[(i * 20, (i + 1) * 20) for i in range(5)],
        events=events,
        mentions=doc_mentions,
        causal_relations=rels,
    )
    w = WindowMaskInput(
        window_id="syn_doc__w000",
        doc_id="syn_doc",
        input_ids=input_ids,
        attention_mask=attention_mask,
        special_tokens_mask=special_mask,
        eligible_positions=eligible,
        all_event_positions=tuple(sorted(causal_positions + other_positions)),
        causal_event_positions=tuple(sorted(causal_positions)),
        other_event_positions=tuple(sorted(other_positions)),
        partial_event_positions=(),
        complete_mentions=tuple(mentions_spec),
    )
    return w, doc


def test_m5_m6_exact_budget_parity_and_partner_protection() -> None:
    w, doc = _make_synthetic_window_and_doc()
    graphs = build_corpus_window_causal_graphs([w], {doc.doc_id: doc})
    shuf_graphs = build_corpus_matched_shuffled_graphs([w], graphs, base_seed=42)
    B, R, E = compute_common_event_quota(w, mlm_rate=0.15, event_budget_cap=0.25)

    s2 = select_targets_for_window(w, "M2", base_seed=42, exposure_id=0)
    d5 = select_causal_pair_targets_for_window(w, graphs[w.window_id], "M5", base_seed=42, exposure_id=0)
    d6 = select_causal_pair_targets_for_window(
        w, graphs[w.window_id], "M6", base_seed=42, exposure_id=0, matched_shuffled_graph=shuf_graphs[w.window_id]
    )

    assert len(d5.selection.selected_positions) == B
    assert len(d6.selection.selected_positions) == B
    assert len(d5.selection.selected_event_positions) == E
    assert len(d6.selection.selected_event_positions) == E
    # Exact shared non-event fill across M2, M5, M6
    assert d5.selection.selected_non_event_positions == s2.selected_non_event_positions
    assert d6.selection.selected_non_event_positions == s2.selected_non_event_positions
    # M5 never co-masks both endpoints of any true causal edge in this window
    sel5 = set(d5.selection.selected_event_ids)
    for rel in doc.causal_relations:
        assert not (rel.source_event_id in sel5 and rel.target_event_id in sel5)
    # Protected positions are never selected
    assert not (set(d5.protected_positions) & set(d5.selection.selected_positions))
    assert not (set(d6.protected_positions) & set(d6.selection.selected_positions))
    # M6 pseudo-edges have zero overlap with true undirected causal edges
    true_u = graphs[w.window_id].true_undirected_pairs
    for e in shuf_graphs[w.window_id].edges:
        uk = (e.source_event_id, e.target_event_id) if e.source_event_id < e.target_event_id else (e.target_event_id, e.source_event_id)
        assert uk not in true_u


def test_m5_m6_determinism_and_dynamic_variation() -> None:
    w, doc = _make_synthetic_window_and_doc()
    graphs = build_corpus_window_causal_graphs([w], {doc.doc_id: doc})
    shuf_graphs = build_corpus_matched_shuffled_graphs([w], graphs, base_seed=42)

    a1 = select_causal_pair_targets_for_window(w, graphs[w.window_id], "M5", base_seed=42, exposure_id=0)
    a2 = select_causal_pair_targets_for_window(w, graphs[w.window_id], "M5", base_seed=42, exposure_id=0)
    assert a1.selection.selected_positions == a2.selection.selected_positions
    assert a1.protected_event_ids == a2.protected_event_ids

    b1 = select_causal_pair_targets_for_window(
        w, graphs[w.window_id], "M6", base_seed=42, exposure_id=0, matched_shuffled_graph=shuf_graphs[w.window_id]
    )
    b2 = select_causal_pair_targets_for_window(
        w, graphs[w.window_id], "M6", base_seed=42, exposure_id=0, matched_shuffled_graph=shuf_graphs[w.window_id]
    )
    assert b1.selection.selected_positions == b2.selection.selected_positions

    # Different exposures produce different masks dynamically
    masks_across_exp = {
        select_causal_pair_targets_for_window(w, graphs[w.window_id], "M5", base_seed=42, exposure_id=ep).selection.selected_positions
        for ep in range(5)
    }
    assert len(masks_across_exp) >= 2


def test_m5_collator_schema_zero_leakage() -> None:
    w, doc = _make_synthetic_window_and_doc()
    graphs = build_corpus_window_causal_graphs([w], {doc.doc_id: doc})
    shuf_graphs = build_corpus_matched_shuffled_graphs([w], graphs, base_seed=42)
    tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")

    for method in ("M5", "M6"):
        collator = CausalPairMLMCollator(
            tokenizer=tokenizer,
            graphs_by_wid=graphs,
            method=method,
            base_seed=42,
            matched_shuffled_graphs=(shuf_graphs if method == "M6" else None),
            record_diagnostics=True,
            return_diagnostics=False,
        )
        batch = collator([w])
        assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
        assert isinstance(batch["input_ids"], torch.Tensor)
        assert isinstance(batch["labels"], torch.Tensor)
        # Special tokens (positions 0 and -1) must always have label == -100
        assert int(batch["labels"][0, 0].item()) == -100
        assert int(batch["labels"][0, -1].item()) == -100
        assert collator.last_batch_diagnostics is not None
        assert collator.last_pair_diagnostics is not None


def test_real_windows_slice_m5_m6_invariants_and_partner_diag() -> None:
    win_path = Path("data/processed/train_windows_L512_O00.jsonl")
    doc_path = Path("data/processed/train_parsed.jsonl")
    if not win_path.exists() or not doc_path.exists():
        pytest.skip("Processed Stage 1 data not present")

    windows = []
    with win_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 40:
                break
            windows.append(normalize_window_input(json.loads(line)))

    doc_ids = {w.doc_id for w in windows}
    docs_by_id = {d.doc_id: d for d in load_parsed_documents(doc_path) if d.doc_id in doc_ids}
    graphs = build_corpus_window_causal_graphs(windows, docs_by_id)
    shuf_graphs = build_corpus_matched_shuffled_graphs(windows, graphs, base_seed=42)

    diff_event_wins = 0
    edge_wins = 0
    for w in windows:
        B, R, E = compute_common_event_quota(w, 0.15, 0.25)
        d5 = select_causal_pair_targets_for_window(w, graphs[w.window_id], "M5", 42, 0)
        d6 = select_causal_pair_targets_for_window(
            w, graphs[w.window_id], "M6", 42, 0, matched_shuffled_graph=shuf_graphs[w.window_id]
        )
        assert len(d5.selection.selected_positions) == B
        assert len(d6.selection.selected_positions) == B
        assert len(d5.selection.selected_event_positions) == E
        assert len(d6.selection.selected_event_positions) == E
        assert d5.selection.num_partial_trigger_selections == 0
        assert d6.selection.num_partial_trigger_selections == 0
        assert d5.selection.selected_non_event_positions == d6.selection.selected_non_event_positions
        if graphs[w.window_id].true_edges:
            edge_wins += 1
            if set(d5.selection.selected_event_positions) != set(d6.selection.selected_event_positions):
                diff_event_wins += 1

    assert edge_wins > 0
    assert diff_event_wins / edge_wins > 0.70

    # Verify partner-visibility paired MLM diagnostic pairs have identical scored target labels
    tokenizer = AutoTokenizer.from_pretrained("distilroberta-base")
    diag = build_partner_visibility_mlm_diagnostic(windows, graphs, tokenizer, seed=999)
    assert len(diag["true_partner_visible"]) == len(diag["matched_partner_visible"])
    assert len(diag["true_partner_visible"]) > 0
    for rec_a, rec_b in zip(diag["true_partner_visible"], diag["matched_partner_visible"]):
        assert rec_a["labels"] == rec_b["labels"]
        assert rec_a["input_ids"] != rec_b["input_ids"]
        assert rec_a["input_ids"].count(tokenizer.mask_token_id) == rec_b["input_ids"].count(tokenizer.mask_token_id) or (
            abs(rec_a["input_ids"].count(tokenizer.mask_token_id) - rec_b["input_ids"].count(tokenizer.mask_token_id)) <= 5
        )
