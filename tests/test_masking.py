"""Unit and real-data tests for Stage 2 controlled masking policies (M1-M4) and corruption."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scipy import stats

from src.dataset import parse_document
from src.masking import (
    MAIN_METHODS,
    MentionSpec,
    WindowMaskInput,
    apply_mlm_corruption,
    build_document_shuffled_causal_map,
    compute_common_event_quota,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)
from src.tokenization import align_document, load_distilroberta_tokenizer
from src.windowing import build_document_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_TRAIN = REPO_ROOT / "data" / "raw" / "maven_ere" / "MAVEN_ERE" / "train.jsonl"


def _make_window(
    window_id: str = "doc1__W000",
    doc_id: str = "doc1",
    num_eligible: int = 80,
    mentions: list[MentionSpec] | None = None,
    partial_positions: tuple[int, ...] = (),
) -> WindowMaskInput:
    """Create a synthetic WindowMaskInput with <s> at 0, eligible tokens 1..N, </s> at N+1."""
    input_ids = [0] + [100 + i for i in range(num_eligible)] + [2]
    attention_mask = [1] * len(input_ids)
    special_mask = [1] + [0] * num_eligible + [1]
    eligible = tuple(range(1, num_eligible + 1))

    mentions = mentions or []
    all_ev = set()
    causal_ev = set()
    for m in mentions:
        all_ev.update(m.positions)
        if m.is_true_causal:
            causal_ev.update(m.positions)
    other_ev = all_ev - causal_ev

    return WindowMaskInput(
        window_id=window_id,
        doc_id=doc_id,
        input_ids=input_ids,
        attention_mask=attention_mask,
        special_tokens_mask=special_mask,
        eligible_positions=eligible,
        all_event_positions=tuple(sorted(all_ev)),
        causal_event_positions=tuple(sorted(causal_ev)),
        other_event_positions=tuple(sorted(other_ev)),
        partial_event_positions=tuple(sorted(partial_positions)),
        complete_mentions=tuple(mentions),
    )


def test_exact_budgets_and_greedy_trap_parity_across_M2_M3_M4():
    # Greedy trap: N=80 -> B=12, R=3.
    # Causal span has length 2; non-causal span has length 3; NO length-1 span exists!
    # E = 3 (only achievable by selecting the length-3 span).
    # Naive greedy M3 would pick the length-2 causal span and get stuck at 2 != E=3!
    # Our exact DP guarantees M2, M3, and M4 ALL achieve exact event quota E=3!
    mentions = [
        MentionSpec("m_c2", "E1", (5, 7), (5, 6), is_true_causal=True),
        MentionSpec("m_o3", "E2", (15, 18), (15, 16, 17), is_true_causal=False),
    ]
    w = _make_window(num_eligible=80, mentions=mentions)
    B, R, E = compute_common_event_quota(w, mlm_rate=0.15, event_budget_cap=0.25)
    assert (B, R, E) == (12, 3, 3)

    shuf_eids = {"E1"}
    for m in MAIN_METHODS:
        res = select_targets_for_window(w, m, base_seed=42, exposure_id=0, shuffled_causal_event_ids=shuf_eids)
        assert len(res.selected_positions) == B
        assert len(set(res.selected_positions)) == B
        assert 0 not in res.selected_positions and 81 not in res.selected_positions
        if m in ("M2", "M3", "M4"):
            assert len(res.selected_event_positions) == E == 3
            assert res.num_partial_trigger_selections == 0


def test_complete_multisubword_and_overlapping_trigger_spans():
    # Overlapping triggers: causal (10,11,12) overlaps non-causal (11,12,13), union size 4;
    # plus disjoint causal (20,21) len 2 and disjoint non-causal (30,31) len 2.
    # N=120 -> B=18, R=5 -> E=5 (e.g. union of len 3 + len 2, or len 4 + ... <= 5).
    mentions = [
        MentionSpec("m_ov_c", "E1", (10, 13), (10, 11, 12), is_true_causal=True),
        MentionSpec("m_ov_o", "E2", (11, 14), (11, 12, 13), is_true_causal=False),
        MentionSpec("m_c2", "E3", (20, 22), (20, 21), is_true_causal=True),
        MentionSpec("m_o2", "E4", (30, 32), (30, 31), is_true_causal=False),
    ]
    w = _make_window(num_eligible=120, mentions=mentions)
    B, R, E = compute_common_event_quota(w, mlm_rate=0.15, event_budget_cap=0.25)
    assert (B, R, E) == (18, 5, 5)

    res_m3 = select_targets_for_window(w, "M3", base_seed=42, exposure_id=0)
    assert len(res_m3.selected_event_positions) == 5
    # M3 must pick both causal mentions (10,11,12) + (20,21) = 5 true causal tokens!
    assert res_m3.num_true_causal_tokens == 5
    assert set(res_m3.selected_event_positions) == {10, 11, 12, 20, 21}

    res_m2 = select_targets_for_window(w, "M2", base_seed=42, exposure_id=0)
    assert len(res_m2.selected_event_positions) == 5
    assert len(res_m2.selected_positions) == B


def test_partial_triggers_excluded_from_random_non_event_fill():
    # N=40 -> B=6, R=2. Place 1 complete causal trigger at (5,6) [len 2] -> E=2,
    # and mark positions 7..36 as partial triggers, leaving 4 non-event positions (1,2,3,4)!
    # Remaining B-E = 4 must pick ONLY (1,2,3,4) and NEVER touch partial positions 7..36!
    mentions = [MentionSpec("m1", "E1", (5, 7), (5, 6), is_true_causal=True)]
    partials = tuple(range(7, 37))
    # Remaining non-event positions are {1,2,3,4,37,38,39,40} -> 8 non-event tokens (>= 4)
    w = _make_window(num_eligible=40, mentions=mentions, partial_positions=partials)

    for m in ("M2", "M3", "M4"):
        res = select_targets_for_window(w, m, base_seed=42, exposure_id=0, shuffled_causal_event_ids={"E1"})
        assert len(res.selected_positions) == 6
        assert len(res.selected_event_positions) == 2
        assert res.num_partial_event_tokens == 0
        assert set(res.selected_non_event_positions).isdisjoint(set(partials))


def test_edge_windows_no_events_no_causal_all_causal_and_insufficient_events():
    # 1. Window with NO events
    w_none = _make_window(num_eligible=80, mentions=[])
    for m in MAIN_METHODS:
        r = select_targets_for_window(w_none, m, base_seed=42, shuffled_causal_event_ids=set())
        assert len(r.selected_positions) == 12
        assert len(r.selected_event_positions) == 0

    # 2. Window with NO causal events (3 non-causal events, R=3)
    mentions_nc = [
        MentionSpec(f"m{i}", f"E{i}", (5 + i * 3, 6 + i * 3), (5 + i * 3,), is_true_causal=False)
        for i in range(5)
    ]
    w_nc = _make_window(num_eligible=80, mentions=mentions_nc)
    r3 = select_targets_for_window(w_nc, "M3", base_seed=42)
    assert len(r3.selected_event_positions) == 3
    assert r3.num_true_causal_tokens == 0
    assert r3.causal_quota_shortfall == 3

    # 3. Window where ALL events are causal
    mentions_all_c = [
        MentionSpec(f"m{i}", f"E{i}", (5 + i * 3, 6 + i * 3), (5 + i * 3,), is_true_causal=True)
        for i in range(5)
    ]
    w_all_c = _make_window(num_eligible=80, mentions=mentions_all_c)
    all_eids = {f"E{i}" for i in range(5)}
    for m in ("M2", "M3", "M4"):
        r = select_targets_for_window(w_all_c, m, base_seed=42, shuffled_causal_event_ids=all_eids)
        assert len(r.selected_event_positions) == 3
        assert r.num_true_causal_tokens == 3

    # 4. Insufficient generic event tokens (only 1 event token, R=3 -> E=1, shortfall=2)
    w_insuff = _make_window(
        num_eligible=80,
        mentions=[MentionSpec("m0", "E0", (10, 11), (10,), is_true_causal=True)],
    )
    for m in ("M2", "M3", "M4"):
        r = select_targets_for_window(w_insuff, m, base_seed=42, shuffled_causal_event_ids={"E0"})
        assert r.common_event_quota_E == 1
        assert len(r.selected_event_positions) == 1
        assert len(r.selected_positions) == 12
        assert r.event_cap_shortfall == 2

    # 5. Insufficient causal tokens (1 causal, 4 non-causal, R=3 -> M3 picks 1 causal + 2 other!)
    mentions_mixed = [MentionSpec("mc", "E0", (5, 6), (5,), is_true_causal=True)] + [
        MentionSpec(f"mo{i}", f"E{i}", (10 + i * 2, 11 + i * 2), (10 + i * 2,), is_true_causal=False)
        for i in range(1, 5)
    ]
    w_mix = _make_window(num_eligible=80, mentions=mentions_mixed)
    r3_mix = select_targets_for_window(w_mix, "M3", base_seed=42)
    assert len(r3_mix.selected_event_positions) == 3
    assert r3_mix.num_true_causal_tokens == 1
    assert r3_mix.num_other_event_tokens == 2
    assert r3_mix.causal_quota_shortfall == 2


def test_shuffling_count_preservation_coreference_and_cross_window_consistency():
    doc_events = {
        "docA": [("E1", True), ("E2", True), ("E3", False), ("E4", False), ("E5", False)],
        "docZero": [("E10", False), ("E11", False)],
        "docAll": [("E20", True), ("E21", True), ("E22", True)],
    }
    smap1 = build_document_shuffled_causal_map(doc_events, base_seed=42)
    # Invariant to input ordering
    doc_events_rev = {k: list(reversed(v)) for k, v in reversed(list(doc_events.items()))}
    smap2 = build_document_shuffled_causal_map(doc_events_rev, base_seed=42)
    assert smap1 == smap2

    assert len(smap1["docA"]) == 2
    assert smap1["docZero"] == set()
    assert smap1["docAll"] == {"E20", "E21", "E22"}

    # Coreference consistency across two windows of the same document:
    # Event E_chosen appears in window 0 and window 1; both mentions get identical shuffled label!
    chosen_eid = next(iter(smap1["docA"]))
    unchosen_eid = next(eid for eid in ("E1", "E2", "E3", "E4", "E5") if eid != chosen_eid)
    w0 = _make_window(
        window_id="docA__W000",
        doc_id="docA",
        num_eligible=40,
        mentions=[
            MentionSpec("m0a", chosen_eid, (5, 6), (5,), is_true_causal=False),
            MentionSpec("m0b", unchosen_eid, (10, 11), (10,), is_true_causal=True),
        ],
    )
    w1 = _make_window(
        window_id="docA__W001",
        doc_id="docA",
        num_eligible=40,
        mentions=[
            MentionSpec("m1a", chosen_eid, (7, 8), (7,), is_true_causal=False),
            MentionSpec("m1b", unchosen_eid, (15, 16), (15,), is_true_causal=True),
        ],
    )
    # B=6, R=1 -> E=1; M4 must prioritize chosen_eid in BOTH windows!
    r0 = select_targets_for_window(w0, "M4", base_seed=42, exposure_id=0, event_budget_cap=0.15, shuffled_causal_event_ids=smap1["docA"])
    r1 = select_targets_for_window(w1, "M4", base_seed=42, exposure_id=0, event_budget_cap=0.15, shuffled_causal_event_ids=smap1["docA"])
    assert r0.selected_event_positions == (5,)
    assert r1.selected_event_positions == (7,)


def test_determinism_dynamic_exposures_and_policy_independence():
    mentions_orig = [
        MentionSpec(f"m{i}", f"E{i}", (2 + i * 3, 3 + i * 3), (2 + i * 3,), is_true_causal=(i < 5))
        for i in range(10)
    ]
    mentions_flipped = [
        MentionSpec(m.mention_id, m.event_id, m.window_subword_span, m.positions, is_true_causal=not m.is_true_causal)
        for m in mentions_orig
    ]
    w_orig = _make_window(num_eligible=120, mentions=mentions_orig)
    w_flip = _make_window(num_eligible=120, mentions=mentions_flipped)
    w_no_ev = _make_window(num_eligible=120, mentions=[])
    shuf_eids = {"E1", "E3", "E5", "E7", "E9"}

    # Determinism under identical seed & exposure
    for m in MAIN_METHODS:
        a = select_targets_for_window(w_orig, m, base_seed=42, exposure_id=3, shuffled_causal_event_ids=shuf_eids)
        b = select_targets_for_window(w_orig, m, base_seed=42, exposure_id=3, shuffled_causal_event_ids=shuf_eids)
        assert a.selected_positions == b.selected_positions
        assert a.selected_event_positions == b.selected_event_positions

    # Dynamic masking across repeated exposures
    for m in MAIN_METHODS:
        e0 = select_targets_for_window(w_orig, m, base_seed=42, exposure_id=0, shuffled_causal_event_ids=shuf_eids)
        e1 = select_targets_for_window(w_orig, m, base_seed=42, exposure_id=1, shuffled_causal_event_ids=shuf_eids)
        assert e0.selected_positions != e1.selected_positions

    # M1 is strictly independent of ALL annotations
    m1_a = select_targets_for_window(w_orig, "M1", base_seed=42, exposure_id=0)
    m1_b = select_targets_for_window(w_no_ev, "M1", base_seed=42, exposure_id=0)
    assert m1_a.selected_positions == m1_b.selected_positions

    # M2 is strictly independent of causal labels
    m2_a = select_targets_for_window(w_orig, "M2", base_seed=42, exposure_id=0)
    m2_b = select_targets_for_window(w_flip, "M2", base_seed=42, exposure_id=0)
    assert m2_a.selected_positions == m2_b.selected_positions
    assert m2_a.selected_event_positions == m2_b.selected_event_positions

    # M4 is strictly independent of true causal labels given shuffled_causal_event_ids
    m4_a = select_targets_for_window(w_orig, "M4", base_seed=42, exposure_id=0, shuffled_causal_event_ids=shuf_eids)
    m4_b = select_targets_for_window(w_flip, "M4", base_seed=42, exposure_id=0, shuffled_causal_event_ids=shuf_eids)
    assert m4_a.selected_positions == m4_b.selected_positions
    assert m4_a.selected_event_positions == m4_b.selected_event_positions


def test_corruption_policy_labels_and_80_10_10_statistical_correctness():
    valid_vocab = get_valid_random_vocab_ids(vocab_size=50265, special_token_ids=[0, 1, 2, 3, 50264])
    assert all(x not in {0, 1, 2, 3, 50264} for x in valid_vocab)

    n_mask = n_rand = n_keep = 0
    for exp_id in range(500):
        input_ids = [0] + [100 + i for i in range(40)] + [2]
        selected = list(range(1, 21))  # 20 targets per trial -> 10,000 total targets
        res = apply_mlm_corruption(
            input_ids=input_ids,
            selected_positions=selected,
            mask_token_id=50264,
            valid_random_token_ids=valid_vocab,
            base_seed=42,
            window_id="stat_test",
            exposure_id=exp_id,
        )
        # Verify exact label semantics
        for pos in range(len(input_ids)):
            if pos in selected:
                assert res.labels[pos] == input_ids[pos]
            else:
                assert res.labels[pos] == -100
                assert res.corrupted_input_ids[pos] == input_ids[pos]
        n_mask += res.num_masked
        n_rand += res.num_random
        n_keep += res.num_kept

    total = n_mask + n_rand + n_keep
    assert total == 10000
    assert abs(n_mask / total - 0.80) < 0.015
    assert abs(n_rand / total - 0.10) < 0.012
    assert abs(n_keep / total - 0.10) < 0.012
    _, pval = stats.chisquare([n_mask, n_rand, n_keep], f_exp=[8000, 1000, 1000])
    assert pval > 0.001


@pytest.mark.skipif(not RAW_TRAIN.exists(), reason="Real MAVEN-ERE train.jsonl not available.")
def test_real_maven_ere_masking_integration():
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    docs = []
    with RAW_TRAIN.open("r", encoding="utf-8") as f:
        for line in f:
            raw = json.loads(line)
            if raw.get("causal_relations", {}).get("CAUSE"):
                docs.append(parse_document(raw, split="train"))
                if len(docs) == 5:
                    break
    assert len(docs) == 5

    shuf_map = build_document_shuffled_causal_map(
        {d.doc_id: [(e.event_id, e.is_causal_participant) for e in d.events.values()] for d in docs},
        base_seed=42,
    )
    for d in docs:
        td = align_document(d, tokenizer)
        wins = build_document_windows(td, tokenizer, max_length=512, overlap_fraction=0.0)
        for w in wins:
            sels = {
                m: select_targets_for_window(
                    w, m, base_seed=42, exposure_id=0, shuffled_causal_event_ids=shuf_map[d.doc_id]
                )
                for m in MAIN_METHODS
            }
            # Exact total budget parity across M1-M4
            assert len({len(sels[m].selected_positions) for m in MAIN_METHODS}) == 1
            # Exact event budget parity across M2-M4
            assert len({len(sels[m].selected_event_positions) for m in ("M2", "M3", "M4")}) == 1
            # Paired non-event targets match across M2-M4
            assert len({sels[m].selected_non_event_positions for m in ("M2", "M3", "M4")}) == 1
            # M3 always gets >= as many true causal tokens as M2 and M4 on every window!
            assert sels["M3"].num_true_causal_tokens >= sels["M2"].num_true_causal_tokens
            assert sels["M3"].num_true_causal_tokens >= sels["M4"].num_true_causal_tokens
