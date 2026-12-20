"""Actual causal-pair-guided masking (M5) and matched shuffled-edge masking (M6) for Stage 8B.

Design overview:
- Preserves exact Stage 2 / Stage 5 masking budgets on every window:
    B = min(N, round_half_up(0.15 * N))
    R = min(B, round_half_up(0.25 * B))
    E = largest feasible complete-span event quota <= R
- Uses annotated directed CAUSE / PRECONDITION edges whose source and target events BOTH
  have at least one complete mention inside the same 512-token window.
- M5 (Actual causal-pair-guided masking):
    Coordinates target selection and partner protection on the true in-window causal graph
    G_true using a 2-pass balanced bidirectional independent-set policy:
      * Pass 1 visits randomized edges with an exact 50/50 orientation split (mask effect
        while protecting cause vs. mask cause while protecting effect).
      * Selecting a causal target event u masks ALL complete mentions of u in the window
        (preventing trivial same-word coreference copying) and protects ALL complete
        mentions of every in-window causal partner of u (preventing co-masking of true
        causal edges and guaranteeing visible true causal context).
      * Every candidate addition verifies via exact DP lookahead that the remaining
        non-protected event mentions can still hit the EXACT shared event quota E.
      * Pass 2 checks reverse orientations only if event budget remains.
      * Remaining event budget E - |selected_event_positions| is filled via exact DP
        preferring non-causal ("other") event triggers first so protected causal partners
        remain untouched; only if other events are insufficient does exact DP fall back
        to remaining unbanned causal mentions (explicitly recorded as a fallback).
      * Remaining B - E non-event targets use the exact shared Stage 2/5 RNG stream
        (``non_event_select_shared``) so non-event targets match M2/M3/M4 bit-for-bit.
- M6 (Matched shuffled-edge control):
    Constructs an isomorphic / near-isomorphic pseudo-edge graph G_shuf on the SAME
    causal-participant events V_c inside each window by searching local-proximity and
    random vertex permutations minimizing (1) overlap with true undirected causal edges,
    (2) distance / within-sentence / textual-order / trigger-length discrepancies.
    Any remaining colliding edges are rewired to unused non-causal G2 pairs (both endpoints
    causal participants), falling back to distance-matched (causal, other) pairs only in
    tiny windows where zero non-causal G2 pairs exist (logged explicitly).
    M6 then runs the EXACT same selection algorithm as M5 on G_shuf.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from transformers import PreTrainedTokenizerBase

from src.collator import BatchDiagnostics
from src.dataset import ParsedDocument
from src.masking import (
    CorruptionResult,
    MaskSelectionResult,
    MentionSpec,
    WindowMaskInput,
    _build_mention_components,
    _select_spans_exact_dp,
    apply_mlm_corruption,
    compute_common_event_quota,
    derive_seed,
    get_valid_random_vocab_ids,
    normalize_window_input,
)
from src.windowing import DocumentWindow

STAGE8B_METHODS: Tuple[str, ...] = ("M5", "M6")


@dataclass(frozen=True)
class DirectedWindowEdge:
    """A directed in-window event edge (true causal for M5 or matched pseudo-edge for M6)."""

    source_event_id: str
    target_event_id: str
    relation_type: str  # "CAUSE" or "PRECONDITION"
    tier: str = "TRUE"  # "TRUE", "G2", or "G1_FB"
    token_distance: int = 0
    sentence_distance: int = 0
    text_order: int = 1  # +1 if source precedes target, -1 if target precedes source


@dataclass(frozen=True)
class WindowCausalGraph:
    """In-window event mentions, geometry, and true causal edges for one MLM window."""

    window_id: str
    doc_id: str
    event_mention_indices: Dict[str, Tuple[int, ...]]
    event_positions: Dict[str, Tuple[int, ...]]
    event_sent_ids: Dict[str, Tuple[int, ...]]
    mention_sent_ids: Tuple[int, ...]
    causal_event_ids: Tuple[str, ...]  # Sorted by first mention position in window
    other_event_ids: Tuple[str, ...]
    true_edges: Tuple[DirectedWindowEdge, ...]
    true_undirected_pairs: frozenset


def _closest_pair_geometry(
    window: WindowMaskInput,
    mention_sent_ids: Sequence[int],
    u_midxs: Sequence[int],
    v_midxs: Sequence[int],
) -> Tuple[int, int, int]:
    """Return ``(min_token_distance, sentence_distance, text_order)`` for closest mention pair."""
    best: Optional[Tuple[int, int, int]] = None
    for iu in u_midxs:
        mu = window.complete_mentions[iu]
        su = mention_sent_ids[iu]
        pos_u = mu.window_subword_span[0]
        for iv in v_midxs:
            mv = window.complete_mentions[iv]
            sv = mention_sent_ids[iv]
            pos_v = mv.window_subword_span[0]
            td = abs(pos_u - pos_v)
            sd = abs(su - sv)
            order = 1 if pos_u < pos_v else -1
            cand = (td, sd, order)
            if best is None or td < best[0]:
                best = cand
    assert best is not None
    return best


def build_window_causal_graph(
    window: WindowMaskInput | DocumentWindow | Dict,
    doc: ParsedDocument,
) -> WindowCausalGraph:
    """Attach in-window true directed causal edges and mention sentence IDs to a window."""
    w = normalize_window_input(window)
    m_sent_lookup = {m.mention_id: int(m.sent_id) for m in doc.mentions}

    ev_midxs: Dict[str, List[int]] = defaultdict(list)
    ev_pos: Dict[str, Set[int]] = defaultdict(set)
    ev_sents: Dict[str, List[int]] = defaultdict(list)
    mention_sents: List[int] = []

    for idx, m in enumerate(w.complete_mentions):
        sid = m_sent_lookup.get(m.mention_id, 0)
        mention_sents.append(sid)
        ev_midxs[m.event_id].append(idx)
        ev_pos[m.event_id].update(m.positions)
        ev_sents[m.event_id].append(sid)

    w_evs = set(ev_midxs.keys())

    # Deduplicated directed true causal edges where BOTH endpoints have >=1 complete mention in window
    true_edges: List[DirectedWindowEdge] = []
    seen_dir: Set[Tuple[str, str]] = set()
    true_undir: Set[Tuple[str, str]] = set()
    for rel in doc.causal_relations:
        s_eid, t_eid = rel.source_event_id, rel.target_event_id
        if s_eid in w_evs and t_eid in w_evs and s_eid != t_eid:
            if (s_eid, t_eid) in seen_dir:
                continue
            seen_dir.add((s_eid, t_eid))
            td, sd, order = _closest_pair_geometry(w, mention_sents, ev_midxs[s_eid], ev_midxs[t_eid])
            true_edges.append(
                DirectedWindowEdge(
                    source_event_id=s_eid,
                    target_event_id=t_eid,
                    relation_type=rel.relation_type,
                    tier="TRUE",
                    token_distance=td,
                    sentence_distance=sd,
                    text_order=order,
                )
            )
            true_undir.add((s_eid, t_eid) if s_eid < t_eid else (t_eid, s_eid))

    # Sort causal and non-causal events deterministically by first mention token position
    causal_pos_pairs: List[Tuple[int, str]] = []
    other_pos_pairs: List[Tuple[int, str]] = []
    for eid, midxs in ev_midxs.items():
        first_p = min(w.complete_mentions[i].window_subword_span[0] for i in midxs)
        is_c = any(w.complete_mentions[i].is_true_causal for i in midxs)
        if is_c:
            causal_pos_pairs.append((first_p, eid))
        else:
            other_pos_pairs.append((first_p, eid))
    causal_pos_pairs.sort()
    other_pos_pairs.sort()

    return WindowCausalGraph(
        window_id=w.window_id,
        doc_id=w.doc_id,
        event_mention_indices={k: tuple(v) for k, v in ev_midxs.items()},
        event_positions={k: tuple(sorted(v)) for k, v in ev_pos.items()},
        event_sent_ids={k: tuple(v) for k, v in ev_sents.items()},
        mention_sent_ids=tuple(mention_sents),
        causal_event_ids=tuple(eid for _, eid in causal_pos_pairs),
        other_event_ids=tuple(eid for _, eid in other_pos_pairs),
        true_edges=tuple(true_edges),
        true_undirected_pairs=frozenset(true_undir),
    )


def build_corpus_window_causal_graphs(
    windows: Sequence[WindowMaskInput | DocumentWindow | Dict],
    docs_by_id: Dict[str, ParsedDocument],
) -> Dict[str, WindowCausalGraph]:
    """Build WindowCausalGraph lookup keyed by window_id for all windows."""
    graphs: Dict[str, WindowCausalGraph] = {}
    for raw_w in windows:
        w = normalize_window_input(raw_w)
        graphs[w.window_id] = build_window_causal_graph(w, docs_by_id[w.doc_id])
    return graphs


@dataclass(frozen=True)
class MatchedShuffledGraph:
    """Window-level matched shuffled pseudo-edge graph for M6 (deterministic per base_seed)."""

    window_id: str
    edges: Tuple[DirectedWindowEdge, ...]
    num_true_edges: int
    num_g2_matched: int
    num_g1_fallback: int
    num_unmatched: int
    num_perm_direct: int
    num_g2_rewired: int


def build_matched_shuffled_graph(
    window: WindowMaskInput,
    graph: WindowCausalGraph,
    base_seed: int,
) -> MatchedShuffledGraph:
    """Build a topology- and proximity-matched non-causal pseudo-edge graph G_shuf for M6.

    Strategy:
    1. Search candidate vertex permutations over the SAME causal-participant events V_c
       (cyclic shifts, local block shuffles preserving proximity, and random permutations)
       to preserve exact graph topology (degrees, hub-and-spoke structure, independent set
       size, marginal causal exposure) while minimizing true-edge overlap and matching
       distance, within-sentence share, textual order, and trigger lengths.
    2. Keep every non-colliding permuted edge (strictly non-causal G2 pair).
    3. Rewire any colliding edges to unused distance/order/length-matched non-causal G2 pairs.
    4. Only when zero unused non-causal G2 pairs exist in the window (tiny 2-causal-event
       windows, ~2.9% of edges), fall back to a distance-matched (causal, non-causal) pair
       tagged ``G1_FB`` (explicitly logged) so M6 still maintains matched causal target budget.
    """
    true_edges = graph.true_edges
    if not true_edges:
        return MatchedShuffledGraph(
            window_id=window.window_id,
            edges=(),
            num_true_edges=0,
            num_g2_matched=0,
            num_g1_fallback=0,
            num_unmatched=0,
            num_perm_direct=0,
            num_g2_rewired=0,
        )

    rng = random.Random(derive_seed(base_seed, "m6_iso_shuf_graph", window.window_id))
    true_undir = graph.true_undirected_pairs
    c_evs = list(graph.causal_event_ids)
    o_evs = list(graph.other_event_ids)
    k = len(c_evs)
    m = len(true_edges)
    ev_len = {eid: len(pos) for eid, pos in graph.event_positions.items()}

    # Precompute pair geometry cache among causal events for fast scoring
    geom_cache: Dict[Tuple[str, str], Tuple[int, int, int]] = {}

    def get_geom(u: str, v: str) -> Tuple[int, int, int]:
        key = (u, v)
        res = geom_cache.get(key)
        if res is None:
            res = _closest_pair_geometry(
                window,
                graph.mention_sent_ids,
                graph.event_mention_indices[u],
                graph.event_mention_indices[v],
            )
            geom_cache[key] = res
            geom_cache[(v, u)] = (res[0], res[1], -res[2])
        return res

    true_mean_logtd = sum(math.log1p(e.token_distance) for e in true_edges) / m
    true_within = sum(1 for e in true_edges if e.sentence_distance == 0) / m
    true_fwd = sum(1 for e in true_edges if e.text_order > 0) / m

    # Candidate permutations over V_c (sorted by token position in window)
    cand_perms: List[List[str]] = []
    if k >= 3:
        for shift in range(1, min(k, 8)):
            cand_perms.append(c_evs[shift:] + c_evs[:shift])
        for bw in (3, 4, 6):
            for _ in range(12):
                p = list(c_evs)
                for s in range(0, k, bw):
                    sub = p[s : s + bw]
                    rng.shuffle(sub)
                    p[s : s + bw] = sub
                cand_perms.append(p)
        for _ in range(24):
            p = list(c_evs)
            rng.shuffle(p)
            cand_perms.append(p)

    best_mapping: Optional[Dict[str, str]] = None
    best_sc: Optional[float] = None
    for p in cand_perms:
        mapping = {c_evs[i]: p[i] for i in range(k)}
        collisions = 0
        same_edges = 0
        sum_logtd = 0.0
        n_within = 0
        n_fwd = 0
        len_diff = 0
        for e in true_edges:
            mu, mv = mapping[e.source_event_id], mapping[e.target_event_id]
            uk = (mu, mv) if mu < mv else (mv, mu)
            if uk in true_undir:
                collisions += 1
            if mu == e.source_event_id and mv == e.target_event_id:
                same_edges += 1
            td, sd, order = get_geom(mu, mv)
            sum_logtd += math.log1p(td)
            if sd == 0:
                n_within += 1
            if order > 0:
                n_fwd += 1
            len_diff += abs(ev_len[mu] - ev_len[e.source_event_id]) + abs(
                ev_len[mv] - ev_len[e.target_event_id]
            )

        coll_rate = collisions / m
        dist_err = abs((sum_logtd / m) - true_mean_logtd)
        within_err = abs((n_within / m) - true_within)
        fwd_err = abs((n_fwd / m) - true_fwd)
        len_err = len_diff / (2.0 * m)
        sc = (
            12.0 * coll_rate
            + 2.0 * (same_edges / m)
            + 2.0 * within_err
            + 1.5 * dist_err
            + 1.5 * fwd_err
            + 1.0 * len_err
        )
        if best_sc is None or sc < best_sc:
            best_sc = sc
            best_mapping = mapping

    shuf_edges: List[DirectedWindowEdge] = []
    used_undir: Set[Tuple[str, str]] = set()
    colliding_true: List[DirectedWindowEdge] = []
    n_perm_direct = 0
    n_g2_rewired = 0
    n_g1_fb = 0
    n_unmatched = 0

    if best_mapping is not None:
        for e in true_edges:
            mu, mv = best_mapping[e.source_event_id], best_mapping[e.target_event_id]
            uk = (mu, mv) if mu < mv else (mv, mu)
            if uk not in true_undir and uk not in used_undir:
                td, sd, order = get_geom(mu, mv)
                shuf_edges.append(
                    DirectedWindowEdge(
                        source_event_id=mu,
                        target_event_id=mv,
                        relation_type=e.relation_type,
                        tier="G2",
                        token_distance=td,
                        sentence_distance=sd,
                        text_order=order,
                    )
                )
                used_undir.add(uk)
                n_perm_direct += 1
            else:
                colliding_true.append(e)
    else:
        colliding_true = list(true_edges)

    if colliding_true:
        g2_pool: List[Tuple[str, str, int, int, Tuple[str, str]]] = []
        for i in range(k):
            for j in range(i + 1, k):
                u_i, v_j = c_evs[i], c_evs[j]
                uk = (u_i, v_j) if u_i < v_j else (v_j, u_i)
                if uk not in true_undir and uk not in used_undir:
                    td, sd, order = get_geom(u_i, v_j)
                    f_ev, s_ev = (u_i, v_j) if order > 0 else (v_j, u_i)
                    g2_pool.append((f_ev, s_ev, td, sd, uk))

        for e in colliding_true:
            best_c = None
            best_csc: Optional[float] = None
            log_td_t = math.log1p(e.token_distance)
            same_s_t = e.sentence_distance == 0
            lu_t, lv_t = ev_len[e.source_event_id], ev_len[e.target_event_id]
            for f_ev, s_ev, td, sd, uk in g2_pool:
                if uk in used_undir:
                    continue
                cu, cv = (f_ev, s_ev) if e.text_order > 0 else (s_ev, f_ev)
                sc = (
                    abs(math.log1p(td) - log_td_t)
                    + (2.0 if ((sd == 0) != same_s_t) else 0.0)
                    + 0.5 * (abs(ev_len[cu] - lu_t) + abs(ev_len[cv] - lv_t))
                )
                if best_csc is None or sc < best_csc:
                    best_csc = sc
                    best_c = (cu, cv, td, sd, e.text_order, uk)
            if best_c is not None:
                cu, cv, td, sd, order, uk = best_c
                shuf_edges.append(
                    DirectedWindowEdge(
                        source_event_id=cu,
                        target_event_id=cv,
                        relation_type=e.relation_type,
                        tier="G2",
                        token_distance=td,
                        sentence_distance=sd,
                        text_order=order,
                    )
                )
                used_undir.add(uk)
                n_g2_rewired += 1
            elif o_evs:
                best_fb = None
                best_fsc: Optional[float] = None
                for ce in c_evs:
                    for oe in o_evs:
                        uk = (ce, oe) if ce < oe else (oe, ce)
                        if uk in used_undir:
                            continue
                        td, sd, order = get_geom(ce, oe)
                        sc = abs(math.log1p(td) - log_td_t) + (2.0 if ((sd == 0) != same_s_t) else 0.0)
                        if best_fsc is None or sc < best_fsc:
                            best_fsc = sc
                            best_fb = (ce, oe, td, sd, order, uk)
                if best_fb is not None:
                    ce, oe, td, sd, order, uk = best_fb
                    shuf_edges.append(
                        DirectedWindowEdge(
                            source_event_id=ce,
                            target_event_id=oe,
                            relation_type=e.relation_type,
                            tier="G1_FB",
                            token_distance=td,
                            sentence_distance=sd,
                            text_order=order,
                        )
                    )
                    used_undir.add(uk)
                    n_g1_fb += 1
                else:
                    n_unmatched += 1
            else:
                n_unmatched += 1

    return MatchedShuffledGraph(
        window_id=window.window_id,
        edges=tuple(shuf_edges),
        num_true_edges=m,
        num_g2_matched=n_perm_direct + n_g2_rewired,
        num_g1_fallback=n_g1_fb,
        num_unmatched=n_unmatched,
        num_perm_direct=n_perm_direct,
        num_g2_rewired=n_g2_rewired,
    )


def build_corpus_matched_shuffled_graphs(
    windows: Sequence[WindowMaskInput | DocumentWindow | Dict],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    base_seed: int,
) -> Dict[str, MatchedShuffledGraph]:
    """Precompute deterministic M6 matched pseudo-edge graphs for all windows."""
    out: Dict[str, MatchedShuffledGraph] = {}
    for raw_w in windows:
        w = normalize_window_input(raw_w)
        out[w.window_id] = build_matched_shuffled_graph(w, graphs_by_wid[w.window_id], base_seed=base_seed)
    return out


@dataclass(frozen=True)
class CoordinatedPairSelection:
    """One coordinated (masked target event, protected partner event) choice."""

    target_event_id: str
    partner_event_id: str
    masked_role: str  # "effect", "cause", or "causal_target" (G1_FB)
    edge_relation_type: str
    edge_tier: str  # "TRUE", "G2", "G1_FB"
    token_distance: int
    sentence_distance: int
    text_order: int
    target_num_tokens: int
    partner_num_tokens: int
    target_graph_degree: int
    partner_graph_degree: int
    target_true_degree: int
    partner_true_degree: int


@dataclass
class CausalPairSelectionDiagnostics:
    """Rich Stage 8B edge-masking diagnostics alongside standard MaskSelectionResult."""

    selection: MaskSelectionResult
    coordinated_pairs: Tuple[CoordinatedPairSelection, ...]
    protected_event_ids: Tuple[str, ...]
    protected_positions: Tuple[int, ...]
    num_eligible_graph_edges: int
    num_protection_blocks: int  # Candidate targets blocked specifically by partner protection
    num_quota_lookahead_blocks: int  # Candidate targets rejected to preserve exact quota E
    used_other_event_fill: bool
    used_unbanned_causal_fill_fallback: bool
    num_unbanned_causal_fill_tokens: int
    no_edge_window_fallback: bool
    g1_fallback_pairs_selected: int


def _can_reach_exact_quota(
    mentions: Sequence[MentionSpec],
    banned_mention_indices: Set[int],
    fixed_positions: Set[int],
    target_E: int,
) -> bool:
    """Exact DP feasibility lookahead: can remaining unbanned complete mentions reach target_E?"""
    rem = target_E - len(fixed_positions)
    if rem < 0:
        return False
    if rem == 0:
        return True
    avail = [
        m
        for idx, m in enumerate(mentions)
        if idx not in banned_mention_indices and not (set(m.positions) & fixed_positions)
    ]
    if not avail:
        return False
    components = _build_mention_components(avail, priority_flags=[False] * len(avail))
    reach = [False] * (rem + 1)
    reach[0] = True
    for comp_opts in components:
        dts = sorted({opt.delta_total for opt in comp_opts if opt.delta_total <= rem})
        new_reach = [False] * (rem + 1)
        for t in range(rem + 1):
            if reach[t]:
                for dt in dts:
                    if t + dt <= rem:
                        new_reach[t + dt] = True
        reach = new_reach
        if reach[rem]:
            return True
    return reach[rem]


def select_causal_pair_targets_for_window(
    window: WindowMaskInput | DocumentWindow | Dict,
    graph: WindowCausalGraph,
    method: str,
    base_seed: int,
    exposure_id: int = 0,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    matched_shuffled_graph: Optional[MatchedShuffledGraph] = None,
    share_non_event_samples: bool = True,
) -> CausalPairSelectionDiagnostics:
    """Select MLM targets for one window under M5 (true causal edges) or M6 (matched shuffled edges)."""
    if method not in STAGE8B_METHODS:
        raise ValueError(f"Expected method in {STAGE8B_METHODS}, got {method!r}")
    if method == "M6" and matched_shuffled_graph is None:
        matched_shuffled_graph = build_matched_shuffled_graph(
            normalize_window_input(window), graph, base_seed=base_seed
        )

    w = normalize_window_input(window)
    eligible = w.eligible_positions
    eligible_set = set(eligible)
    all_event_set = set(w.all_event_positions)
    true_causal_set = set(w.causal_event_positions)
    other_event_set = set(w.other_event_positions)
    partial_event_set = set(w.partial_event_positions) - all_event_set
    non_event_pool = sorted(eligible_set - all_event_set - partial_event_set)

    N = len(eligible)
    B, R, E = compute_common_event_quota(w, mlm_rate=mlm_rate, event_budget_cap=event_budget_cap)

    active_edges: Tuple[DirectedWindowEdge, ...] = (
        graph.true_edges if method == "M5" else matched_shuffled_graph.edges  # type: ignore[union-attr]
    )

    if B <= 0 or N == 0:
        empty_sel = MaskSelectionResult(
            window_id=w.window_id,
            doc_id=w.doc_id,
            method=method,
            num_eligible=N,
            total_budget_B=B,
            nominal_event_cap_R=R,
            common_event_quota_E=E,
            selected_positions=(),
            selected_event_positions=(),
            selected_non_event_positions=(),
            selected_partial_positions=(),
            selected_mention_ids=(),
            selected_event_ids=(),
            num_true_causal_tokens=0,
            num_other_event_tokens=0,
            num_partial_event_tokens=0,
            num_non_event_tokens=0,
            num_shuffled_participant_tokens=0,
            event_cap_shortfall=max(0, R - E),
            causal_quota_shortfall=0,
            non_event_shortfall_fallback=False,
            num_complete_triggers_selected=0,
            num_partial_trigger_selections=0,
            selected_trigger_lengths=(),
        )
        return CausalPairSelectionDiagnostics(
            selection=empty_sel,
            coordinated_pairs=(),
            protected_event_ids=(),
            protected_positions=(),
            num_eligible_graph_edges=len(active_edges),
            num_protection_blocks=0,
            num_quota_lookahead_blocks=0,
            used_other_event_fill=False,
            used_unbanned_causal_fill_fallback=False,
            num_unbanned_causal_fill_tokens=0,
            no_edge_window_fallback=(len(active_edges) == 0),
            g1_fallback_pairs_selected=0,
        )

    rng_ev = random.Random(derive_seed(base_seed, f"event_select_{method}", w.window_id, exposure_id))

    # Build adjacency maps for the active graph and true graph (for diagnostics)
    active_adj: Dict[str, Set[str]] = defaultdict(set)
    for e in active_edges:
        active_adj[e.source_event_id].add(e.target_event_id)
        active_adj[e.target_event_id].add(e.source_event_id)

    true_adj: Dict[str, Set[str]] = defaultdict(set)
    for e in graph.true_edges:
        true_adj[e.source_event_id].add(e.target_event_id)
        true_adj[e.target_event_id].add(e.source_event_id)

    ev_pos = {eid: set(pos) for eid, pos in graph.event_positions.items()}
    ev_midxs = {eid: set(midxs) for eid, midxs in graph.event_mention_indices.items()}

    selected_evs: Set[str] = set()
    protected_evs: Set[str] = set()
    selected_event_set: Set[int] = set()
    selected_mention_indices: Set[int] = set()
    banned_midxs: Set[int] = set()
    coord_pairs: List[CoordinatedPairSelection] = []
    num_protection_blocks = 0
    num_quota_lookahead_blocks = 0
    no_edge_fallback = len(active_edges) == 0

    if E > 0 and active_edges:
        edge_order = list(active_edges)
        rng_ev.shuffle(edge_order)
        # Balanced 50/50 bidirectional orientation per exposure
        orientations = [i % 2 for i in range(len(edge_order))]
        rng_ev.shuffle(orientations)

        def _try_select_edge_endpoint(edge: DirectedWindowEdge, mask_effect: bool) -> bool:
            nonlocal num_protection_blocks, num_quota_lookahead_blocks
            if edge.tier == "G1_FB":
                # In tiny-window G1 fallback, target the causal endpoint and protect the non-causal partner
                t_ev, p_ev, role = edge.source_event_id, edge.target_event_id, "causal_target"
            elif mask_effect:
                t_ev, p_ev, role = edge.target_event_id, edge.source_event_id, "effect"
            else:
                t_ev, p_ev, role = edge.source_event_id, edge.target_event_id, "cause"

            if t_ev in selected_evs:
                return False
            if t_ev in protected_evs or p_ev in selected_evs or (active_adj[t_ev] & selected_evs):
                num_protection_blocks += 1
                return False

            new_prot = (active_adj[t_ev] | {p_ev}) - protected_evs
            t_positions = ev_pos[t_ev]
            new_pos = selected_event_set | t_positions
            if len(new_pos) > E:
                num_quota_lookahead_blocks += 1
                return False

            # Ensure no token overlap between selected positions and protected partner spans
            prot_positions: Set[int] = set()
            for pe in protected_evs | new_prot:
                prot_positions.update(ev_pos[pe])
            if new_pos & prot_positions:
                num_protection_blocks += 1
                return False

            new_banned = set(banned_midxs) | ev_midxs[t_ev]
            for pe in new_prot:
                new_banned |= ev_midxs[pe]

            if not _can_reach_exact_quota(w.complete_mentions, new_banned, new_pos, E):
                num_quota_lookahead_blocks += 1
                return False

            # Commit coordinated selection + partner protection
            selected_evs.add(t_ev)
            protected_evs.update(new_prot)
            selected_event_set.update(t_positions)
            selected_mention_indices.update(ev_midxs[t_ev])
            banned_midxs.clear()
            banned_midxs.update(new_banned)

            coord_pairs.append(
                CoordinatedPairSelection(
                    target_event_id=t_ev,
                    partner_event_id=p_ev,
                    masked_role=role,
                    edge_relation_type=edge.relation_type,
                    edge_tier=edge.tier,
                    token_distance=edge.token_distance,
                    sentence_distance=edge.sentence_distance,
                    text_order=edge.text_order,
                    target_num_tokens=len(t_positions),
                    partner_num_tokens=len(ev_pos[p_ev]),
                    target_graph_degree=len(active_adj[t_ev]),
                    partner_graph_degree=len(active_adj[p_ev]),
                    target_true_degree=len(true_adj[t_ev]),
                    partner_true_degree=len(true_adj[p_ev]),
                )
            )
            return True

        # Pass 1: Strict assigned orientation (balanced 50% effect / 50% cause)
        for edge, ori in zip(edge_order, orientations):
            _try_select_edge_endpoint(edge, mask_effect=(ori == 0))
            if len(selected_event_set) == E:
                break

        # Pass 2: Reverse orientation only if event budget still remains
        if len(selected_event_set) < E:
            for edge, ori in zip(edge_order, orientations):
                if edge.tier == "G1_FB":
                    continue
                _try_select_edge_endpoint(edge, mask_effect=(ori != 0))
                if len(selected_event_set) == E:
                    break

    # Fill any remaining event tokens E - len(selected_event_set) via exact DP
    # Preferring non-causal ("other") events first keeps protected partners untouched and avoids
    # accidental co-masking of unvisited causal edges.
    rem_E = E - len(selected_event_set)
    used_other_fill = False
    used_unbanned_causal_fb = False
    num_unbanned_causal_fb_toks = 0

    if rem_E > 0:
        avail_pairs = [
            (orig_idx, m)
            for orig_idx, m in enumerate(w.complete_mentions)
            if orig_idx not in banned_midxs and not (set(m.positions) & selected_event_set)
        ]
        avail_mentions = [m for _, m in avail_pairs]
        prio_other = [not m.is_true_causal for m in avail_mentions]
        comps = _build_mention_components(avail_mentions, priority_flags=prio_other)
        fill_local_idxs, fill_pos, achieved_other = _select_spans_exact_dp(
            comps, target_E=rem_E, maximize_priority=True, rng=rng_ev
        )
        selected_event_set.update(fill_pos)
        for lidx in fill_local_idxs:
            orig_idx, m = avail_pairs[lidx]
            selected_mention_indices.add(orig_idx)
            selected_evs.add(m.event_id)
        if achieved_other > 0:
            used_other_fill = True
        if achieved_other < rem_E:
            used_unbanned_causal_fb = True
            num_unbanned_causal_fb_toks = rem_E - achieved_other

    # Fill remaining B - E non-event positions using exact Stage 2/5 shared RNG stream
    rem_needed = B - len(selected_event_set)
    rng_ne_ns = "non_event_select_shared" if share_non_event_samples else f"non_event_select_{method}"
    rng_ne = random.Random(derive_seed(base_seed, rng_ne_ns, w.window_id, exposure_id))

    selected_partial_set: Set[int] = set()
    non_event_shortfall_fallback = False
    if rem_needed <= len(non_event_pool):
        selected_non_event_set = set(rng_ne.sample(non_event_pool, rem_needed))
    else:
        non_event_shortfall_fallback = True
        selected_non_event_set = set(non_event_pool)
        still_needed = rem_needed - len(selected_non_event_set)
        partial_sorted = sorted(partial_event_set)
        if still_needed <= len(partial_sorted):
            selected_partial_set = set(rng_ne.sample(partial_sorted, still_needed))
        else:
            selected_partial_set = set(partial_sorted)
            still_needed -= len(selected_partial_set)
            leftover = sorted(
                eligible_set - selected_event_set - selected_non_event_set - selected_partial_set
            )
            extra = set(rng_ne.sample(leftover, min(still_needed, len(leftover))))
            selected_event_set = selected_event_set | (extra & all_event_set)

    selected_set = selected_event_set | selected_non_event_set | selected_partial_set
    sel_m_partial = sum(
        1
        for m in w.complete_mentions
        if (set(m.positions) & selected_set) and not set(m.positions).issubset(selected_set)
    )

    # Strict invariants matching Stage 2/5
    assert len(selected_set) == B, f"{method} budget mismatch: {len(selected_set)} != {B}"
    assert selected_set.issubset(eligible_set), f"{method} selected non-eligible token!"
    if not non_event_shortfall_fallback:
        assert len(selected_event_set) == E, f"{method} event quota mismatch: {len(selected_event_set)} != {E}"
        assert sel_m_partial == 0, f"{method} partial trigger selection violation: {sel_m_partial}"

    protected_pos_set: Set[int] = set()
    for pe in protected_evs:
        protected_pos_set.update(ev_pos[pe])
    assert not (selected_event_set & protected_pos_set), f"{method} selected a protected partner position!"

    n_true_causal = len(selected_set & true_causal_set)
    n_other_ev = len(selected_set & other_event_set)
    n_partial = len(selected_set & partial_event_set)
    n_non_ev = len(selected_set) - n_true_causal - n_other_ev - n_partial
    assert n_non_ev >= 0

    sorted_midxs = sorted(selected_mention_indices)
    sel_mentions = [w.complete_mentions[i] for i in sorted_midxs]
    sel_result = MaskSelectionResult(
        window_id=w.window_id,
        doc_id=w.doc_id,
        method=method,
        num_eligible=N,
        total_budget_B=B,
        nominal_event_cap_R=R,
        common_event_quota_E=E,
        selected_positions=tuple(sorted(selected_set)),
        selected_event_positions=tuple(sorted(selected_event_set)),
        selected_non_event_positions=tuple(sorted(selected_non_event_set)),
        selected_partial_positions=tuple(sorted(selected_partial_set)),
        selected_mention_ids=tuple(m.mention_id for m in sel_mentions),
        selected_event_ids=tuple(sorted({m.event_id for m in sel_mentions})),
        num_true_causal_tokens=n_true_causal,
        num_other_event_tokens=n_other_ev,
        num_partial_event_tokens=n_partial,
        num_non_event_tokens=n_non_ev,
        num_shuffled_participant_tokens=0,
        event_cap_shortfall=max(0, R - E),
        causal_quota_shortfall=0,
        non_event_shortfall_fallback=non_event_shortfall_fallback,
        num_complete_triggers_selected=len(sel_mentions),
        num_partial_trigger_selections=sel_m_partial,
        selected_trigger_lengths=tuple(len(m.positions) for m in sel_mentions),
    )

    return CausalPairSelectionDiagnostics(
        selection=sel_result,
        coordinated_pairs=tuple(coord_pairs),
        protected_event_ids=tuple(sorted(protected_evs)),
        protected_positions=tuple(sorted(protected_pos_set)),
        num_eligible_graph_edges=len(active_edges),
        num_protection_blocks=num_protection_blocks,
        num_quota_lookahead_blocks=num_quota_lookahead_blocks,
        used_other_event_fill=used_other_fill,
        used_unbanned_causal_fill_fallback=used_unbanned_causal_fb,
        num_unbanned_causal_fill_tokens=num_unbanned_causal_fb_toks,
        no_edge_window_fallback=no_edge_fallback,
        g1_fallback_pairs_selected=sum(1 for cp in coord_pairs if cp.edge_tier == "G1_FB"),
    )


class CausalPairMLMCollator:
    """Dynamic-padding MLM data collator for Stage 8B M5 and M6.

    Model-facing output strictly contains ``{"input_ids", "attention_mask", "labels"}`` —
    identical to Stage 2/5's ``CausalGuidedMLMCollator``. Causal edges and partner-protection
    metadata never enter the Transformer.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        graphs_by_wid: Dict[str, WindowCausalGraph],
        method: str = "M5",
        mlm_rate: float = 0.15,
        event_budget_cap: float = 0.25,
        base_seed: int = 42,
        exposure_id: int = 0,
        matched_shuffled_graphs: Optional[Dict[str, MatchedShuffledGraph]] = None,
        share_non_event_samples: bool = True,
        mask_prob: float = 0.80,
        random_prob: float = 0.10,
        keep_prob: float = 0.10,
        pad_to_multiple_of: Optional[int] = None,
        record_diagnostics: bool = False,
        return_diagnostics: bool = False,
    ) -> None:
        if method not in STAGE8B_METHODS:
            raise ValueError(f"Unsupported Stage 8B method {method!r}; expected {STAGE8B_METHODS}")
        if method == "M6" and matched_shuffled_graphs is None:
            raise ValueError("M6 requires precomputed matched_shuffled_graphs.")

        self.tokenizer = tokenizer
        self.graphs_by_wid = graphs_by_wid
        self.method = method
        self.mlm_rate = float(mlm_rate)
        self.event_budget_cap = float(event_budget_cap)
        self.base_seed = int(base_seed)
        self.exposure_id = int(exposure_id)
        self.matched_shuffled_graphs = matched_shuffled_graphs or {}
        self.share_non_event_samples = bool(share_non_event_samples)
        self.mask_prob = float(mask_prob)
        self.random_prob = float(random_prob)
        self.keep_prob = float(keep_prob)
        self.pad_to_multiple_of = pad_to_multiple_of
        self.record_diagnostics = bool(record_diagnostics)
        self.return_diagnostics = bool(return_diagnostics)

        if tokenizer.pad_token_id is None or tokenizer.mask_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id and mask_token_id.")
        self.pad_token_id = int(tokenizer.pad_token_id)
        self.mask_token_id = int(tokenizer.mask_token_id)
        self.valid_random_token_ids = get_valid_random_vocab_ids(
            vocab_size=int(tokenizer.vocab_size),
            special_token_ids=tokenizer.all_special_ids,
        )
        self.last_batch_diagnostics: Optional[BatchDiagnostics] = None
        self.last_pair_diagnostics: Optional[List[CausalPairSelectionDiagnostics]] = None

    def set_epoch(self, epoch: int) -> None:
        self.exposure_id = int(epoch)

    def _compute_padded_len(self, max_len: int) -> int:
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                return max_len + (self.pad_to_multiple_of - rem)
        return max_len

    def __call__(
        self, features: Sequence[WindowMaskInput | DocumentWindow | Dict]
    ) -> Dict[str, object]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        normalized: List[Tuple[WindowMaskInput, int]] = []
        for item in features:
            item_exposure = self.exposure_id
            if isinstance(item, dict) and "exposure_id" in item:
                item_exposure = int(item["exposure_id"])
            normalized.append((normalize_window_input(item), item_exposure))

        corrupted_seqs: List[List[int]] = []
        attn_seqs: List[List[int]] = []
        label_seqs: List[List[int]] = []
        selections: List[MaskSelectionResult] = []
        corruptions: List[CorruptionResult] = []
        pair_diags: List[CausalPairSelectionDiagnostics] = []

        for w, exp_id in normalized:
            graph = self.graphs_by_wid[w.window_id]
            shuf_g = self.matched_shuffled_graphs.get(w.window_id) if self.method == "M6" else None
            pdiag = select_causal_pair_targets_for_window(
                window=w,
                graph=graph,
                method=self.method,
                base_seed=self.base_seed,
                exposure_id=exp_id,
                mlm_rate=self.mlm_rate,
                event_budget_cap=self.event_budget_cap,
                matched_shuffled_graph=shuf_g,
                share_non_event_samples=self.share_non_event_samples,
            )
            sel = pdiag.selection
            corr = apply_mlm_corruption(
                input_ids=w.input_ids,
                selected_positions=sel.selected_positions,
                mask_token_id=self.mask_token_id,
                valid_random_token_ids=self.valid_random_token_ids,
                base_seed=self.base_seed,
                window_id=w.window_id,
                exposure_id=exp_id,
                mask_prob=self.mask_prob,
                random_prob=self.random_prob,
                keep_prob=self.keep_prob,
            )
            corrupted_seqs.append(corr.corrupted_input_ids)
            attn_seqs.append(list(w.attention_mask))
            label_seqs.append(corr.labels)
            if self.record_diagnostics or self.return_diagnostics:
                selections.append(sel)
                corruptions.append(corr)
                pair_diags.append(pdiag)

        max_len = max(len(seq) for seq in corrupted_seqs)
        padded_len = self._compute_padded_len(max_len)

        padded_input_ids: List[List[int]] = []
        padded_attention_mask: List[List[int]] = []
        padded_labels: List[List[int]] = []
        for ids, attn, lbls in zip(corrupted_seqs, attn_seqs, label_seqs):
            pad_n = padded_len - len(ids)
            if pad_n > 0:
                padded_input_ids.append(ids + [self.pad_token_id] * pad_n)
                padded_attention_mask.append(attn + [0] * pad_n)
                padded_labels.append(lbls + [-100] * pad_n)
            else:
                padded_input_ids.append(ids)
                padded_attention_mask.append(attn)
                padded_labels.append(lbls)

        batch: Dict[str, object] = {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }

        if self.record_diagnostics or self.return_diagnostics:
            diag = BatchDiagnostics(
                method=self.method,
                base_seed=self.base_seed,
                exposure_id=self.exposure_id,
                batch_size=len(features),
                padded_seq_len=padded_len,
                selections=selections,
                corruptions=corruptions,
            )
            self.last_batch_diagnostics = diag
            self.last_pair_diagnostics = pair_diags
            if self.return_diagnostics:
                batch["diagnostics"] = diag

        return batch


def build_partner_visibility_mlm_diagnostic(
    dev_windows: Sequence[WindowMaskInput],
    dev_graphs: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 999,
) -> Dict[str, List[Dict]]:
    """Build fixed paired internal_dev MLM diagnostic inputs (identical across all encoders M0-M6).

    For each eligible causal event u in internal_dev that has:
      - a true in-window causal partner p_true (connected via CAUSE or PRECONDITION), AND
      - a distance-matched non-causal G2 participant event p_ctrl (not causally connected to u)
    constructs TWO paired diagnostic inputs evaluating MLM prediction on the EXACT SAME
    masked target positions of u (with identical mask count in both conditions):
      1. ``true_partner_visible``: u is masked (scored), p_ctrl is masked (unscored distractor),
         p_true remains completely visible.
      2. ``matched_partner_visible``: u is masked (scored), p_true is masked (unscored),
         p_ctrl remains completely visible.

    Directly measures how strongly each encoder (M0-M6) leverages a visible true causal
    partner versus a distance-matched non-causal participant when predicting a masked causal
    trigger.
    """
    mask_id = int(tokenizer.mask_token_id)
    rng = random.Random(derive_seed(seed, "stage8b_partner_vis_mlm_diag"))

    true_vis_records: List[Dict] = []
    ctrl_vis_records: List[Dict] = []

    for w in dev_windows:
        g = dev_graphs[w.window_id]
        if not g.true_edges or len(g.causal_event_ids) < 3:
            continue

        # Build true adjacency
        true_adj: Dict[str, List[Tuple[str, str, int, int]]] = defaultdict(list)
        for e in g.true_edges:
            true_adj[e.source_event_id].append((e.target_event_id, "cause", e.token_distance, e.sentence_distance))
            true_adj[e.target_event_id].append((e.source_event_id, "effect", e.token_distance, e.sentence_distance))

        c_evs = list(g.causal_event_ids)
        ev_pos = g.event_positions

        # Evaluate up to 4 balanced target events per window to keep runtime fast (~1-2s) & balanced
        cand_targets = [eid for eid in c_evs if eid in true_adj]
        rng.shuffle(cand_targets)
        added_in_win = 0

        for u in cand_targets:
            if added_in_win >= 4:
                break
            u_pos = set(ev_pos[u])
            if not u_pos:
                continue
            # Pick one true partner deterministically (prefer single-span/compact partners <= 3 tokens
            # so paired Condition A vs B have closely matched total <mask> counts)
            partners = [p for p in true_adj[u] if 1 <= len(ev_pos[p[0]]) <= 3]
            if not partners:
                continue
            rng.shuffle(partners)
            p_true, u_role, td_true, sd_true = partners[0]
            pt_pos = set(ev_pos[p_true])
            if not pt_pos or (u_pos & pt_pos):
                continue

            # Find closest-distance non-causal G2 event p_ctrl matching partner token length
            u_true_nbrs = {nbr for nbr, _, _, _ in true_adj[u]} | {u}
            best_ctrl = None
            best_sc: Optional[float] = None
            for cand in c_evs:
                if cand in u_true_nbrs:
                    continue
                pc_pos = set(ev_pos[cand])
                if not pc_pos or len(pc_pos) > 3 or (pc_pos & u_pos) or (pc_pos & pt_pos):
                    continue
                if abs(len(pc_pos) - len(pt_pos)) > 1:
                    continue
                td_c, sd_c, _ = _closest_pair_geometry(
                    w, g.mention_sent_ids, g.event_mention_indices[u], g.event_mention_indices[cand]
                )
                sc = (
                    abs(math.log1p(td_c) - math.log1p(td_true))
                    + (1.5 if ((sd_c == 0) != (sd_true == 0)) else 0.0)
                    + 3.0 * abs(len(pc_pos) - len(pt_pos))
                )
                if best_sc is None or sc < best_sc:
                    best_sc = sc
                    best_ctrl = (cand, pc_pos, td_c, sd_c)

            if best_ctrl is None:
                continue
            p_ctrl, pc_pos, td_ctrl, sd_ctrl = best_ctrl

            # Condition A: mask u (scored) + mask p_ctrl (unscored); p_true visible
            ids_a = list(w.input_ids)
            lbls_a = [-100] * len(ids_a)
            for p in u_pos:
                lbls_a[p] = ids_a[p]
                ids_a[p] = mask_id
            for p in pc_pos:
                ids_a[p] = mask_id

            # Condition B: mask u (scored) + mask p_true (unscored); p_ctrl visible
            ids_b = list(w.input_ids)
            lbls_b = [-100] * len(ids_b)
            for p in u_pos:
                lbls_b[p] = ids_b[p]
                ids_b[p] = mask_id
            for p in pt_pos:
                ids_b[p] = mask_id

            meta = {
                "window_id": w.window_id,
                "doc_id": w.doc_id,
                "target_event_id": u,
                "target_role": u_role,
                "true_partner_event_id": p_true,
                "ctrl_partner_event_id": p_ctrl,
                "true_partner_tok_dist": td_true,
                "ctrl_partner_tok_dist": td_ctrl,
                "true_partner_within_sent": (sd_true == 0),
                "ctrl_partner_within_sent": (sd_ctrl == 0),
                "num_target_tokens": len(u_pos),
            }
            true_vis_records.append(
                {**meta, "input_ids": ids_a, "attention_mask": list(w.attention_mask), "labels": lbls_a}
            )
            ctrl_vis_records.append(
                {**meta, "input_ids": ids_b, "attention_mask": list(w.attention_mask), "labels": lbls_b}
            )
            added_in_win += 1

    return {
        "true_partner_visible": true_vis_records,
        "matched_partner_visible": ctrl_vis_records,
    }
