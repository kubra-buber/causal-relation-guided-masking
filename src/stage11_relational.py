"""Stage 11 directional relational pair construction, M8 constrained graph rewiring, and sampling audit.

Key invariants:
  - Uses ONLY MAVEN-ERE training documents and annotations (strictly never touches dev/held-out).
  - Restricts relational supervision to complete, uncorrupted (non-MLM-target) visible trigger spans
    within each window without modifying M2's MLM masks.
  - Excludes bidirectional annotated positives from reversed-positive hard negatives.
  - Constructs M8 via document-level degree- and proximity-preserving directed graph rewiring that
    destroys true causal edge labels while matching positive/negative counts, causal-participant
    frequencies, directed degree distributions, and distance/sentence-scope statistics as closely
    as structurally feasible.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.dataset import ParsedDocument
from src.masking import MentionSpec, WindowMaskInput, derive_seed, select_targets_for_window


@dataclass(frozen=True)
class SampledRelPair:
    """One sampled directed mention pair for auxiliary relational supervision inside a window."""

    src_span: Tuple[int, int]
    tgt_span: Tuple[int, int]
    src_event_id: str
    tgt_event_id: str
    label: int  # 1 = positive (true for M7, shuffled for M8), 0 = negative
    pool: str  # "pos", "rev_neg", "g2_hard_neg", "ord_neg"
    relation_type: str  # "CAUSE", "PRECONDITION", "BOTH", "SHUFFLED_POS", or "NONE"
    is_within_sentence: bool
    abs_sent_dist: int
    abs_tok_dist: int
    is_forward: bool


@dataclass
class DocRelationGraph:
    """Document-level directed causal graph (either true M7 or constrained shuffled M8)."""

    doc_id: str
    edges: Set[Tuple[str, str]]  # directed (src_event_id, tgt_event_id)
    edge_types: Dict[Tuple[str, str], str]
    participants: Set[str]


def _event_min_word_distance(doc: ParsedDocument, eid_a: str, eid_b: str) -> Tuple[int, bool]:
    """Return (min_word_distance, any_same_sentence) between two events in a document."""
    ev_a = doc.events[eid_a]
    ev_b = doc.events[eid_b]
    min_w = 10**9
    same_s = False
    for ma in ev_a.mentions:
        a0, a1 = ma.doc_word_offset
        for mb in ev_b.mentions:
            b0, b1 = mb.doc_word_offset
            if ma.sent_id == mb.sent_id:
                same_s = True
            if a1 <= b0:
                d = b0 - a1
            elif b1 <= a0:
                d = a0 - b1
            else:
                d = 0
            if d < min_w:
                min_w = d
    return int(min_w), bool(same_s)


def build_true_doc_relation_graphs(
    parsed_docs: Sequence[ParsedDocument],
    allowed_doc_ids: Optional[Set[str]] = None,
) -> Dict[str, DocRelationGraph]:
    """Build true directed causal relation graphs from MAVEN-ERE training ParsedDocuments."""
    graphs: Dict[str, DocRelationGraph] = {}
    for doc in parsed_docs:
        if allowed_doc_ids is not None and doc.doc_id not in allowed_doc_ids:
            graphs[doc.doc_id] = DocRelationGraph(doc.doc_id, set(), {}, set())
            continue
        edges: Set[Tuple[str, str]] = set()
        raw_types: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        parts: Set[str] = set()
        for rel in doc.causal_relations:
            if rel.source_event_id == rel.target_event_id:
                continue
            if rel.source_event_id not in doc.events or rel.target_event_id not in doc.events:
                continue
            e = (rel.source_event_id, rel.target_event_id)
            edges.add(e)
            raw_types[e].add(str(rel.relation_type))
            parts.add(rel.source_event_id)
            parts.add(rel.target_event_id)
        edge_types = {
            e: ("BOTH" if len(ts) > 1 else next(iter(ts))) for e, ts in raw_types.items()
        }
        graphs[doc.doc_id] = DocRelationGraph(
            doc_id=doc.doc_id,
            edges=edges,
            edge_types=edge_types,
            participants=parts,
        )
    return graphs


def build_constrained_shuffled_relation_graphs(
    parsed_docs: Sequence[ParsedDocument],
    base_seed: int,
    allowed_doc_ids: Optional[Set[str]] = None,
    swap_passes: int = 12,
) -> Tuple[Dict[str, DocRelationGraph], Dict[str, object]]:
    """Construct M8 via document-level degree- and proximity-preserving directed graph rewiring.

    Phase 1: Directed 2-edge swaps (u->v, x->y) => (u->y, x->v) over true causal participants that
             strictly preserve exact node out-degrees, in-degrees, participant set, and edge count
             while avoiding true edges and preferring proximity/within-sentence preservation.
    Phase 2: Eliminate remaining true-edge conflicts by substituting closest distance- and
             within-sentence-matched non-true directed pairs (preferring true causal participants
             and nodes with degree deficit).
    """
    true_graphs = build_true_doc_relation_graphs(parsed_docs, allowed_doc_ids=allowed_doc_ids)
    shuf_graphs: Dict[str, DocRelationGraph] = {}

    total_true_edges = 0
    total_shuf_edges = 0
    accidental_exact_overlap = 0
    accidental_reverse_overlap = 0
    true_within_sent = 0
    shuf_within_sent = 0
    true_dists: List[int] = []
    shuf_dists: List[int] = []
    true_out_degs: Counter = Counter()
    shuf_out_degs: Counter = Counter()
    true_in_degs: Counter = Counter()
    shuf_in_degs: Counter = Counter()
    part_jaccard_vals: List[float] = []

    for doc in parsed_docs:
        tg = true_graphs[doc.doc_id]
        if not tg.edges:
            shuf_graphs[doc.doc_id] = DocRelationGraph(doc.doc_id, set(), {}, set())
            continue

        rng = random.Random(derive_seed(base_seed, "stage11_m8_rewire", doc.doc_id))
        true_edges = set(tg.edges)
        all_eids = sorted(doc.events.keys())
        part_eids = sorted(tg.participants)

        # Cache pairwise word distances and within-sentence flags among document events
        dist_cache: Dict[Tuple[str, str], Tuple[int, bool]] = {}

        def _pair_geo(a: str, b: str) -> Tuple[int, bool]:
            k = (a, b) if a < b else (b, a)
            if k not in dist_cache:
                dist_cache[k] = _event_min_word_distance(doc, a, b)
            return dist_cache[k]

        cur_edges: List[Tuple[str, str]] = sorted(true_edges)
        cur_set: Set[Tuple[str, str]] = set(cur_edges)

        # Phase 1: Proximity-aware degree-preserving directed 2-edge swaps
        m = len(cur_edges)
        if m >= 2:
            n_attempts = max(20, m * swap_passes)
            for _ in range(n_attempts):
                i = rng.randrange(m)
                j = rng.randrange(m - 1)
                if j >= i:
                    j += 1
                u, v = cur_edges[i]
                x, y = cur_edges[j]
                if u == x or v == y or u == y or x == v:
                    continue
                e1_new = (u, y)
                e2_new = (x, v)
                if e1_new in cur_set or e2_new in cur_set:
                    continue
                # Never swap INTO a true edge; strongly prefer swapping OUT of true edges
                old_conflicts = int((u, v) in true_edges) + int((x, y) in true_edges)
                new_conflicts = int(e1_new in true_edges) + int(e2_new in true_edges)
                if new_conflicts > 0:
                    continue

                d_uv, s_uv = _pair_geo(u, v)
                d_xy, s_xy = _pair_geo(x, y)
                d_uy, s_uy = _pair_geo(u, y)
                d_xv, s_xv = _pair_geo(x, v)

                old_s = int(s_uv) + int(s_xy)
                new_s = int(s_uy) + int(s_xv)
                dist_delta = abs((d_uy + d_xv) - (d_uv + d_xy))

                if old_conflicts > 0:
                    # Preserve within-sentence count & proximity so Phase 1 does not turn local edges into distant ones
                    accept = (new_s >= old_s) and (dist_delta <= 80)
                else:
                    if new_s == old_s and dist_delta <= 40:
                        accept = True
                    elif new_s == old_s and rng.random() < 0.25:
                        accept = True
                    else:
                        accept = False

                if accept:
                    cur_set.remove((u, v))
                    cur_set.remove((x, y))
                    cur_set.add(e1_new)
                    cur_set.add(e2_new)
                    cur_edges[i] = e1_new
                    cur_edges[j] = e2_new

        # Phase 2: Eliminate residual true-edge conflicts via matched non-true substitution
        remaining_conflicts = [e for e in sorted(cur_set) if e in true_edges]
        if remaining_conflicts:
            # Target degree counters from true graph
            tgt_out = Counter(u for u, _ in true_edges)
            tgt_in = Counter(v for _, v in true_edges)
            for conflict_e in remaining_conflicts:
                cur_set.remove(conflict_e)
                c_dist, c_same = _pair_geo(conflict_e[0], conflict_e[1])
                cur_out = Counter(u for u, _ in cur_set)
                cur_in = Counter(v for _, v in cur_set)

                # Prefer pairs within true causal participants, or allow all document events if no same-sent match exists
                cand_pools = [part_eids]
                if len(part_eids) < len(all_eids):
                    cand_pools.append(all_eids)

                c_src_pos = min(m.doc_word_offset[0] for m in doc.events[conflict_e[0]].mentions)
                c_tgt_pos = min(m.doc_word_offset[0] for m in doc.events[conflict_e[1]].mentions)
                c_fwd = c_src_pos < c_tgt_pos
                first_pos = {eid: min(m.doc_word_offset[0] for m in doc.events[eid].mentions) for eid in all_eids}

                chosen: Optional[Tuple[str, str]] = None
                best_overall_score = float("inf")
                best_overall_cands: List[Tuple[str, str]] = []
                for pool_idx, pool_nodes in enumerate(cand_pools):
                    pool_pen = 0.0 if pool_idx == 0 else 25.0
                    for u in pool_nodes:
                        for v in pool_nodes:
                            if u == v:
                                continue
                            cand = (u, v)
                            if cand in true_edges or cand in cur_set:
                                continue
                            rev_pen = 60.0 if (v, u) in true_edges else 0.0
                            deg_pen = 10.0 * (
                                max(0, cur_out[u] - tgt_out[u] + 1)
                                + max(0, cur_in[v] - tgt_in[v] + 1)
                            )
                            d_cand, s_cand = _pair_geo(u, v)
                            sent_pen = 0.0 if s_cand == c_same else 180.0
                            fwd_pen = 0.0 if (first_pos[u] < first_pos[v]) == c_fwd else 20.0
                            dist_pen = abs(d_cand - c_dist)
                            score = pool_pen + sent_pen + dist_pen + rev_pen + deg_pen + fwd_pen
                            if score < best_overall_score - 1e-9:
                                best_overall_score = score
                                best_overall_cands = [cand]
                            elif abs(score - best_overall_score) <= 1e-9:
                                best_overall_cands.append(cand)
                    # Stop early if we found a clean same-sentence / close-distance match within true participants
                    if pool_idx == 0 and best_overall_score < 120.0:
                        break
                if best_overall_cands:
                    chosen = rng.choice(best_overall_cands)

                if chosen is not None:
                    cur_set.add(chosen)
                else:
                    # Extremely tiny degenerate 2-event doc with bidirectional true edges: keep reverse or original
                    cur_set.add(conflict_e)

        shuf_parts = {u for u, _ in cur_set} | {v for _, v in cur_set}
        shuf_graphs[doc.doc_id] = DocRelationGraph(
            doc_id=doc.doc_id,
            edges=set(cur_set),
            edge_types={e: "SHUFFLED_POS" for e in cur_set},
            participants=shuf_parts,
        )

        # Accumulate audit statistics
        total_true_edges += len(true_edges)
        total_shuf_edges += len(cur_set)
        accidental_exact_overlap += len(cur_set & true_edges)
        accidental_reverse_overlap += sum(1 for u, v in cur_set if (v, u) in true_edges and (u, v) not in true_edges)

        t_out = Counter(u for u, _ in true_edges)
        t_in = Counter(v for _, v in true_edges)
        s_out = Counter(u for u, _ in cur_set)
        s_in = Counter(v for _, v in cur_set)
        for u in tg.participants:
            true_out_degs[t_out[u]] += 1
            true_in_degs[t_in[u]] += 1
        for u in shuf_parts:
            shuf_out_degs[s_out[u]] += 1
            shuf_in_degs[s_in[u]] += 1

        union_p = len(tg.participants | shuf_parts)
        part_jaccard_vals.append(len(tg.participants & shuf_parts) / max(1, union_p))

        for u, v in true_edges:
            d, s = _pair_geo(u, v)
            true_dists.append(d)
            true_within_sent += int(s)
        for u, v in cur_set:
            d, s = _pair_geo(u, v)
            shuf_dists.append(d)
            shuf_within_sent += int(s)

    def _tv_dist(c1: Counter, c2: Counter) -> float:
        n1 = max(1, sum(c1.values()))
        n2 = max(1, sum(c2.values()))
        keys = set(c1.keys()) | set(c2.keys())
        return 0.5 * sum(abs(c1[k] / n1 - c2[k] / n2) for k in keys)

    td_arr = np.array(true_dists, dtype=np.float64) if true_dists else np.array([0.0])
    sd_arr = np.array(shuf_dists, dtype=np.float64) if shuf_dists else np.array([0.0])

    audit = {
        "seed": int(base_seed),
        "total_true_edges": int(total_true_edges),
        "total_shuffled_edges": int(total_shuf_edges),
        "edge_count_exact_match": bool(total_true_edges == total_shuf_edges),
        "accidental_true_edge_overlap_count": int(accidental_exact_overlap),
        "accidental_true_edge_overlap_pct": round(100.0 * accidental_exact_overlap / max(1, total_true_edges), 4),
        "accidental_reverse_edge_overlap_count": int(accidental_reverse_overlap),
        "accidental_reverse_edge_overlap_pct": round(100.0 * accidental_reverse_overlap / max(1, total_true_edges), 4),
        "mean_participant_jaccard": round(float(np.mean(part_jaccard_vals)) if part_jaccard_vals else 0.0, 4),
        "out_degree_tv_distance": round(_tv_dist(true_out_degs, shuf_out_degs), 4),
        "in_degree_tv_distance": round(_tv_dist(true_in_degs, shuf_in_degs), 4),
        "true_within_sent_pct": round(100.0 * true_within_sent / max(1, total_true_edges), 4),
        "shuffled_within_sent_pct": round(100.0 * shuf_within_sent / max(1, total_shuf_edges), 4),
        "true_word_dist_mean": round(float(np.mean(td_arr)), 2),
        "true_word_dist_median": round(float(np.median(td_arr)), 2),
        "true_word_dist_p90": round(float(np.percentile(td_arr, 90)), 2),
        "shuffled_word_dist_mean": round(float(np.mean(sd_arr)), 2),
        "shuffled_word_dist_median": round(float(np.median(sd_arr)), 2),
        "shuffled_word_dist_p90": round(float(np.percentile(sd_arr, 90)), 2),
    }
    return shuf_graphs, audit


def sample_relational_pairs_for_window(
    window: WindowMaskInput,
    doc_graph: DocRelationGraph,
    mlm_selected_positions: Set[int],
    base_seed: int,
    exposure_id: int,
    visible_triggers_only: bool = True,
    target_neg_per_pos: int = 4,
    max_pos_per_window: int = 24,
    max_pairs_per_window: int = 128,
    distance_match_tol_tokens: int = 15,
    sent_id_by_mention_id: Optional[Dict[str, int]] = None,
) -> Tuple[List[SampledRelPair], Dict[str, int]]:
    """Deterministically sample positive and structured negative directional mention pairs for one window.

    Returns ``(sampled_pairs, stats)`` where ``stats`` tracks total vs visible mentions & positives.
    """
    complete_mentions = list(window.complete_mentions)
    truncated_mentions = 1 if len(window.partial_event_positions) > 0 else 0

    if visible_triggers_only:
        elig_mentions = [
            m
            for m in complete_mentions
            if all(pos not in mlm_selected_positions for pos in m.positions)
        ]
    else:
        elig_mentions = list(complete_mentions)

    masked_excluded_mentions = len(complete_mentions) - len(elig_mentions)

    # Helper for sentence id (fallback to 0 if not supplied)
    def _sent_of(m: MentionSpec) -> int:
        if sent_id_by_mention_id is not None and m.mention_id in sent_id_by_mention_id:
            return int(sent_id_by_mention_id[m.mention_id])
        return 0

    def _span_of(m: MentionSpec) -> Tuple[int, int]:
        return (int(m.window_subword_span[0]), int(m.window_subword_span[1]))

    def _pair_metrics(ms: MentionSpec, mt: MentionSpec) -> Tuple[bool, int, int, bool]:
        s_a, s_b = _sent_of(ms), _sent_of(mt)
        sdist = abs(s_a - s_b)
        a0, a1 = _span_of(ms)
        b0, b1 = _span_of(mt)
        tdist = (b0 - a1) if a1 <= b0 else ((a0 - b1) if b1 <= a0 else 0)
        return (sdist == 0), sdist, int(tdist), bool(a0 < b0)

    # Count all in-window positive mention pairs (before visibility filter) for audit transparency
    all_in_win_pos = 0
    for i, mi in enumerate(complete_mentions):
        for j, mj in enumerate(complete_mentions):
            if i == j or mi.event_id == mj.event_id:
                continue
            if (mi.event_id, mj.event_id) in doc_graph.edges:
                all_in_win_pos += 1

    # Enumerate eligible visible pools
    pos_pool: List[SampledRelPair] = []
    rev_neg_by_pos_key: Dict[Tuple[int, int], SampledRelPair] = {}
    g2_neg_pool: List[SampledRelPair] = []
    ord_neg_pool: List[SampledRelPair] = []

    edges = doc_graph.edges
    parts = doc_graph.participants
    etypes = doc_graph.edge_types

    for i, mi in enumerate(elig_mentions):
        for j, mj in enumerate(elig_mentions):
            if i == j or mi.event_id == mj.event_id:
                continue
            is_pos = (mi.event_id, mj.event_id) in edges
            within_s, sdist, tdist, is_fwd = _pair_metrics(mi, mj)
            sp_i = _span_of(mi)
            sp_j = _span_of(mj)
            if is_pos:
                pos_pool.append(
                    SampledRelPair(
                        src_span=sp_i,
                        tgt_span=sp_j,
                        src_event_id=mi.event_id,
                        tgt_event_id=mj.event_id,
                        label=1,
                        pool="pos",
                        relation_type=etypes.get((mi.event_id, mj.event_id), "CAUSE"),
                        is_within_sentence=within_s,
                        abs_sent_dist=sdist,
                        abs_tok_dist=tdist,
                        is_forward=is_fwd,
                    )
                )
            else:
                # Reversed-positive negative: (j->i) is positive AND (i->j) is NOT positive
                if (mj.event_id, mi.event_id) in edges:
                    rev_neg_by_pos_key[(j, i)] = SampledRelPair(
                        src_span=sp_i,
                        tgt_span=sp_j,
                        src_event_id=mi.event_id,
                        tgt_event_id=mj.event_id,
                        label=0,
                        pool="rev_neg",
                        relation_type="NONE",
                        is_within_sentence=within_s,
                        abs_sent_dist=sdist,
                        abs_tok_dist=tdist,
                        is_forward=is_fwd,
                    )
                elif (mi.event_id in parts) and (mj.event_id in parts):
                    g2_neg_pool.append(
                        SampledRelPair(
                            src_span=sp_i,
                            tgt_span=sp_j,
                            src_event_id=mi.event_id,
                            tgt_event_id=mj.event_id,
                            label=0,
                            pool="g2_hard_neg",
                            relation_type="NONE",
                            is_within_sentence=within_s,
                            abs_sent_dist=sdist,
                            abs_tok_dist=tdist,
                            is_forward=is_fwd,
                        )
                    )
                else:
                    ord_neg_pool.append(
                        SampledRelPair(
                            src_span=sp_i,
                            tgt_span=sp_j,
                            src_event_id=mi.event_id,
                            tgt_event_id=mj.event_id,
                            label=0,
                            pool="ord_neg",
                            relation_type="NONE",
                            is_within_sentence=within_s,
                            abs_sent_dist=sdist,
                            abs_tok_dist=tdist,
                            is_forward=is_fwd,
                        )
                    )

    stats = {
        "complete_mentions": len(complete_mentions),
        "truncated_mentions": truncated_mentions,
        "masked_excluded_mentions": masked_excluded_mentions,
        "visible_mentions": len(elig_mentions),
        "all_in_window_pos_pairs": all_in_win_pos,
        "visible_pos_pairs": len(pos_pool),
        "visible_rev_neg_pool": len(rev_neg_by_pos_key),
        "visible_g2_neg_pool": len(g2_neg_pool),
        "visible_ord_neg_pool": len(ord_neg_pool),
    }

    if not pos_pool:
        return [], stats

    rng = random.Random(derive_seed(base_seed, "stage11_rel_sample", window.window_id, exposure_id))

    # Index pos_pool alongside original (i, j) so we can look up exact reverse negative
    pos_indexed: List[Tuple[Tuple[int, int], SampledRelPair]] = []
    pos_cursor = 0
    for i, mi in enumerate(elig_mentions):
        for j, mj in enumerate(elig_mentions):
            if i == j or mi.event_id == mj.event_id:
                continue
            if (mi.event_id, mj.event_id) in edges:
                pos_indexed.append(((i, j), pos_pool[pos_cursor]))
                pos_cursor += 1

    # Cap positives per window deterministically
    max_pos_eff = min(int(max_pos_per_window), max(1, int(max_pairs_per_window) // (1 + max(1, target_neg_per_pos))))
    if len(pos_indexed) > max_pos_eff:
        pos_indexed = rng.sample(pos_indexed, max_pos_eff)

    rng.shuffle(g2_neg_pool)
    rng.shuffle(ord_neg_pool)
    used_g2: Set[int] = set()
    used_ord: Set[int] = set()

    def _pick_matched(pool: List[SampledRelPair], used: Set[int], ref: SampledRelPair) -> Optional[SampledRelPair]:
        # Prefer unused candidate with same within-sentence flag & token distance within tolerance
        best_idx: Optional[int] = None
        best_cost = 10**9
        for idx, cand in enumerate(pool):
            if idx in used:
                continue
            sent_pen = 0 if cand.is_within_sentence == ref.is_within_sentence else 100
            d_diff = abs(cand.abs_tok_dist - ref.abs_tok_dist)
            cost = sent_pen + d_diff
            if sent_pen == 0 and d_diff <= distance_match_tol_tokens:
                used.add(idx)
                return cand
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
        if best_idx is not None:
            used.add(best_idx)
            return pool[best_idx]
        return None

    sampled: List[SampledRelPair] = []
    for (i, j), pos_item in pos_indexed:
        sampled.append(pos_item)
        negs_for_pos: List[SampledRelPair] = []

        # 1) Exact reversed-positive hard negative (only when reverse is NOT annotated positive)
        if (i, j) in rev_neg_by_pos_key and len(negs_for_pos) < target_neg_per_pos:
            negs_for_pos.append(rev_neg_by_pos_key[(i, j)])

        # 2) Up to 2 distance/scope-matched Group-2 causal-participant hard negatives
        target_g2 = min(2, target_neg_per_pos - len(negs_for_pos))
        for _ in range(target_g2):
            c = _pick_matched(g2_neg_pool, used_g2, pos_item)
            if c is not None:
                negs_for_pos.append(c)

        # 3) Ordinary negative(s) + backfill up to target_neg_per_pos
        while len(negs_for_pos) < target_neg_per_pos:
            c = _pick_matched(ord_neg_pool, used_ord, pos_item)
            if c is None:
                c = _pick_matched(g2_neg_pool, used_g2, pos_item)
            if c is None:
                break
            negs_for_pos.append(c)

        sampled.extend(negs_for_pos)
        if len(sampled) >= max_pairs_per_window:
            sampled = sampled[:max_pairs_per_window]
            break

    return sampled, stats


def build_mention_sent_id_lookup(parsed_docs: Sequence[ParsedDocument]) -> Dict[str, int]:
    """Map every mention_id across parsed documents to its sentence index."""
    out: Dict[str, int] = {}
    for doc in parsed_docs:
        for m in doc.mentions:
            out[m.mention_id] = int(m.sent_id)
    return out


def run_pair_sampling_and_shuffling_audit(
    train_windows: Sequence[WindowMaskInput],
    parsed_docs: Sequence[ParsedDocument],
    seeds: Sequence[int] = (42, 137, 2026),
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    target_neg_per_pos: int = 4,
    max_pos_per_window: int = 24,
    max_pairs_per_window: int = 128,
    distance_match_tol_tokens: int = 15,
    m8_swap_passes: int = 12,
    num_exposures_for_coverage: int = 5,
) -> Dict[str, object]:
    """Audit M7 vs M8 pair sampling, visibility filtering effect, M8 rewiring, and real-data examples."""
    true_graphs = build_true_doc_relation_graphs(parsed_docs)
    sent_lookup = build_mention_sent_id_lookup(parsed_docs)
    doc_by_id = {d.doc_id: d for d in parsed_docs}

    m8_rewire_audits: Dict[str, Dict[str, object]] = {}
    sampling_by_cond_seed: Dict[str, Dict[str, object]] = {}
    real_examples: Dict[str, List[Dict[str, object]]] = {
        "positive_causal_edge": [],
        "participant_matched_hard_negative": [],
        "reversed_positive_negative": [],
        "shuffled_m8_supervision": [],
    }

    # Visibility filtering effect (all mentions vs visible triggers only) on seed 42 exposure 0
    vis_effect = {"all_mentions": Counter(), "visible_only": Counter(), "all_tok_dists": [], "vis_tok_dists": []}
    for w in train_windows:
        sel = select_targets_for_window(
            w, method="M2", mlm_rate=mlm_rate, event_budget_cap=event_budget_cap, base_seed=42, exposure_id=0
        )
        m2_pos = set(sel.selected_positions)
        p_all, st_all = sample_relational_pairs_for_window(
            w, true_graphs[w.doc_id], set(), 42, 0,
            visible_triggers_only=False, target_neg_per_pos=target_neg_per_pos,
            max_pos_per_window=max_pos_per_window, max_pairs_per_window=max_pairs_per_window,
            distance_match_tol_tokens=distance_match_tol_tokens, sent_id_by_mention_id=sent_lookup,
        )
        p_vis, st_vis = sample_relational_pairs_for_window(
            w, true_graphs[w.doc_id], m2_pos, 42, 0,
            visible_triggers_only=True, target_neg_per_pos=target_neg_per_pos,
            max_pos_per_window=max_pos_per_window, max_pairs_per_window=max_pairs_per_window,
            distance_match_tol_tokens=distance_match_tol_tokens, sent_id_by_mention_id=sent_lookup,
        )
        vis_effect["all_mentions"]["total_pos"] += sum(1 for x in p_all if x.label == 1)
        vis_effect["all_mentions"]["within_sent_pos"] += sum(1 for x in p_all if x.label == 1 and x.is_within_sentence)
        vis_effect["all_mentions"]["cause_pos"] += sum(1 for x in p_all if x.relation_type in ("CAUSE", "BOTH"))
        vis_effect["visible_only"]["total_pos"] += sum(1 for x in p_vis if x.label == 1)
        vis_effect["visible_only"]["within_sent_pos"] += sum(1 for x in p_vis if x.label == 1 and x.is_within_sentence)
        vis_effect["visible_only"]["cause_pos"] += sum(1 for x in p_vis if x.relation_type in ("CAUSE", "BOTH"))
        vis_effect["all_tok_dists"].extend(x.abs_tok_dist for x in p_all if x.label == 1)
        vis_effect["vis_tok_dists"].extend(x.abs_tok_dist for x in p_vis if x.label == 1)

    for s in seeds:
        shuf_graphs, rewire_audit = build_constrained_shuffled_relation_graphs(
            parsed_docs, base_seed=int(s), swap_passes=m8_swap_passes
        )
        m8_rewire_audits[f"seed_{s}"] = rewire_audit

        for cond, gmap in (("M7", true_graphs), ("M8", shuf_graphs)):
            pool_counts: Counter = Counter()
            rel_type_counts: Counter = Counter()
            pos_dists: List[int] = []
            neg_dists: List[int] = []
            pos_s_dists: List[int] = []
            neg_s_dists: List[int] = []
            pos_within = neg_within = pos_fwd = neg_fwd = 0
            tot_complete = tot_trunc = tot_masked_excl = tot_all_inwin_pos = tot_vis_pos = 0
            pair_exposure_counts: Counter = Counter()
            all_eligible_edges: Set[Tuple[str, str, str]] = set()
            supervised_edges: Set[Tuple[str, str, str]] = set()
            m8_true_edge_leak_in_sampled = 0

            for exp in range(num_exposures_for_coverage):
                for w in train_windows:
                    sel = select_targets_for_window(
                        w, method="M2", mlm_rate=mlm_rate, event_budget_cap=event_budget_cap,
                        base_seed=int(s), exposure_id=exp,
                    )
                    m2_pos = set(sel.selected_positions)
                    pairs, st = sample_relational_pairs_for_window(
                        w, gmap[w.doc_id], m2_pos, int(s), exp,
                        visible_triggers_only=True, target_neg_per_pos=target_neg_per_pos,
                        max_pos_per_window=max_pos_per_window, max_pairs_per_window=max_pairs_per_window,
                        distance_match_tol_tokens=distance_match_tol_tokens, sent_id_by_mention_id=sent_lookup,
                    )
                    if exp == 0:
                        tot_complete += st["complete_mentions"]
                        tot_trunc += st["truncated_mentions"]
                        tot_masked_excl += st["masked_excluded_mentions"]
                        tot_all_inwin_pos += st["all_in_window_pos_pairs"]
                        tot_vis_pos += st["visible_pos_pairs"]
                        # Track unique in-window eligible edges
                        comp_eids = {m.event_id for m in w.complete_mentions}
                        for u, v in gmap[w.doc_id].edges:
                            if u in comp_eids and v in comp_eids:
                                all_eligible_edges.add((w.doc_id, u, v))

                    for pr in pairs:
                        ek = (w.doc_id, pr.src_event_id, pr.tgt_event_id)
                        if pr.label == 1:
                            supervised_edges.add(ek)
                            pair_exposure_counts[ek] += 1
                            if cond == "M8" and (pr.src_event_id, pr.tgt_event_id) in true_graphs[w.doc_id].edges:
                                m8_true_edge_leak_in_sampled += 1
                        if exp == 0:
                            pool_counts[pr.pool] += 1
                            rel_type_counts[pr.relation_type] += 1
                            if pr.label == 1:
                                pos_dists.append(pr.abs_tok_dist)
                                pos_s_dists.append(pr.abs_sent_dist)
                                pos_within += int(pr.is_within_sentence)
                                pos_fwd += int(pr.is_forward)
                            else:
                                neg_dists.append(pr.abs_tok_dist)
                                neg_s_dists.append(pr.abs_sent_dist)
                                neg_within += int(pr.is_within_sentence)
                                neg_fwd += int(pr.is_forward)

                            # Collect concise real-data examples on seed 42, exposure 0
                            if int(s) == 42 and w.doc_id in doc_by_id:
                                doc = doc_by_id[w.doc_id]
                                src_ev = doc.events[pr.src_event_id]
                                tgt_ev = doc.events[pr.tgt_event_id]
                                s0 = src_ev.mentions[0]
                                t0 = tgt_ev.mentions[0]
                                sids = sorted({s0.sent_id, t0.sent_id})
                                exc = " ... ".join(doc.sentences_text[si] for si in sids if si < len(doc.sentences_text))[:360]
                                ex_obj = {
                                    "doc_id": w.doc_id,
                                    "window_id": w.window_id,
                                    "src_event_id": pr.src_event_id,
                                    "tgt_event_id": pr.tgt_event_id,
                                    "src_trigger": s0.trigger_word,
                                    "tgt_trigger": t0.trigger_word,
                                    "label": pr.label,
                                    "pool": pr.pool,
                                    "relation_type": pr.relation_type,
                                    "is_within_sentence": pr.is_within_sentence,
                                    "abs_tok_dist": pr.abs_tok_dist,
                                    "excerpt": exc,
                                }
                                if cond == "M7" and pr.pool == "pos" and len(real_examples["positive_causal_edge"]) < 3:
                                    if all(x["doc_id"] != w.doc_id for x in real_examples["positive_causal_edge"]):
                                        real_examples["positive_causal_edge"].append(ex_obj)
                                elif cond == "M7" and pr.pool == "g2_hard_neg" and len(real_examples["participant_matched_hard_negative"]) < 3:
                                    if all(x["doc_id"] != w.doc_id for x in real_examples["participant_matched_hard_negative"]):
                                        real_examples["participant_matched_hard_negative"].append(ex_obj)
                                elif cond == "M7" and pr.pool == "rev_neg" and len(real_examples["reversed_positive_negative"]) < 3:
                                    if all(x["doc_id"] != w.doc_id for x in real_examples["reversed_positive_negative"]):
                                        real_examples["reversed_positive_negative"].append(ex_obj)
                                elif cond == "M8" and pr.pool == "pos" and len(real_examples["shuffled_m8_supervision"]) < 3:
                                    if (pr.src_event_id, pr.tgt_event_id) not in true_graphs[w.doc_id].edges:
                                        if all(x["doc_id"] != w.doc_id for x in real_examples["shuffled_m8_supervision"]):
                                            real_examples["shuffled_m8_supervision"].append(ex_obj)

            n_pos = int(pool_counts["pos"])
            n_neg = int(pool_counts["rev_neg"] + pool_counts["g2_hard_neg"] + pool_counts["ord_neg"])
            exp_vals = list(pair_exposure_counts.values())
            sampling_by_cond_seed[f"{cond}_s{s}"] = {
                "condition": cond,
                "seed": int(s),
                "exposure0_complete_mentions": tot_complete,
                "exposure0_truncated_mentions": tot_trunc,
                "exposure0_masked_excluded_mentions": tot_masked_excl,
                "exposure0_masked_excluded_pct": round(100.0 * tot_masked_excl / max(1, tot_complete), 2),
                "exposure0_all_in_window_pos_pairs": tot_all_inwin_pos,
                "exposure0_visible_pos_pairs": tot_vis_pos,
                "exposure0_visible_pos_availability_pct": round(100.0 * tot_vis_pos / max(1, tot_all_inwin_pos), 2),
                "exposure0_sampled_pos": n_pos,
                "exposure0_sampled_neg": n_neg,
                "exposure0_neg_to_pos_ratio": round(n_neg / max(1, n_pos), 3),
                "exposure0_pool_counts": dict(pool_counts),
                "exposure0_rel_type_counts": dict(rel_type_counts),
                "exposure0_pos_within_sent_pct": round(100.0 * pos_within / max(1, n_pos), 2),
                "exposure0_neg_within_sent_pct": round(100.0 * neg_within / max(1, n_neg), 2),
                "exposure0_pos_forward_pct": round(100.0 * pos_fwd / max(1, n_pos), 2),
                "exposure0_neg_forward_pct": round(100.0 * neg_fwd / max(1, n_neg), 2),
                "exposure0_pos_tok_dist_mean": round(float(np.mean(pos_dists)) if pos_dists else 0.0, 2),
                "exposure0_neg_tok_dist_mean": round(float(np.mean(neg_dists)) if neg_dists else 0.0, 2),
                "exposure0_pos_sent_dist_mean": round(float(np.mean(pos_s_dists)) if pos_s_dists else 0.0, 3),
                "exposure0_neg_sent_dist_mean": round(float(np.mean(neg_s_dists)) if neg_s_dists else 0.0, 3),
                f"unique_edge_coverage_{num_exposures_for_coverage}ep_pct": round(
                    100.0 * len(supervised_edges) / max(1, len(all_eligible_edges)), 2
                ),
                f"mean_exposures_per_supervised_edge_{num_exposures_for_coverage}ep": round(
                    float(np.mean(exp_vals)) if exp_vals else 0.0, 2
                ),
                f"m8_true_edge_sampled_count_{num_exposures_for_coverage}ep": int(m8_true_edge_leak_in_sampled),
            }

    a_tot = max(1, vis_effect["all_mentions"]["total_pos"])
    v_tot = max(1, vis_effect["visible_only"]["total_pos"])
    visibility_filter_effect = {
        "all_mentions_sampled_pos": int(vis_effect["all_mentions"]["total_pos"]),
        "visible_only_sampled_pos": int(vis_effect["visible_only"]["total_pos"]),
        "retention_ratio_pct": round(100.0 * vis_effect["visible_only"]["total_pos"] / a_tot, 2),
        "all_mentions_within_sent_pct": round(100.0 * vis_effect["all_mentions"]["within_sent_pos"] / a_tot, 2),
        "visible_only_within_sent_pct": round(100.0 * vis_effect["visible_only"]["within_sent_pos"] / v_tot, 2),
        "all_mentions_cause_pct": round(100.0 * vis_effect["all_mentions"]["cause_pos"] / a_tot, 2),
        "visible_only_cause_pct": round(100.0 * vis_effect["visible_only"]["cause_pos"] / v_tot, 2),
        "all_mentions_tok_dist_mean": round(float(np.mean(vis_effect["all_tok_dists"])), 2),
        "visible_only_tok_dist_mean": round(float(np.mean(vis_effect["vis_tok_dists"])), 2),
    }

    return {
        "visibility_filter_effect_seed42_exp0": visibility_filter_effect,
        "m8_rewiring_audits": m8_rewire_audits,
        "sampling_by_condition_seed": sampling_by_cond_seed,
        "real_data_examples": real_examples,
    }
