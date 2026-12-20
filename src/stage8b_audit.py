"""Stage 8B preliminary feasibility audit, multi-seed masking validation, and real examples.

Implements Sections 5 and 7 of the Stage 8B specification:
- Full MAVEN-ERE causal-edge feasibility audit (edges, mentions, distances, degrees, coreference,
  quota conflicts, G2 control availability, and non-distinguishable window rate).
- Multi-seed, multi-exposure masking-only audit across M2, M3, M4, M5, and M6 reporting all 12
  required metrics, pre- and post-80/10/10 corruption partner visibility, active partner-protection
  decision impact, M5/M6 overlap and identical-sequence rates, and explicit Training Gate status.
- Extraction of real MAVEN-ERE examples showing successful M5/M6 separation and collapse cases.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from transformers import PreTrainedTokenizerBase

from src.causal_pair_masking import (
    CausalPairSelectionDiagnostics,
    MatchedShuffledGraph,
    WindowCausalGraph,
    build_corpus_matched_shuffled_graphs,
    build_corpus_window_causal_graphs,
    select_causal_pair_targets_for_window,
)
from src.dataset import ParsedDocument
from src.masking import (
    WindowMaskInput,
    apply_mlm_corruption,
    build_shuffled_map_from_parsed_docs,
    compute_common_event_quota,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)


def _percentiles(vals: Sequence[float | int], qs: Sequence[int] = (10, 25, 50, 75, 90, 99)) -> Dict[str, float]:
    if not vals:
        return {f"p{q}": 0.0 for q in qs}
    arr = np.asarray(vals, dtype=np.float64)
    out = {f"p{q}": round(float(np.percentile(arr, q)), 3) for q in qs}
    out["mean"] = round(float(arr.mean()), 3)
    out["min"] = round(float(arr.min()), 3)
    out["max"] = round(float(arr.max()), 3)
    return out


def run_feasibility_audit(
    windows: Sequence[WindowMaskInput],
    docs_by_id: Dict[str, ParsedDocument],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
) -> Dict[str, object]:
    """Compute comprehensive Stage 8B Section 5 feasibility statistics on the training windows."""
    n_wins = len(windows)
    n_win_with_edge = 0
    n_win_multi_edge = 0
    edge_types: Counter[str] = Counter()
    within_sent = 0
    cross_sent = 0
    fwd_order = 0
    bwd_order = 0
    tok_dists: List[int] = []
    sent_dists: List[int] = []
    src_mentions_per_edge: List[int] = []
    tgt_mentions_per_edge: List[int] = []
    trigger_lens: Counter[int] = Counter()
    causal_trigger_lens: Counter[int] = Counter()
    causal_degrees: List[int] = []
    out_degrees: List[int] = []
    in_degrees: List[int] = []
    edges_per_win: List[int] = []
    causal_events_per_win: List[int] = []
    other_events_per_win: List[int] = []

    coref_multi_mention_causal = 0
    total_causal_event_win = 0
    coref_same_word = 0
    coref_diff_word = 0
    coref_partner_multi_mention_edges = 0

    quota_buckets: Counter[str] = Counter()
    g2_avail_wins = 0
    g2_ge_true_wins = 0
    no_m5_m6_distinction_wins = 0
    total_g2_non_causal_pairs = 0
    total_g2_within_sent_pairs = 0
    theoretical_max_ws_g2_matches = 0
    true_undir_total = 0
    true_undir_within_sent = 0

    for w in windows:
        g = graphs_by_wid[w.window_id]
        doc = docs_by_id[w.doc_id]
        m_lookup = {m.mention_id: m for m in doc.mentions}

        edges = g.true_edges
        edges_per_win.append(len(edges))
        if len(edges) >= 1:
            n_win_with_edge += 1
        if len(edges) >= 2:
            n_win_multi_edge += 1

        deg_tot: Counter[str] = Counter()
        deg_out: Counter[str] = Counter()
        deg_in: Counter[str] = Counter()
        for e in edges:
            edge_types[e.relation_type] += 1
            deg_tot[e.source_event_id] += 1
            deg_tot[e.target_event_id] += 1
            deg_out[e.source_event_id] += 1
            deg_in[e.target_event_id] += 1
            n_src_m = len(g.event_mention_indices[e.source_event_id])
            n_tgt_m = len(g.event_mention_indices[e.target_event_id])
            src_mentions_per_edge.append(n_src_m)
            tgt_mentions_per_edge.append(n_tgt_m)
            if n_src_m > 1 or n_tgt_m > 1:
                coref_partner_multi_mention_edges += 1
            tok_dists.append(e.token_distance)
            sent_dists.append(e.sentence_distance)
            if e.sentence_distance == 0:
                within_sent += 1
            else:
                cross_sent += 1
            if e.text_order > 0:
                fwd_order += 1
            else:
                bwd_order += 1

        causal_events_per_win.append(len(g.causal_event_ids))
        other_events_per_win.append(len(g.other_event_ids))
        for eid in g.causal_event_ids:
            causal_degrees.append(deg_tot[eid])
            out_degrees.append(deg_out[eid])
            in_degrees.append(deg_in[eid])
            total_causal_event_win += 1
            midxs = g.event_mention_indices[eid]
            if len(midxs) > 1:
                coref_multi_mention_causal += 1
                words = [m_lookup[w.complete_mentions[i].mention_id].trigger_word.lower() for i in midxs]
                if len(set(words)) < len(words):
                    coref_same_word += 1
                else:
                    coref_diff_word += 1

        for m in w.complete_mentions:
            trigger_lens[len(m.positions)] += 1
            if m.is_true_causal:
                causal_trigger_lens[len(m.positions)] += 1

        B, R, E = compute_common_event_quota(w, mlm_rate=mlm_rate, event_budget_cap=event_budget_cap)
        c_toks = len(w.causal_event_positions)
        if not edges:
            no_m5_m6_distinction_wins += 1
            continue

        if c_toks < E:
            quota_buckets["c_toks_lt_E"] += 1
        elif c_toks == E:
            quota_buckets["c_toks_eq_E"] += 1
        elif c_toks < 2 * E:
            quota_buckets["E_lt_c_toks_lt_2E"] += 1
        else:
            quota_buckets["c_toks_ge_2E"] += 1

        # Undirected true edges and G2 non-causal availability
        t_undir = g.true_undirected_pairs
        t_ws_in_win = 0
        for u, v in t_undir:
            true_undir_total += 1
            if set(g.event_sent_ids[u]) & set(g.event_sent_ids[v]):
                true_undir_within_sent += 1
                t_ws_in_win += 1

        c_evs = g.causal_event_ids
        n_g2_win = 0
        n_g2_ws_win = 0
        for i in range(len(c_evs)):
            for j in range(i + 1, len(c_evs)):
                uk = (c_evs[i], c_evs[j]) if c_evs[i] < c_evs[j] else (c_evs[j], c_evs[i])
                if uk in t_undir:
                    continue
                n_g2_win += 1
                if set(g.event_sent_ids[c_evs[i]]) & set(g.event_sent_ids[c_evs[j]]):
                    n_g2_ws_win += 1
        total_g2_non_causal_pairs += n_g2_win
        total_g2_within_sent_pairs += n_g2_ws_win
        theoretical_max_ws_g2_matches += min(t_ws_in_win, n_g2_ws_win)
        if n_g2_win > 0:
            g2_avail_wins += 1
        else:
            no_m5_m6_distinction_wins += 1
        if n_g2_win >= len(t_undir):
            g2_ge_true_wins += 1

    n_edges_total = sum(edges_per_win)
    return {
        "num_train_windows": n_wins,
        "windows_with_ge_1_causal_edge": n_win_with_edge,
        "windows_with_ge_1_causal_edge_pct": round(100.0 * n_win_with_edge / max(1, n_wins), 2),
        "windows_with_ge_2_causal_edges": n_win_multi_edge,
        "windows_with_ge_2_causal_edges_pct": round(100.0 * n_win_multi_edge / max(1, n_wins), 2),
        "total_eligible_directed_edges": n_edges_total,
        "total_eligible_undirected_edges": true_undir_total,
        "edge_type_counts": dict(edge_types),
        "cause_share_pct": round(100.0 * edge_types["CAUSE"] / max(1, n_edges_total), 2),
        "precondition_share_pct": round(100.0 * edge_types["PRECONDITION"] / max(1, n_edges_total), 2),
        "within_sentence_edges": within_sent,
        "cross_sentence_edges": cross_sent,
        "within_sentence_pct": round(100.0 * within_sent / max(1, n_edges_total), 2),
        "forward_order_edges": fwd_order,
        "backward_order_edges": bwd_order,
        "forward_order_pct": round(100.0 * fwd_order / max(1, n_edges_total), 2),
        "token_distance_stats": _percentiles(tok_dists),
        "sentence_distance_stats": _percentiles(sent_dists),
        "source_mentions_per_edge": {
            "mean": round(float(np.mean(src_mentions_per_edge)), 4),
            "max": int(max(src_mentions_per_edge)) if src_mentions_per_edge else 0,
            "gt_1_pct": round(100.0 * float(np.mean([x > 1 for x in src_mentions_per_edge])), 2),
        },
        "target_mentions_per_edge": {
            "mean": round(float(np.mean(tgt_mentions_per_edge)), 4),
            "max": int(max(tgt_mentions_per_edge)) if tgt_mentions_per_edge else 0,
            "gt_1_pct": round(100.0 * float(np.mean([x > 1 for x in tgt_mentions_per_edge])), 2),
        },
        "trigger_subword_length_distribution_all": {str(k): int(v) for k, v in sorted(trigger_lens.items())},
        "trigger_subword_length_distribution_causal": {str(k): int(v) for k, v in sorted(causal_trigger_lens.items())},
        "causal_event_degree_stats": _percentiles(causal_degrees),
        "causal_event_out_degree_stats": _percentiles(out_degrees),
        "causal_event_in_degree_stats": _percentiles(in_degrees),
        "edges_per_edge_window_stats": _percentiles([x for x in edges_per_win if x > 0]),
        "causal_events_per_window_stats": _percentiles(causal_events_per_win),
        "other_events_per_window_stats": _percentiles(other_events_per_win),
        "coreference_analysis": {
            "total_causal_event_window_instances": total_causal_event_win,
            "multi_mention_causal_event_instances": coref_multi_mention_causal,
            "multi_mention_causal_event_pct": round(
                100.0 * coref_multi_mention_causal / max(1, total_causal_event_win), 2
            ),
            "multi_mention_same_lexical_trigger": coref_same_word,
            "multi_mention_same_lexical_trigger_share_pct": round(
                100.0 * coref_same_word / max(1, coref_multi_mention_causal), 2
            ),
            "multi_mention_diff_lexical_trigger": coref_diff_word,
            "edges_with_any_multi_mention_endpoint": coref_partner_multi_mention_edges,
            "edges_with_any_multi_mention_endpoint_pct": round(
                100.0 * coref_partner_multi_mention_edges / max(1, n_edges_total), 2
            ),
        },
        "quota_conflict_buckets_edge_windows": dict(quota_buckets),
        "g2_control_availability": {
            "edge_windows_with_ge_1_g2_non_causal_pair": g2_avail_wins,
            "edge_windows_with_ge_1_g2_pct": round(100.0 * g2_avail_wins / max(1, n_win_with_edge), 2),
            "edge_windows_with_g2_ge_true_edges": g2_ge_true_wins,
            "edge_windows_with_g2_ge_true_edges_pct": round(
                100.0 * g2_ge_true_wins / max(1, n_win_with_edge), 2
            ),
            "windows_without_g2_m5_m6_distinction": no_m5_m6_distinction_wins,
            "windows_without_g2_m5_m6_distinction_pct": round(
                100.0 * no_m5_m6_distinction_wins / max(1, n_wins), 2
            ),
            "total_g2_non_causal_pairs": total_g2_non_causal_pairs,
            "total_g2_within_sent_pairs": total_g2_within_sent_pairs,
            "g2_within_sent_base_rate_pct": round(
                100.0 * total_g2_within_sent_pairs / max(1, total_g2_non_causal_pairs), 2
            ),
            "true_undirected_within_sent_pct": round(
                100.0 * true_undir_within_sent / max(1, true_undir_total), 2
            ),
            "theoretical_ceiling_within_sent_g2_match_pct": round(
                100.0 * theoretical_max_ws_g2_matches / max(1, true_undir_total), 2
            ),
        },
    }


def _evaluate_partner_visibility_single(
    w: WindowMaskInput,
    g: WindowCausalGraph,
    selected_positions: Set[int],
    corrupted_input_ids: Sequence[int],
) -> Dict[str, int]:
    """Measure pre-corruption and post-corruption true causal partner visibility for one window."""
    if not g.true_edges:
        return {
            "masked_edge_events_pre": 0,
            "vis_any_pre": 0,
            "vis_all_pre": 0,
            "masked_edge_events_post": 0,
            "vis_any_post": 0,
            "vis_all_post": 0,
            "total_undir_edges": 0,
            "edges_both_pre": 0,
            "edges_one_pre": 0,
            "edges_both_post": 0,
            "edges_one_post": 0,
        }

    true_adj: Dict[str, Set[str]] = defaultdict(set)
    for e in g.true_edges:
        true_adj[e.source_event_id].add(e.target_event_id)
        true_adj[e.target_event_id].add(e.source_event_id)

    # An event is "selected (pre)" if ANY of its positions is in selected_positions.
    # An event is "corrupted/altered (post)" if ANY of its positions changed in corrupted_input_ids.
    # Conversely, an event is "visible (pre)" if NONE of its positions is in selected_positions,
    # and "visible (post)" if ALL of its positions remain equal to w.input_ids!
    ev_sel_pre: Dict[str, bool] = {}
    ev_vis_pre: Dict[str, bool] = {}
    ev_alt_post: Dict[str, bool] = {}
    ev_vis_post: Dict[str, bool] = {}
    for eid in true_adj:
        pos = g.event_positions[eid]
        any_sel = any(p in selected_positions for p in pos)
        any_alt = any(corrupted_input_ids[p] != w.input_ids[p] for p in pos)
        ev_sel_pre[eid] = any_sel
        ev_vis_pre[eid] = not any_sel
        ev_alt_post[eid] = any_alt
        ev_vis_post[eid] = not any_alt

    masked_pre = vis_any_pre = vis_all_pre = 0
    masked_post = vis_any_post = vis_all_post = 0
    for eid, partners in true_adj.items():
        if ev_sel_pre[eid]:
            masked_pre += 1
            if any(ev_vis_pre[p] for p in partners):
                vis_any_pre += 1
            if all(ev_vis_pre[p] for p in partners):
                vis_all_pre += 1
        if ev_alt_post[eid]:
            masked_post += 1
            if any(ev_vis_post[p] for p in partners):
                vis_any_post += 1
            if all(ev_vis_post[p] for p in partners):
                vis_all_post += 1

    tot_e = both_pre = one_pre = both_post = one_post = 0
    for u, v in g.true_undirected_pairs:
        tot_e += 1
        su_pre, sv_pre = ev_sel_pre[u], ev_sel_pre[v]
        if su_pre and sv_pre:
            both_pre += 1
        elif su_pre or sv_pre:
            one_pre += 1
        su_post, sv_post = ev_alt_post[u], ev_alt_post[v]
        if su_post and sv_post:
            both_post += 1
        elif su_post or sv_post:
            one_post += 1

    return {
        "masked_edge_events_pre": masked_pre,
        "vis_any_pre": vis_any_pre,
        "vis_all_pre": vis_all_pre,
        "masked_edge_events_post": masked_post,
        "vis_any_post": vis_any_post,
        "vis_all_post": vis_all_post,
        "total_undir_edges": tot_e,
        "edges_both_pre": both_pre,
        "edges_one_pre": one_pre,
        "edges_both_post": both_post,
        "edges_one_post": one_post,
    }


def run_masking_audit(
    windows: Sequence[WindowMaskInput],
    docs: Sequence[ParsedDocument],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    methods: Sequence[str] = ("M2", "M3", "M4", "M5", "M6"),
    audit_seeds: Sequence[int] = (42, 137, 2026),
    exposures_per_seed: int = 3,
    training_coverage_epochs: int = 6,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    mask_prob: float = 0.80,
    random_prob: float = 0.10,
    keep_prob: float = 0.10,
) -> Dict[str, object]:
    """Run full multi-seed, multi-exposure masking-only audit and evaluate the Training Gate."""
    mask_id = int(tokenizer.mask_token_id)
    valid_vocab = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)

    # All unique corpus causal trigger positions for coverage/saturation accounting
    all_corpus_causal_positions: Set[Tuple[str, int]] = set()
    for w in windows:
        for p in w.causal_event_positions:
            all_corpus_causal_positions.add((w.window_id, p))
    total_unique_causal_pos = len(all_corpus_causal_positions)

    per_run_rows: List[Dict[str, object]] = []
    pairwise_contrast_rows: List[Dict[str, object]] = []

    # Cache per-seed M4 & M6 maps
    m4_maps = {s: build_shuffled_map_from_parsed_docs(docs, base_seed=s) for s in audit_seeds}
    m6_maps = {
        s: build_corpus_matched_shuffled_graphs(windows, graphs_by_wid, base_seed=s)
        for s in audit_seeds
    }

    for seed in audit_seeds:
        for exp_id in range(exposures_per_seed):
            # Store M5, M6, M3 outputs for pairwise overlap checks on this (seed, exp_id)
            stored: Dict[str, Dict[str, Tuple[Set[int], Set[int], List[int], List[int]]]] = {}

            for method in methods:
                tot_elig = tot_B = tot_E = tot_c = tot_o = tot_ne = 0
                tot_masked = tot_rand = tot_kept = 0
                vis_acc: Counter[str] = Counter()
                coord_count = 0
                prot_toks_sum = 0
                prot_blocks_sum = 0
                lookahead_blocks_sum = 0
                unbanned_c_fb_wins = 0
                unbanned_c_fb_toks = 0
                g1_fb_pairs = 0
                no_edge_wins = 0
                budget_violations = 0
                partial_violations = 0

                sel_tds: List[int] = []
                sel_sds: List[int] = []
                sel_within: List[int] = []
                sel_fwd: List[int] = []
                sel_tlens: List[int] = []
                sel_plens: List[int] = []
                sel_tgdeg: List[int] = []
                sel_pgdeg: List[int] = []
                sel_role_eff = 0
                sel_role_cause = 0

                if method in ("M3", "M5", "M6"):
                    stored[method] = {}

                for w in windows:
                    g = graphs_by_wid[w.window_id]
                    if method in ("M2", "M3", "M4"):
                        shuf_eids = m4_maps[seed].get(w.doc_id, set()) if method == "M4" else None
                        sel = select_targets_for_window(
                            window=w,
                            method=method,
                            base_seed=seed,
                            exposure_id=exp_id,
                            mlm_rate=mlm_rate,
                            event_budget_cap=event_budget_cap,
                            shuffled_causal_event_ids=shuf_eids,
                            share_non_event_samples=True,
                        )
                        pdiag: Optional[CausalPairSelectionDiagnostics] = None
                    else:
                        shuf_g = m6_maps[seed][w.window_id] if method == "M6" else None
                        pdiag = select_causal_pair_targets_for_window(
                            window=w,
                            graph=g,
                            method=method,
                            base_seed=seed,
                            exposure_id=exp_id,
                            mlm_rate=mlm_rate,
                            event_budget_cap=event_budget_cap,
                            matched_shuffled_graph=shuf_g,
                            share_non_event_samples=True,
                        )
                        sel = pdiag.selection

                    corr = apply_mlm_corruption(
                        input_ids=w.input_ids,
                        selected_positions=sel.selected_positions,
                        mask_token_id=mask_id,
                        valid_random_token_ids=valid_vocab,
                        base_seed=seed,
                        window_id=w.window_id,
                        exposure_id=exp_id,
                        mask_prob=mask_prob,
                        random_prob=random_prob,
                        keep_prob=keep_prob,
                    )

                    tot_elig += sel.num_eligible
                    tot_B += len(sel.selected_positions)
                    tot_E += len(sel.selected_event_positions)
                    tot_c += sel.num_true_causal_tokens
                    tot_o += sel.num_other_event_tokens
                    tot_ne += sel.num_non_event_tokens
                    tot_masked += corr.num_masked
                    tot_rand += corr.num_random
                    tot_kept += corr.num_kept

                    if len(sel.selected_positions) != sel.total_budget_B or len(sel.selected_event_positions) != sel.common_event_quota_E:
                        budget_violations += 1
                    if sel.num_partial_trigger_selections > 0:
                        partial_violations += sel.num_partial_trigger_selections

                    vstats = _evaluate_partner_visibility_single(
                        w, g, set(sel.selected_positions), corr.corrupted_input_ids
                    )
                    for k, v in vstats.items():
                        vis_acc[k] += v

                    if pdiag is not None:
                        coord_count += len(pdiag.coordinated_pairs)
                        prot_toks_sum += len(pdiag.protected_positions)
                        prot_blocks_sum += pdiag.num_protection_blocks
                        lookahead_blocks_sum += pdiag.num_quota_lookahead_blocks
                        if pdiag.used_unbanned_causal_fill_fallback:
                            unbanned_c_fb_wins += 1
                            unbanned_c_fb_toks += pdiag.num_unbanned_causal_fill_tokens
                        g1_fb_pairs += pdiag.g1_fallback_pairs_selected
                        if pdiag.no_edge_window_fallback:
                            no_edge_wins += 1
                        for cp in pdiag.coordinated_pairs:
                            sel_tds.append(cp.token_distance)
                            sel_sds.append(cp.sentence_distance)
                            sel_within.append(1 if cp.sentence_distance == 0 else 0)
                            sel_fwd.append(1 if cp.text_order > 0 else 0)
                            sel_tlens.append(cp.target_num_tokens)
                            sel_plens.append(cp.partner_num_tokens)
                            sel_tgdeg.append(cp.target_graph_degree)
                            sel_pgdeg.append(cp.partner_graph_degree)
                            if cp.masked_role == "effect":
                                sel_role_eff += 1
                            elif cp.masked_role == "cause":
                                sel_role_cause += 1

                    if method in stored:
                        stored[method][w.window_id] = (
                            set(sel.selected_event_positions),
                            set(sel.selected_positions),
                            corr.corrupted_input_ids,
                            corr.labels,
                        )

                t_b = max(1, tot_B)
                m_pre = max(1, vis_acc["masked_edge_events_pre"])
                m_post = max(1, vis_acc["masked_edge_events_post"])
                t_e = max(1, vis_acc["total_undir_edges"])
                role_tot = max(1, sel_role_eff + sel_role_cause)

                per_run_rows.append(
                    {
                        "seed": seed,
                        "exposure_id": exp_id,
                        "method": method,
                        "total_mlm_targets": tot_B,
                        "realized_mlm_rate_pct": round(100.0 * tot_B / max(1, tot_elig), 4),
                        "realized_event_tokens": tot_E,
                        "event_target_share_pct": round(100.0 * tot_E / t_b, 4),
                        "true_causal_tokens": tot_c,
                        "true_causal_target_share_pct": round(100.0 * tot_c / t_b, 4),
                        "other_event_target_share_pct": round(100.0 * tot_o / t_b, 4),
                        "non_event_target_share_pct": round(100.0 * tot_ne / t_b, 4),
                        "vis_any_pre_pct": round(100.0 * vis_acc["vis_any_pre"] / m_pre, 3),
                        "vis_all_pre_pct": round(100.0 * vis_acc["vis_all_pre"] / m_pre, 3),
                        "vis_any_post_pct": round(100.0 * vis_acc["vis_any_post"] / m_post, 3),
                        "vis_all_post_pct": round(100.0 * vis_acc["vis_all_post"] / m_post, 3),
                        "edges_both_masked_pre_pct": round(100.0 * vis_acc["edges_both_pre"] / t_e, 3),
                        "edges_one_masked_pre_pct": round(100.0 * vis_acc["edges_one_pre"] / t_e, 3),
                        "edges_both_altered_post_pct": round(100.0 * vis_acc["edges_both_post"] / t_e, 3),
                        "coordinated_pairs": coord_count,
                        "protected_partner_tokens": prot_toks_sum,
                        "protection_active_blocks": prot_blocks_sum,
                        "quota_lookahead_blocks": lookahead_blocks_sum,
                        "unbanned_causal_fb_windows": unbanned_c_fb_wins,
                        "unbanned_causal_fb_tokens": unbanned_c_fb_toks,
                        "g1_fallback_pairs": g1_fb_pairs,
                        "no_edge_windows": no_edge_wins,
                        "sel_pair_median_tok_dist": round(float(np.median(sel_tds)), 2) if sel_tds else 0.0,
                        "sel_pair_mean_tok_dist": round(float(np.mean(sel_tds)), 2) if sel_tds else 0.0,
                        "sel_pair_mean_sent_dist": round(float(np.mean(sel_sds)), 3) if sel_sds else 0.0,
                        "sel_pair_within_sent_pct": round(100.0 * float(np.mean(sel_within)), 2) if sel_within else 0.0,
                        "sel_pair_fwd_order_pct": round(100.0 * float(np.mean(sel_fwd)), 2) if sel_fwd else 0.0,
                        "sel_pair_mean_target_len": round(float(np.mean(sel_tlens)), 4) if sel_tlens else 0.0,
                        "sel_pair_mean_partner_len": round(float(np.mean(sel_plens)), 4) if sel_plens else 0.0,
                        "sel_pair_mean_target_gdeg": round(float(np.mean(sel_tgdeg)), 3) if sel_tgdeg else 0.0,
                        "sel_pair_mean_partner_gdeg": round(float(np.mean(sel_pgdeg)), 3) if sel_pgdeg else 0.0,
                        "sel_pair_effect_masked_pct": round(100.0 * sel_role_eff / role_tot, 2) if (sel_role_eff + sel_role_cause) else 0.0,
                        "budget_violations": budget_violations,
                        "partial_violations": partial_violations,
                    }
                )

            # Pairwise observable masking contrast on this (seed, exp_id)
            for pair_name, ma, mb in (("M5_vs_M6", "M5", "M6"), ("M5_vs_M3", "M5", "M3"), ("M6_vs_M3", "M6", "M3")):
                if ma not in stored or mb not in stored:
                    continue
                ev_jaccs_all: List[float] = []
                ev_jaccs_edge: List[float] = []
                tot_jaccs_edge: List[float] = []
                ident_ev_all = ident_ev_edge = ident_corr_all = ident_corr_edge = ident_lbl_edge = 0
                n_edge_w = 0
                for w in windows:
                    g = graphs_by_wid[w.window_id]
                    ea, ta, ca, la = stored[ma][w.window_id]
                    eb, tb, cb, lb = stored[mb][w.window_id]
                    u_ev = len(ea | eb)
                    j_ev = (len(ea & eb) / u_ev) if u_ev > 0 else 1.0
                    u_tot = len(ta | tb)
                    j_tot = (len(ta & tb) / u_tot) if u_tot > 0 else 1.0
                    ev_jaccs_all.append(j_ev)
                    if ea == eb:
                        ident_ev_all += 1
                    if ca == cb:
                        ident_corr_all += 1
                    if g.true_edges:
                        n_edge_w += 1
                        ev_jaccs_edge.append(j_ev)
                        tot_jaccs_edge.append(j_tot)
                        if ea == eb:
                            ident_ev_edge += 1
                        if ca == cb:
                            ident_corr_edge += 1
                        if la == lb:
                            ident_lbl_edge += 1
                pairwise_contrast_rows.append(
                    {
                        "seed": seed,
                        "exposure_id": exp_id,
                        "comparison": pair_name,
                        "mean_event_jaccard_all_wins": round(float(np.mean(ev_jaccs_all)), 4),
                        "mean_event_jaccard_edge_wins": round(float(np.mean(ev_jaccs_edge)), 4),
                        "mean_total_jaccard_edge_wins": round(float(np.mean(tot_jaccs_edge)), 4),
                        "identical_event_set_all_pct": round(100.0 * ident_ev_all / max(1, len(windows)), 2),
                        "identical_event_set_edge_pct": round(100.0 * ident_ev_edge / max(1, n_edge_w), 2),
                        "identical_corrupted_input_all_pct": round(100.0 * ident_corr_all / max(1, len(windows)), 2),
                        "identical_corrupted_input_edge_pct": round(100.0 * ident_corr_edge / max(1, n_edge_w), 2),
                        "identical_label_seq_edge_pct": round(100.0 * ident_lbl_edge / max(1, n_edge_w), 2),
                    }
                )

    # Repeated-exposure unique causal coverage & saturation over `training_coverage_epochs` (seed 42)
    exposure_coverage: Dict[str, Dict[str, object]] = {}
    cov_seed = audit_seeds[0]
    for method in methods:
        hit_counts: Counter[Tuple[str, int]] = Counter()
        for ep in range(training_coverage_epochs):
            for w in windows:
                g = graphs_by_wid[w.window_id]
                if method in ("M2", "M3", "M4"):
                    shuf_eids = m4_maps[cov_seed].get(w.doc_id, set()) if method == "M4" else None
                    sel = select_targets_for_window(
                        w, method, base_seed=cov_seed, exposure_id=ep,
                        mlm_rate=mlm_rate, event_budget_cap=event_budget_cap,
                        shuffled_causal_event_ids=shuf_eids, share_non_event_samples=True,
                    )
                else:
                    shuf_g = m6_maps[cov_seed][w.window_id] if method == "M6" else None
                    sel = select_causal_pair_targets_for_window(
                        w, g, method, base_seed=cov_seed, exposure_id=ep,
                        mlm_rate=mlm_rate, event_budget_cap=event_budget_cap,
                        matched_shuffled_graph=shuf_g, share_non_event_samples=True,
                    ).selection
                c_set = set(w.causal_event_positions)
                for p in sel.selected_positions:
                    if p in c_set:
                        hit_counts[(w.window_id, p)] += 1

        freqs = [hit_counts.get(pos_key, 0) for pos_key in all_corpus_causal_positions]
        n_covered = sum(1 for f in freqs if f >= 1)
        n_saturated = sum(1 for f in freqs if f == training_coverage_epochs)
        exposure_coverage[method] = {
            "seed": cov_seed,
            "num_exposures": training_coverage_epochs,
            "total_unique_causal_positions": total_unique_causal_pos,
            "unique_causal_covered": n_covered,
            "unique_causal_coverage_pct": round(100.0 * n_covered / max(1, total_unique_causal_pos), 2),
            "saturated_every_exposure_count": n_saturated,
            "saturated_every_exposure_pct": round(100.0 * n_saturated / max(1, total_unique_causal_pos), 2),
            "mean_selection_freq": round(float(np.mean(freqs)), 3),
            "median_selection_freq": round(float(np.median(freqs)), 3),
        }

    # Aggregate mean across (seed, exposure) per method
    method_summary: Dict[str, Dict[str, object]] = {}
    numeric_cols = [
        "total_mlm_targets", "realized_mlm_rate_pct", "realized_event_tokens",
        "event_target_share_pct", "true_causal_tokens", "true_causal_target_share_pct",
        "other_event_target_share_pct", "non_event_target_share_pct",
        "vis_any_pre_pct", "vis_all_pre_pct", "vis_any_post_pct", "vis_all_post_pct",
        "edges_both_masked_pre_pct", "edges_one_masked_pre_pct", "edges_both_altered_post_pct",
        "coordinated_pairs", "protected_partner_tokens", "protection_active_blocks",
        "quota_lookahead_blocks", "unbanned_causal_fb_windows", "unbanned_causal_fb_tokens",
        "g1_fallback_pairs", "sel_pair_median_tok_dist", "sel_pair_mean_tok_dist",
        "sel_pair_mean_sent_dist", "sel_pair_within_sent_pct", "sel_pair_fwd_order_pct",
        "sel_pair_mean_target_len", "sel_pair_mean_partner_len",
        "sel_pair_mean_target_gdeg", "sel_pair_mean_partner_gdeg", "sel_pair_effect_masked_pct",
    ]
    for method in methods:
        mrows = [r for r in per_run_rows if r["method"] == method]
        agg: Dict[str, object] = {"method": method, "num_realizations": len(mrows)}
        for col in numeric_cols:
            vals = [float(r[col]) for r in mrows]
            agg[f"{col}_mean"] = round(float(np.mean(vals)), 4)
            agg[f"{col}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        agg["total_budget_violations"] = int(sum(int(r["budget_violations"]) for r in mrows))
        agg["total_partial_violations"] = int(sum(int(r["partial_violations"]) for r in mrows))
        agg["exposure_coverage"] = exposure_coverage[method]
        method_summary[method] = agg

    # Aggregate pairwise contrasts
    contrast_summary: Dict[str, Dict[str, float]] = {}
    for pair_name in ("M5_vs_M6", "M5_vs_M3", "M6_vs_M3"):
        prows = [r for r in pairwise_contrast_rows if r["comparison"] == pair_name]
        if not prows:
            continue
        cs: Dict[str, float] = {}
        for col in (
            "mean_event_jaccard_all_wins",
            "mean_event_jaccard_edge_wins",
            "mean_total_jaccard_edge_wins",
            "identical_event_set_edge_pct",
            "identical_corrupted_input_edge_pct",
            "identical_label_seq_edge_pct",
        ):
            vals = [float(r[col]) for r in prows]
            cs[f"{col}_mean"] = round(float(np.mean(vals)), 4)
            cs[f"{col}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
        contrast_summary[pair_name] = cs

    # M6 graph matching summary on seed 42
    s42_m6 = m6_maps[audit_seeds[0]]
    m6_graph_summary = {
        "seed": audit_seeds[0],
        "total_true_edges": sum(v.num_true_edges for v in s42_m6.values()),
        "total_g2_matched": sum(v.num_g2_matched for v in s42_m6.values()),
        "total_perm_direct": sum(v.num_perm_direct for v in s42_m6.values()),
        "total_g2_rewired": sum(v.num_g2_rewired for v in s42_m6.values()),
        "total_g1_fallback": sum(v.num_g1_fallback for v in s42_m6.values()),
        "total_unmatched": sum(v.num_unmatched for v in s42_m6.values()),
    }
    t_te = max(1, m6_graph_summary["total_true_edges"])
    m6_graph_summary["g2_match_rate_pct"] = round(100.0 * m6_graph_summary["total_g2_matched"] / t_te, 2)
    m6_graph_summary["g1_fallback_rate_pct"] = round(100.0 * m6_graph_summary["total_g1_fallback"] / t_te, 2)

    # Evaluate Section 7 Training Gate explicitly
    m5s = method_summary["M5"]
    m6s = method_summary["M6"]
    m3s = method_summary["M3"]
    m2s = method_summary["M2"]
    c56 = contrast_summary["M5_vs_M6"]

    gate_checks = {
        "zero_budget_and_partial_violations": (
            m5s["total_budget_violations"] == 0
            and m6s["total_budget_violations"] == 0
            and m5s["total_partial_violations"] == 0
            and m6s["total_partial_violations"] == 0
        ),
        "exact_total_and_event_budget_parity": (
            abs(float(m5s["total_mlm_targets_mean"]) - float(m2s["total_mlm_targets_mean"])) < 1e-6
            and abs(float(m6s["total_mlm_targets_mean"]) - float(m2s["total_mlm_targets_mean"])) < 1e-6
            and abs(float(m5s["realized_event_tokens_mean"]) - float(m2s["realized_event_tokens_mean"])) < 1e-6
            and abs(float(m6s["realized_event_tokens_mean"]) - float(m2s["realized_event_tokens_mean"])) < 1e-6
        ),
        "measurable_m5_m6_observable_contrast": (
            float(c56["mean_event_jaccard_edge_wins_mean"]) < 0.70
            and float(c56["identical_corrupted_input_edge_pct_mean"]) < 25.0
        ),
        "marginal_causal_exposure_matched_m5_m6": (
            abs(float(m5s["true_causal_target_share_pct_mean"]) - float(m6s["true_causal_target_share_pct_mean"])) < 1.0
        ),
        "meaningful_true_partner_visibility_gain_vs_controls": (
            float(m5s["vis_any_post_pct_mean"]) > float(m6s["vis_any_post_pct_mean"]) + 15.0
            and float(m5s["vis_any_post_pct_mean"]) > float(m3s["vis_any_post_pct_mean"]) + 30.0
            and float(m5s["vis_all_post_pct_mean"]) > float(m6s["vis_all_post_pct_mean"]) + 30.0
            and float(m5s["edges_both_masked_pre_pct_mean"]) < float(m6s["edges_both_masked_pre_pct_mean"]) * 0.4
        ),
    }
    gate_passed = all(gate_checks.values())

    return {
        "audit_seeds": list(audit_seeds),
        "exposures_per_seed": exposures_per_seed,
        "training_coverage_epochs": training_coverage_epochs,
        "per_run_rows": per_run_rows,
        "pairwise_contrast_rows": pairwise_contrast_rows,
        "method_summary": method_summary,
        "contrast_summary": contrast_summary,
        "m6_graph_matching_summary": m6_graph_summary,
        "training_gate": {
            "passed": gate_passed,
            "checks": gate_checks,
            "achieved_highlights": {
                "m5_event_share_pct": m5s["event_target_share_pct_mean"],
                "m6_event_share_pct": m6s["event_target_share_pct_mean"],
                "m5_true_causal_share_pct": m5s["true_causal_target_share_pct_mean"],
                "m6_true_causal_share_pct": m6s["true_causal_target_share_pct_mean"],
                "m5_vs_m6_causal_share_diff_pp": round(
                    float(m5s["true_causal_target_share_pct_mean"]) - float(m6s["true_causal_target_share_pct_mean"]), 4
                ),
                "m5_vis_any_pre_pct": m5s["vis_any_pre_pct_mean"],
                "m6_vis_any_pre_pct": m6s["vis_any_pre_pct_mean"],
                "m3_vis_any_pre_pct": m3s["vis_any_pre_pct_mean"],
                "m5_vis_any_post_pct": m5s["vis_any_post_pct_mean"],
                "m6_vis_any_post_pct": m6s["vis_any_post_pct_mean"],
                "m3_vis_any_post_pct": m3s["vis_any_post_pct_mean"],
                "m5_vis_all_pre_pct": m5s["vis_all_pre_pct_mean"],
                "m6_vis_all_pre_pct": m6s["vis_all_pre_pct_mean"],
                "m3_vis_all_pre_pct": m3s["vis_all_pre_pct_mean"],
                "m5_edges_both_masked_pre_pct": m5s["edges_both_masked_pre_pct_mean"],
                "m6_edges_both_masked_pre_pct": m6s["edges_both_masked_pre_pct_mean"],
                "m3_edges_both_masked_pre_pct": m3s["edges_both_masked_pre_pct_mean"],
                "m5_vs_m6_event_jaccard_edge_wins": c56["mean_event_jaccard_edge_wins_mean"],
                "m5_vs_m6_identical_corrupted_edge_pct": c56["identical_corrupted_input_edge_pct_mean"],
            },
        },
    }


def save_masking_audit_csv(per_run_rows: Sequence[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not per_run_rows:
        return
    fieldnames = list(per_run_rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_run_rows:
            writer.writerow(row)


def extract_masking_examples(
    windows: Sequence[WindowMaskInput],
    docs_by_id: Dict[str, ParsedDocument],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    m6_graphs: Dict[str, MatchedShuffledGraph],
    tokenizer: PreTrainedTokenizerBase,
    base_seed: int = 42,
    exposure_id: int = 0,
) -> Dict[str, object]:
    """Extract real MAVEN-ERE examples showing successful M5/M6 separation AND collapse cases."""
    mask_id = int(tokenizer.mask_token_id)
    valid_vocab = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)

    def _format_window_case(w: WindowMaskInput, case_type: str, note: str) -> Dict[str, object]:
        doc = docs_by_id[w.doc_id]
        g = graphs_by_wid[w.window_id]
        shuf_g = m6_graphs[w.window_id]
        m_lookup = {m.mention_id: m for m in doc.mentions}
        ev_label: Dict[str, str] = {}
        for eid, midxs in g.event_mention_indices.items():
            words = [m_lookup[w.complete_mentions[i].mention_id].trigger_word for i in midxs]
            ev_label[eid] = f"{words[0]} ({eid})"

        methods_out: Dict[str, object] = {}
        for method in ("M2", "M3", "M5", "M6"):
            if method in ("M2", "M3"):
                sel = select_targets_for_window(
                    w, method, base_seed=base_seed, exposure_id=exposure_id, share_non_event_samples=True
                )
                pdiag = None
            else:
                pdiag = select_causal_pair_targets_for_window(
                    w, g, method, base_seed=base_seed, exposure_id=exposure_id,
                    matched_shuffled_graph=(shuf_g if method == "M6" else None),
                    share_non_event_samples=True,
                )
                sel = pdiag.selection
            corr = apply_mlm_corruption(
                w.input_ids, sel.selected_positions, mask_id, valid_vocab,
                base_seed=base_seed, window_id=w.window_id, exposure_id=exposure_id,
            )
            vstats = _evaluate_partner_visibility_single(w, g, set(sel.selected_positions), corr.corrupted_input_ids)
            sel_ev_triggers = [
                f"{m_lookup[m.mention_id].trigger_word} [{m.event_id}, {'causal' if m.is_true_causal else 'other'}]"
                for m in w.complete_mentions
                if m.mention_id in set(sel.selected_mention_ids)
            ]
            # Decode first 120 content tokens of corrupted sequence for compact human readability
            excerpt_end = min(len(corr.corrupted_input_ids) - 1, 130)
            corrupted_excerpt = tokenizer.decode(
                corr.corrupted_input_ids[1:excerpt_end], skip_special_tokens=False
            ).strip()
            entry: Dict[str, object] = {
                "total_targets_B": len(sel.selected_positions),
                "event_targets_E": len(sel.selected_event_positions),
                "true_causal_tokens": sel.num_true_causal_tokens,
                "other_event_tokens": sel.num_other_event_tokens,
                "selected_event_triggers": sel_ev_triggers,
                "vis_any_pre_pct": round(100.0 * vstats["vis_any_pre"] / max(1, vstats["masked_edge_events_pre"]), 1),
                "vis_all_pre_pct": round(100.0 * vstats["vis_all_pre"] / max(1, vstats["masked_edge_events_pre"]), 1),
                "edges_both_masked_pre": vstats["edges_both_pre"],
                "total_undir_edges": vstats["total_undir_edges"],
                "corrupted_excerpt": corrupted_excerpt,
            }
            if pdiag is not None:
                entry["protected_partners"] = [ev_label[eid] for eid in pdiag.protected_event_ids]
                entry["coordinated_pairs"] = [
                    {
                        "target": ev_label[cp.target_event_id],
                        "partner": ev_label[cp.partner_event_id],
                        "masked_role": cp.masked_role,
                        "tier": cp.edge_tier,
                        "tok_dist": cp.token_distance,
                    }
                    for cp in pdiag.coordinated_pairs
                ]
            methods_out[method] = entry

        excerpt_end = min(len(w.input_ids) - 1, 130)
        orig_excerpt = tokenizer.decode(w.input_ids[1:excerpt_end], skip_special_tokens=True).strip()
        return {
            "case_type": case_type,
            "note": note,
            "window_id": w.window_id,
            "doc_id": w.doc_id,
            "title": doc.title,
            "original_excerpt": orig_excerpt,
            "annotated_causal_edges": [
                {
                    "source": ev_label[e.source_event_id],
                    "target": ev_label[e.target_event_id],
                    "relation_type": e.relation_type,
                    "tok_dist": e.token_distance,
                    "sent_dist": e.sentence_distance,
                }
                for e in g.true_edges[:15]
            ],
            "num_total_true_edges": len(g.true_edges),
            "m6_shuffled_edges_sample": [
                {
                    "source": ev_label[e.source_event_id],
                    "target": ev_label[e.target_event_id],
                    "tier": e.tier,
                    "tok_dist": e.token_distance,
                }
                for e in shuf_g.edges[:15]
            ],
            "methods": methods_out,
        }

    # Find 3 clear successful separation examples + 2 explicit collapse/fallback cases
    success_examples: List[Dict[str, object]] = []
    collapse_examples: List[Dict[str, object]] = []

    for w in windows:
        g = graphs_by_wid[w.window_id]
        shuf_g = m6_graphs[w.window_id]
        if len(success_examples) < 3 and 4 <= len(g.true_edges) <= 10 and len(w.input_ids) <= 280:
            d5 = select_causal_pair_targets_for_window(w, g, "M5", base_seed, exposure_id)
            d6 = select_causal_pair_targets_for_window(w, g, "M6", base_seed, exposure_id, matched_shuffled_graph=shuf_g)
            s3 = select_targets_for_window(w, "M3", base_seed, exposure_id)
            e5, e6 = set(d5.selection.selected_event_positions), set(d6.selection.selected_event_positions)
            j56 = len(e5 & e6) / max(1, len(e5 | e6))
            v5 = _evaluate_partner_visibility_single(w, g, set(d5.selection.selected_positions), w.input_ids)
            v6 = _evaluate_partner_visibility_single(w, g, set(d6.selection.selected_positions), w.input_ids)
            v3 = _evaluate_partner_visibility_single(w, g, set(s3.selected_positions), w.input_ids)
            if (
                len(d5.coordinated_pairs) >= 3
                and v5["edges_both_pre"] == 0
                and v6["edges_both_pre"] >= 1
                and v3["edges_both_pre"] >= 2
                and j56 <= 0.45
            ):
                success_examples.append(
                    _format_window_case(
                        w,
                        case_type="successful_separation",
                        note=(
                            f"Clean M5/M6 separation (event Jaccard={j56:.2f}): M5 co-masks 0/{v5['total_undir_edges']} "
                            f"true edges (100% partner visible), while M6 co-masks {v6['edges_both_pre']} and M3 co-masks {v3['edges_both_pre']}."
                        ),
                    )
                )

        if len(collapse_examples) < 1 and len(g.true_edges) == 1 and len(g.causal_event_ids) == 2 and shuf_g.num_g1_fallback >= 1:
            d5 = select_causal_pair_targets_for_window(w, g, "M5", base_seed, exposure_id)
            d6 = select_causal_pair_targets_for_window(w, g, "M6", base_seed, exposure_id, matched_shuffled_graph=shuf_g)
            if set(d5.selection.selected_event_positions) == set(d6.selection.selected_event_positions):
                collapse_examples.append(
                    _format_window_case(
                        w,
                        case_type="collapse_small_window_g1_fallback",
                        note=(
                            "Collapse case: window has only 2 causal events connected by 1 edge (0 non-causal G2 pairs available); "
                            "M6 falls back to a G1 (causal, other) pair and selects the identical event targets as M5."
                        ),
                    )
                )
        elif len(collapse_examples) == 1 and len(g.true_edges) >= 3:
            d5 = select_causal_pair_targets_for_window(w, g, "M5", base_seed, exposure_id)
            if d5.used_unbanned_causal_fill_fallback:
                collapse_examples.append(
                    _format_window_case(
                        w,
                        case_type="partial_collapse_quota_fill_fallback",
                        note=(
                            "Quota-conflict fallback case: insufficient non-causal events remain to satisfy exact event quota E "
                            "after partner protection, so M5 falls back to unbanned causal mentions (preserving exact E)."
                        ),
                    )
                )
        if len(success_examples) >= 3 and len(collapse_examples) >= 2:
            break

    return {
        "base_seed": base_seed,
        "exposure_id": exposure_id,
        "successful_examples": success_examples,
        "collapse_examples": collapse_examples,
    }
