"""Empirical dataset audit, window coverage, masking budget feasibility, and M4 control analysis."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
from scipy import stats
from transformers import PreTrainedTokenizerBase

from src.dataset import ParsedDocument
from src.tokenization import TokenizedDocument
from src.windowing import DocumentWindow, build_corpus_windows, round_half_up


def summarize_distribution(values: Sequence[float]) -> Dict[str, float]:
    """Return standard descriptive statistics and percentiles for a numeric sequence."""
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0.0,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.percentile(arr, 50)),
        "p75": float(np.percentile(arr, 75)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def compute_split_summary(docs_by_split: Dict[str, Sequence[ParsedDocument]]) -> List[Dict]:
    """Compute top-level dataset statistics across train, internal_dev, and held_out_eval."""
    rows: List[Dict] = []
    for split_name, docs in docs_by_split.items():
        n_docs = len(docs)
        n_sents = sum(len(d.sentences_tokens) for d in docs)
        n_words = sum(len(d.flat_words) for d in docs)
        n_events = sum(len(d.events) for d in docs)
        n_mentions = sum(len(d.mentions) for d in docs)
        n_causal_events = sum(
            1 for d in docs for ev in d.events.values() if ev.is_causal_participant
        )
        n_causal_mentions = sum(
            1 for d in docs for m in d.mentions if m.is_causal_participant
        )
        n_cause = sum(
            1 for d in docs for r in d.causal_relations if r.relation_type == "CAUSE"
        )
        n_precond = sum(
            1 for d in docs for r in d.causal_relations if r.relation_type == "PRECONDITION"
        )
        n_rels = n_cause + n_precond
        n_docs_no_causal = sum(1 for d in docs if len(d.causal_relations) == 0)
        n_docs_all_causal = sum(
            1
            for d in docs
            if len(d.events) > 0
            and all(ev.is_causal_participant for ev in d.events.values())
        )
        n_issues = sum(len(d.issues) for d in docs)

        rows.append(
            {
                "split": split_name,
                "num_docs": n_docs,
                "num_sentences": n_sents,
                "num_words": n_words,
                "num_events": n_events,
                "num_mentions": n_mentions,
                "num_causal_relations": n_rels,
                "num_cause_relations": n_cause,
                "num_precondition_relations": n_precond,
                "num_causal_events": n_causal_events,
                "causal_event_fraction": n_causal_events / n_events if n_events else 0.0,
                "num_causal_mentions": n_causal_mentions,
                "causal_mention_fraction": n_causal_mentions / n_mentions if n_mentions else 0.0,
                "docs_without_causal_relations": n_docs_no_causal,
                "docs_without_causal_fraction": n_docs_no_causal / n_docs if n_docs else 0.0,
                "docs_all_events_causal": n_docs_all_causal,
                "docs_all_events_causal_fraction": n_docs_all_causal / n_docs if n_docs else 0.0,
                "annotation_issues": n_issues,
            }
        )
    return rows


def _classify_relation_sentence_span(doc: ParsedDocument) -> List[Dict]:
    """Classify each causal relation by minimum sentence/word distance across coreferential mentions."""
    results: List[Dict] = []
    for rel in doc.causal_relations:
        src_ev = doc.events[rel.source_event_id]
        tgt_ev = doc.events[rel.target_event_id]
        min_sent_dist = None
        min_word_dist = None
        for m1 in src_ev.mentions:
            for m2 in tgt_ev.mentions:
                sd = abs(m1.sent_id - m2.sent_id)
                if min_sent_dist is None or sd < min_sent_dist:
                    min_sent_dist = sd
                # Distance between trigger spans in document words (0 if adjacent/overlapping)
                if m1.doc_word_offset[1] <= m2.doc_word_offset[0]:
                    wd = m2.doc_word_offset[0] - m1.doc_word_offset[1]
                elif m2.doc_word_offset[1] <= m1.doc_word_offset[0]:
                    wd = m1.doc_word_offset[0] - m2.doc_word_offset[1]
                else:
                    wd = 0
                if min_word_dist is None or wd < min_word_dist:
                    min_word_dist = wd
        results.append(
            {
                "relation": rel,
                "is_within_sentence": (min_sent_dist == 0),
                "min_sent_dist": min_sent_dist if min_sent_dist is not None else -1,
                "min_word_dist": min_word_dist if min_word_dist is not None else -1,
            }
        )
    return results


def compute_empirical_dataset_audit(tok_docs: Sequence[TokenizedDocument]) -> Dict:
    """Comprehensive Section 8 empirical audit on the training partition."""
    n_docs = len(tok_docs)

    sents_per_doc: List[int] = []
    words_per_doc: List[int] = []
    subwords_per_doc: List[int] = []
    events_per_doc: List[int] = []
    mentions_per_doc: List[int] = []
    causal_rels_per_doc: List[int] = []
    cause_rels_per_doc: List[int] = []
    precond_rels_per_doc: List[int] = []
    causal_events_per_doc: List[int] = []
    causal_mentions_per_doc: List[int] = []

    causal_event_frac_per_doc: List[float] = []
    causal_mention_frac_per_doc: List[float] = []
    event_tok_frac_per_doc: List[float] = []
    causal_tok_frac_of_doc_per_doc: List[float] = []
    causal_tok_frac_of_event_per_doc: List[float] = []

    all_trigger_word_lens: List[int] = []
    all_trigger_subword_lens: List[int] = []
    causal_trigger_word_lens: List[int] = []
    causal_trigger_subword_lens: List[int] = []
    noncausal_trigger_word_lens: List[int] = []
    noncausal_trigger_subword_lens: List[int] = []

    mentions_per_event_all: List[int] = []
    mentions_per_event_causal: List[int] = []
    mentions_per_event_noncausal: List[int] = []

    event_role_counts = Counter()
    mention_role_counts = Counter()
    event_reltype_counts = Counter()  # cause_only, precond_only, both, neither

    total_event_subwords = 0
    total_causal_subwords = 0
    total_other_event_subwords = 0
    total_overlap_subwords = 0
    total_cross_cat_overlap_subwords = 0
    total_overlap_mention_pairs = 0
    docs_with_overlap = 0

    docs_no_causal = 0
    docs_all_events_causal = 0
    docs_gt75_causal_event_toks = 0
    docs_gt90_causal_event_toks = 0
    docs_with_events = 0

    within_sent_rels = 0
    cross_sent_rels = 0
    within_sent_cause = 0
    within_sent_precond = 0
    rel_min_sent_dists: List[int] = []
    rel_min_subword_dists: List[int] = []

    parse_issues_total = 0
    align_issues_total = 0

    for td in tok_docs:
        doc = td.doc
        parse_issues_total += len(doc.issues)
        align_issues_total += len(td.alignment_issues)

        n_s = len(doc.sentences_tokens)
        n_w = len(doc.flat_words)
        n_sub = len(td.input_ids)
        n_ev = len(doc.events)
        n_m = len(doc.mentions)
        n_c_rels = len(doc.causal_relations)
        n_cause = sum(1 for r in doc.causal_relations if r.relation_type == "CAUSE")
        n_pre = sum(1 for r in doc.causal_relations if r.relation_type == "PRECONDITION")
        n_c_ev = sum(1 for ev in doc.events.values() if ev.is_causal_participant)
        n_c_m = sum(1 for m in doc.mentions if m.is_causal_participant)

        sents_per_doc.append(n_s)
        words_per_doc.append(n_w)
        subwords_per_doc.append(n_sub)
        events_per_doc.append(n_ev)
        mentions_per_doc.append(n_m)
        causal_rels_per_doc.append(n_c_rels)
        cause_rels_per_doc.append(n_cause)
        precond_rels_per_doc.append(n_pre)
        causal_events_per_doc.append(n_c_ev)
        causal_mentions_per_doc.append(n_c_m)

        if n_c_rels == 0:
            docs_no_causal += 1
        if n_ev > 0:
            docs_with_events += 1
            causal_event_frac_per_doc.append(n_c_ev / n_ev)
            if n_c_ev == n_ev:
                docs_all_events_causal += 1
        if n_m > 0:
            causal_mention_frac_per_doc.append(n_c_m / n_m)

        n_ev_sub = len(td.all_event_subwords)
        n_c_sub = len(td.causal_event_subwords)
        n_o_sub = len(td.other_event_subwords)
        total_event_subwords += n_ev_sub
        total_causal_subwords += n_c_sub
        total_other_event_subwords += n_o_sub
        total_overlap_subwords += len(td.overlap_subwords)
        total_cross_cat_overlap_subwords += len(td.cross_category_overlap_subwords)
        total_overlap_mention_pairs += td.overlapping_mention_pairs
        if td.overlapping_mention_pairs > 0:
            docs_with_overlap += 1

        if n_sub > 0:
            event_tok_frac_per_doc.append(n_ev_sub / n_sub)
            causal_tok_frac_of_doc_per_doc.append(n_c_sub / n_sub)
        if n_ev_sub > 0:
            cf = n_c_sub / n_ev_sub
            causal_tok_frac_of_event_per_doc.append(cf)
            if cf > 0.75:
                docs_gt75_causal_event_toks += 1
            if cf > 0.90:
                docs_gt90_causal_event_toks += 1

        for ev in doc.events.values():
            event_role_counts[ev.causal_role] += 1
            if ev.participates_in_cause and ev.participates_in_precondition:
                event_reltype_counts["both_cause_and_precondition"] += 1
            elif ev.participates_in_cause:
                event_reltype_counts["cause_only"] += 1
            elif ev.participates_in_precondition:
                event_reltype_counts["precondition_only"] += 1
            else:
                event_reltype_counts["neither"] += 1

            m_cnt = len(ev.mentions)
            mentions_per_event_all.append(m_cnt)
            if ev.is_causal_participant:
                mentions_per_event_causal.append(m_cnt)
            else:
                mentions_per_event_noncausal.append(m_cnt)

        # Build event_id -> subword spans for relation distance computation
        ev_sub_spans: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for am in td.aligned_mentions:
            m = am.mention
            ev_sub_spans[m.event_id].append(am.subword_span)
            mention_role_counts[m.causal_role] += 1
            wlen = am.num_words
            slen = am.num_subwords
            all_trigger_word_lens.append(wlen)
            all_trigger_subword_lens.append(slen)
            if m.is_causal_participant:
                causal_trigger_word_lens.append(wlen)
                causal_trigger_subword_lens.append(slen)
            else:
                noncausal_trigger_word_lens.append(wlen)
                noncausal_trigger_subword_lens.append(slen)

        for rinfo in _classify_relation_sentence_span(doc):
            rel = rinfo["relation"]
            if rinfo["is_within_sentence"]:
                within_sent_rels += 1
                if rel.relation_type == "CAUSE":
                    within_sent_cause += 1
                else:
                    within_sent_precond += 1
            else:
                cross_sent_rels += 1
            if rinfo["min_sent_dist"] >= 0:
                rel_min_sent_dists.append(rinfo["min_sent_dist"])

            # Minimum subword span distance (span needed to cover both mentions completely)
            s_spans = ev_sub_spans.get(rel.source_event_id, [])
            t_spans = ev_sub_spans.get(rel.target_event_id, [])
            min_cover_len = None
            for a1, b1 in s_spans:
                for a2, b2 in t_spans:
                    cover = max(b1, b2) - min(a1, a2)
                    if min_cover_len is None or cover < min_cover_len:
                        min_cover_len = cover
            if min_cover_len is not None:
                rel_min_subword_dists.append(min_cover_len)

    total_sents = sum(sents_per_doc)
    total_words = sum(words_per_doc)
    total_subwords = sum(subwords_per_doc)
    total_events = sum(events_per_doc)
    total_mentions = sum(mentions_per_doc)
    total_causal_rels = sum(causal_rels_per_doc)
    total_cause_rels = sum(cause_rels_per_doc)
    total_precond_rels = sum(precond_rels_per_doc)
    total_causal_events = sum(causal_events_per_doc)
    total_causal_mentions = sum(causal_mentions_per_doc)

    # Statistical comparison: causal vs non-causal trigger subword lengths & coref chain lengths
    mwu_trigger_len = (
        stats.mannwhitneyu(
            causal_trigger_subword_lens, noncausal_trigger_subword_lens, alternative="two-sided"
        )
        if causal_trigger_subword_lens and noncausal_trigger_subword_lens
        else None
    )
    mwu_coref_len = (
        stats.mannwhitneyu(
            mentions_per_event_causal, mentions_per_event_noncausal, alternative="two-sided"
        )
        if mentions_per_event_causal and mentions_per_event_noncausal
        else None
    )

    return {
        "aggregates": {
            "num_documents": n_docs,
            "num_sentences": total_sents,
            "num_words": total_words,
            "num_subword_tokens": total_subwords,
            "subwords_per_word": total_subwords / total_words if total_words else 0.0,
            "num_events": total_events,
            "num_mentions": total_mentions,
            "mentions_per_event": total_mentions / total_events if total_events else 0.0,
            "num_causal_relations": total_causal_rels,
            "num_cause_relations": total_cause_rels,
            "num_precondition_relations": total_precond_rels,
            "cause_share_of_causal_relations": (
                total_cause_rels / total_causal_rels if total_causal_rels else 0.0
            ),
            "precondition_share_of_causal_relations": (
                total_precond_rels / total_causal_rels if total_causal_rels else 0.0
            ),
            "num_causal_events": total_causal_events,
            "causal_event_fraction": total_causal_events / total_events if total_events else 0.0,
            "num_causal_mentions": total_causal_mentions,
            "causal_mention_fraction": (
                total_causal_mentions / total_mentions if total_mentions else 0.0
            ),
            "unique_event_trigger_subwords": total_event_subwords,
            "event_trigger_subword_fraction_of_doc": (
                total_event_subwords / total_subwords if total_subwords else 0.0
            ),
            "unique_causal_trigger_subwords": total_causal_subwords,
            "causal_trigger_subword_fraction_of_doc": (
                total_causal_subwords / total_subwords if total_subwords else 0.0
            ),
            "unique_other_event_trigger_subwords": total_other_event_subwords,
            "other_event_trigger_subword_fraction_of_doc": (
                total_other_event_subwords / total_subwords if total_subwords else 0.0
            ),
            "causal_share_of_event_trigger_subwords": (
                total_causal_subwords / total_event_subwords if total_event_subwords else 0.0
            ),
            "overlapping_mention_pairs": total_overlap_mention_pairs,
            "docs_with_overlapping_mentions": docs_with_overlap,
            "overlapping_subword_positions": total_overlap_subwords,
            "cross_category_overlap_subwords": total_cross_cat_overlap_subwords,
            "docs_with_no_causal_relations": docs_no_causal,
            "docs_with_no_causal_fraction": docs_no_causal / n_docs if n_docs else 0.0,
            "docs_with_all_events_causal": docs_all_events_causal,
            "docs_with_all_events_causal_fraction": (
                docs_all_events_causal / docs_with_events if docs_with_events else 0.0
            ),
            "docs_gt75pct_causal_event_tokens": docs_gt75_causal_event_toks,
            "docs_gt90pct_causal_event_tokens": docs_gt90_causal_event_toks,
            "within_sentence_causal_relations": within_sent_rels,
            "within_sentence_causal_fraction": (
                within_sent_rels / total_causal_rels if total_causal_rels else 0.0
            ),
            "cross_sentence_causal_relations": cross_sent_rels,
            "cross_sentence_causal_fraction": (
                cross_sent_rels / total_causal_rels if total_causal_rels else 0.0
            ),
            "within_sentence_cause_fraction": (
                within_sent_cause / total_cause_rels if total_cause_rels else 0.0
            ),
            "within_sentence_precondition_fraction": (
                within_sent_precond / total_precond_rels if total_precond_rels else 0.0
            ),
            "parse_issues_total": parse_issues_total,
            "alignment_issues_total": align_issues_total,
        },
        "event_role_breakdown": {
            role: {
                "count": int(event_role_counts[role]),
                "fraction": event_role_counts[role] / total_events if total_events else 0.0,
            }
            for role in ("source", "target", "both", "neither")
        },
        "mention_role_breakdown": {
            role: {
                "count": int(mention_role_counts[role]),
                "fraction": mention_role_counts[role] / total_mentions if total_mentions else 0.0,
            }
            for role in ("source", "target", "both", "neither")
        },
        "event_relation_type_participation": {
            k: {
                "count": int(event_reltype_counts[k]),
                "fraction": event_reltype_counts[k] / total_events if total_events else 0.0,
            }
            for k in ("cause_only", "precondition_only", "both_cause_and_precondition", "neither")
        },
        "distributions": {
            "sentences_per_doc": summarize_distribution(sents_per_doc),
            "words_per_doc": summarize_distribution(words_per_doc),
            "subwords_per_doc": summarize_distribution(subwords_per_doc),
            "events_per_doc": summarize_distribution(events_per_doc),
            "mentions_per_doc": summarize_distribution(mentions_per_doc),
            "causal_relations_per_doc": summarize_distribution(causal_rels_per_doc),
            "cause_relations_per_doc": summarize_distribution(cause_rels_per_doc),
            "precondition_relations_per_doc": summarize_distribution(precond_rels_per_doc),
            "causal_events_per_doc": summarize_distribution(causal_events_per_doc),
            "causal_mentions_per_doc": summarize_distribution(causal_mentions_per_doc),
            "causal_event_fraction_per_doc": summarize_distribution(causal_event_frac_per_doc),
            "causal_mention_fraction_per_doc": summarize_distribution(
                causal_mention_frac_per_doc
            ),
            "event_token_fraction_of_doc": summarize_distribution(event_tok_frac_per_doc),
            "causal_token_fraction_of_doc": summarize_distribution(
                causal_tok_frac_of_doc_per_doc
            ),
            "causal_token_fraction_of_event_tokens_per_doc": summarize_distribution(
                causal_tok_frac_of_event_per_doc
            ),
            "trigger_word_len_all": summarize_distribution(all_trigger_word_lens),
            "trigger_subword_len_all": summarize_distribution(all_trigger_subword_lens),
            "trigger_word_len_causal": summarize_distribution(causal_trigger_word_lens),
            "trigger_subword_len_causal": summarize_distribution(causal_trigger_subword_lens),
            "trigger_word_len_noncausal": summarize_distribution(noncausal_trigger_word_lens),
            "trigger_subword_len_noncausal": summarize_distribution(
                noncausal_trigger_subword_lens
            ),
            "mentions_per_event_all": summarize_distribution(mentions_per_event_all),
            "mentions_per_event_causal": summarize_distribution(mentions_per_event_causal),
            "mentions_per_event_noncausal": summarize_distribution(mentions_per_event_noncausal),
            "causal_rel_min_sentence_distance": summarize_distribution(rel_min_sent_dists),
            "causal_rel_min_cover_subwords": summarize_distribution(rel_min_subword_dists),
        },
        "statistical_comparisons": {
            "causal_vs_noncausal_trigger_subword_len_mwu": (
                {"statistic": float(mwu_trigger_len.statistic), "pvalue": float(mwu_trigger_len.pvalue)}
                if mwu_trigger_len is not None
                else None
            ),
            "causal_vs_noncausal_mentions_per_event_mwu": (
                {"statistic": float(mwu_coref_len.statistic), "pvalue": float(mwu_coref_len.pvalue)}
                if mwu_coref_len is not None
                else None
            ),
        },
        "raw_arrays_for_plotting": {
            "subwords_per_doc": subwords_per_doc,
            "causal_token_fraction_of_event_tokens_per_doc": causal_tok_frac_of_event_per_doc,
            "event_token_fraction_of_doc": event_tok_frac_per_doc,
            "causal_token_fraction_of_doc": causal_tok_frac_of_doc_per_doc,
            "trigger_subword_len_causal": causal_trigger_subword_lens,
            "trigger_subword_len_noncausal": noncausal_trigger_subword_lens,
        },
    }


def compute_window_coverage_audit(
    tok_docs: Sequence[TokenizedDocument],
    windows: Sequence[DocumentWindow],
    windows_by_doc: Dict[str, List[DocumentWindow]],
    max_length: int,
    overlap_fraction: float,
) -> Dict:
    """Section 9 window-level causal coverage and relation endpoint recovery audit."""
    n_windows = len(windows)
    doc_map = {td.doc.doc_id: td for td in tok_docs}

    # Window-level presence indicators and distributions
    win_has_event = 0
    win_has_causal = 0
    win_has_other_event = 0
    win_has_both_endpoints = 0

    eligible_per_win: List[int] = []
    event_toks_per_win: List[int] = []
    causal_toks_per_win: List[int] = []
    other_toks_per_win: List[int] = []
    causal_frac_among_event_per_win: List[float] = []

    win_complete_mentions_all = 0
    win_partial_mentions_all = 0
    win_complete_mentions_causal = 0
    win_partial_mentions_causal = 0

    total_win_rel_occurrences = 0
    total_win_mention_pair_occurrences = 0

    for w in windows:
        td = doc_map[w.doc_id]
        eligible_per_win.append(len(w.eligible_positions))
        n_ev = len(w.all_event_positions)
        n_c = len(w.causal_event_positions)
        n_o = len(w.other_event_positions)
        event_toks_per_win.append(n_ev)
        causal_toks_per_win.append(n_c)
        other_toks_per_win.append(n_o)
        if n_ev > 0:
            win_has_event += 1
            causal_frac_among_event_per_win.append(n_c / n_ev)
        if n_c > 0:
            win_has_causal += 1
        if n_o > 0:
            win_has_other_event += 1

        win_complete_mentions_all += len(w.complete_mentions)
        win_partial_mentions_all += len(w.partial_mentions)
        win_complete_mentions_causal += sum(
            1 for wm in w.complete_mentions if wm.is_causal_participant
        )
        win_partial_mentions_causal += sum(
            1 for wm in w.partial_mentions if wm.is_causal_participant
        )

        # Count mentions per event inside this window for mention-pair co-occurrence count
        ev_complete_counts: Counter = Counter(wm.event_id for wm in w.complete_mentions)
        w_rels_present = 0
        for rel in td.doc.causal_relations:
            c_src = ev_complete_counts.get(rel.source_event_id, 0)
            c_tgt = ev_complete_counts.get(rel.target_event_id, 0)
            if c_src > 0 and c_tgt > 0:
                w_rels_present += 1
                total_win_mention_pair_occurrences += c_src * c_tgt
        if w_rels_present > 0:
            win_has_both_endpoints += 1
            total_win_rel_occurrences += w_rels_present

    # Document-level unique causal relation recovery & unique mention recovery & token exposure
    total_unique_rels = 0
    rel_both_common = 0
    rel_both_separate_no_common = 0
    rel_only_one_visible = 0
    rel_neither_visible = 0

    by_type = {
        "CAUSE": {"total": 0, "both_common": 0},
        "PRECONDITION": {"total": 0, "both_common": 0},
    }
    by_sent_span = {
        "within_sentence": {"total": 0, "both_common": 0},
        "cross_sentence": {"total": 0, "both_common": 0},
    }

    total_unique_mentions = 0
    unique_mentions_complete_in_any_win = 0
    total_unique_causal_mentions = 0
    unique_causal_mentions_complete_in_any_win = 0

    total_unique_subwords = 0
    total_window_subword_exposures = 0
    unique_subwords_exposed_ge2 = 0
    windows_per_doc: List[int] = []

    for td in tok_docs:
        doc = td.doc
        doc_wins = windows_by_doc.get(doc.doc_id, [])
        windows_per_doc.append(len(doc_wins))

        # Unique token exposure
        n_sub = len(td.input_ids)
        total_unique_subwords += n_sub
        exposure = np.zeros(n_sub, dtype=np.int32)
        seen_complete_mids: Set[str] = set()
        seen_complete_eids_union: Set[str] = set()
        for w in doc_wins:
            ds, de = w.doc_subword_span
            exposure[ds:de] += 1
            total_window_subword_exposures += de - ds
            for wm in w.complete_mentions:
                seen_complete_mids.add(wm.mention_id)
            seen_complete_eids_union.update(w.complete_event_ids)
        unique_subwords_exposed_ge2 += int(np.sum(exposure >= 2))

        for m in doc.mentions:
            total_unique_mentions += 1
            if m.mention_id in seen_complete_mids:
                unique_mentions_complete_in_any_win += 1
            if m.is_causal_participant:
                total_unique_causal_mentions += 1
                if m.mention_id in seen_complete_mids:
                    unique_causal_mentions_complete_in_any_win += 1

        # Unique event-level causal relation coverage
        rel_infos = _classify_relation_sentence_span(doc)
        for rinfo in rel_infos:
            rel = rinfo["relation"]
            total_unique_rels += 1
            by_type[rel.relation_type]["total"] += 1
            span_key = "within_sentence" if rinfo["is_within_sentence"] else "cross_sentence"
            by_sent_span[span_key]["total"] += 1

            common = any(
                (rel.source_event_id in w.complete_event_ids)
                and (rel.target_event_id in w.complete_event_ids)
                for w in doc_wins
            )
            if common:
                rel_both_common += 1
                by_type[rel.relation_type]["both_common"] += 1
                by_sent_span[span_key]["both_common"] += 1
            else:
                src_vis = rel.source_event_id in seen_complete_eids_union
                tgt_vis = rel.target_event_id in seen_complete_eids_union
                if src_vis and tgt_vis:
                    rel_both_separate_no_common += 1
                elif src_vis or tgt_vis:
                    rel_only_one_visible += 1
                else:
                    rel_neither_visible += 1

    total_win_mention_occ = win_complete_mentions_all + win_partial_mentions_all
    total_win_causal_mention_occ = win_complete_mentions_causal + win_partial_mentions_causal
    no_common_total = rel_both_separate_no_common + rel_only_one_visible + rel_neither_visible

    return {
        "max_length": max_length,
        "overlap_fraction": overlap_fraction,
        "num_windows": n_windows,
        "windows_per_doc_mean": float(np.mean(windows_per_doc)) if windows_per_doc else 0.0,
        "windows_per_doc_median": float(np.median(windows_per_doc)) if windows_per_doc else 0.0,
        "windows_with_event_count": win_has_event,
        "windows_with_event_frac": win_has_event / n_windows if n_windows else 0.0,
        "windows_with_causal_count": win_has_causal,
        "windows_with_causal_frac": win_has_causal / n_windows if n_windows else 0.0,
        "windows_with_other_event_count": win_has_other_event,
        "windows_with_other_event_frac": win_has_other_event / n_windows if n_windows else 0.0,
        "windows_with_both_rel_endpoints_count": win_has_both_endpoints,
        "windows_with_both_rel_endpoints_frac": (
            win_has_both_endpoints / n_windows if n_windows else 0.0
        ),
        # Event-level unique causal relation coverage
        "total_unique_causal_relations": total_unique_rels,
        "rels_both_in_common_window_count": rel_both_common,
        "rels_both_in_common_window_frac": (
            rel_both_common / total_unique_rels if total_unique_rels else 0.0
        ),
        "rels_no_common_window_count": no_common_total,
        "rels_no_common_window_frac": (
            no_common_total / total_unique_rels if total_unique_rels else 0.0
        ),
        "rels_both_separate_never_common_count": rel_both_separate_no_common,
        "rels_both_separate_never_common_frac": (
            rel_both_separate_no_common / total_unique_rels if total_unique_rels else 0.0
        ),
        "rels_only_one_endpoint_visible_count": rel_only_one_visible,
        "rels_only_one_endpoint_visible_frac": (
            rel_only_one_visible / total_unique_rels if total_unique_rels else 0.0
        ),
        "rels_neither_endpoint_visible_count": rel_neither_visible,
        "rels_neither_endpoint_visible_frac": (
            rel_neither_visible / total_unique_rels if total_unique_rels else 0.0
        ),
        "cause_rels_common_window_frac": (
            by_type["CAUSE"]["both_common"] / by_type["CAUSE"]["total"]
            if by_type["CAUSE"]["total"]
            else 0.0
        ),
        "precond_rels_common_window_frac": (
            by_type["PRECONDITION"]["both_common"] / by_type["PRECONDITION"]["total"]
            if by_type["PRECONDITION"]["total"]
            else 0.0
        ),
        "within_sent_rels_common_window_frac": (
            by_sent_span["within_sentence"]["both_common"]
            / by_sent_span["within_sentence"]["total"]
            if by_sent_span["within_sentence"]["total"]
            else 0.0
        ),
        "cross_sent_rels_common_window_frac": (
            by_sent_span["cross_sentence"]["both_common"]
            / by_sent_span["cross_sentence"]["total"]
            if by_sent_span["cross_sentence"]["total"]
            else 0.0
        ),
        # Window-level relation and mention-pair occurrences (distinct from unique coverage)
        "window_level_rel_occurrences": total_win_rel_occurrences,
        "window_level_mention_pair_occurrences": total_win_mention_pair_occurrences,
        # Complete vs partial trigger statistics
        "win_complete_mentions_all": win_complete_mentions_all,
        "win_partial_mentions_all": win_partial_mentions_all,
        "win_partial_mention_frac_all": (
            win_partial_mentions_all / total_win_mention_occ if total_win_mention_occ else 0.0
        ),
        "win_complete_mentions_causal": win_complete_mentions_causal,
        "win_partial_mentions_causal": win_partial_mentions_causal,
        "win_partial_mention_frac_causal": (
            win_partial_mentions_causal / total_win_causal_mention_occ
            if total_win_causal_mention_occ
            else 0.0
        ),
        "unique_mentions_complete_in_any_win_frac": (
            unique_mentions_complete_in_any_win / total_unique_mentions
            if total_unique_mentions
            else 0.0
        ),
        "unique_causal_mentions_complete_in_any_win_frac": (
            unique_causal_mentions_complete_in_any_win / total_unique_causal_mentions
            if total_unique_causal_mentions
            else 0.0
        ),
        # Overlap exposure overhead
        "total_unique_doc_subwords": total_unique_subwords,
        "total_window_eligible_tokens": total_window_subword_exposures,
        "token_exposure_multiplier": (
            total_window_subword_exposures / total_unique_subwords
            if total_unique_subwords
            else 0.0
        ),
        "token_exposure_overhead_pct": (
            100.0 * (total_window_subword_exposures / total_unique_subwords - 1.0)
            if total_unique_subwords
            else 0.0
        ),
        "unique_subwords_exposed_ge2_frac": (
            unique_subwords_exposed_ge2 / total_unique_subwords if total_unique_subwords else 0.0
        ),
        # Per-window token distributions
        "distributions": {
            "eligible_tokens_per_window": summarize_distribution(eligible_per_win),
            "event_tokens_per_window": summarize_distribution(event_toks_per_win),
            "causal_tokens_per_window": summarize_distribution(causal_toks_per_win),
            "other_event_tokens_per_window": summarize_distribution(other_toks_per_win),
            "causal_frac_among_event_tokens_per_window": summarize_distribution(
                causal_frac_among_event_per_win
            ),
        },
    }


def max_complete_span_tokens(
    spans: Sequence[Tuple[int, int]],
    budget: int,
) -> int:
    """Exact maximum union size <= ``budget`` achievable by selecting complete trigger spans.

    Handles both disjoint spans (fast O(k * budget) 0/1 subset-sum DP) and
    overlapping spans (connected-component exact subset enumeration when component
    size <= 14, with greedy fallback for oversized overlapping clusters).
    """
    if budget <= 0 or not spans:
        return 0

    # Deduplicate identical spans
    unique_spans = sorted({(s, e) for s, e in spans if e > s})
    if not unique_spans:
        return 0

    # Group into overlapping connected components
    components: List[List[Tuple[int, int]]] = []
    cur_comp = [unique_spans[0]]
    cur_end = unique_spans[0][1]
    for sp in unique_spans[1:]:
        if sp[0] < cur_end:
            cur_comp.append(sp)
            cur_end = max(cur_end, sp[1])
        else:
            components.append(cur_comp)
            cur_comp = [sp]
            cur_end = sp[1]
    components.append(cur_comp)

    # For each component, compute achievable distinct union sizes <= budget
    reachable: Set[int] = {0}
    for comp in components:
        if len(comp) == 1:
            sz = comp[0][1] - comp[0][0]
            if sz <= budget:
                reachable = reachable | {r + sz for r in reachable if r + sz <= budget}
        elif len(comp) <= 14:
            comp_sizes: Set[int] = {0}
            n = len(comp)
            pos_sets = [set(range(s, e)) for s, e in comp]
            for mask in range(1, 1 << n):
                union_pos: Set[int] = set()
                for idx in range(n):
                    if mask & (1 << idx):
                        union_pos.update(pos_sets[idx])
                sz = len(union_pos)
                if sz <= budget:
                    comp_sizes.add(sz)
            reachable = {
                r + c for r in reachable for c in comp_sizes if r + c <= budget
            }
        else:
            # Greedy fallback for an abnormally huge overlapping cluster
            union_pos: Set[int] = set()
            comp_sizes = {0}
            for s, e in sorted(comp, key=lambda x: -(x[1] - x[0])):
                cand = union_pos | set(range(s, e))
                if len(cand) <= budget:
                    union_pos = cand
                    comp_sizes.add(len(union_pos))
            reachable = {
                r + c for r in reachable for c in comp_sizes if r + c <= budget
            }
        if budget in reachable:
            return budget

    return max(reachable)


def compute_masking_budget_feasibility(
    windows: Sequence[DocumentWindow],
    max_length: int,
    overlap_fraction: float,
    mlm_rate: float = 0.15,
    causal_allocations: Sequence[float] = (0.25, 0.50, 0.75),
) -> List[Dict]:
    """Section 10 masking budget feasibility audit (token-level + span-aware + M2 contrast).

    Explicit rounding convention: ``round_half_up``:
      - ``B = min(E, round_half_up(mlm_rate * E))``
      - ``R_c = min(B, round_half_up(alpha * B))``
    """
    results: List[Dict] = []

    for alpha in causal_allocations:
        n_windows = len(windows)
        n_active = 0  # Windows with B > 0

        sum_E = 0
        sum_B = 0
        sum_A_ev = 0
        sum_A_c = 0
        sum_A_o = 0
        sum_R_c = 0
        sum_F_c = 0
        sum_F_c_span = 0
        sum_fallback = 0
        sum_fallback_span = 0
        sum_fallback_to_other_ev = 0
        sum_fallback_to_random = 0
        sum_F_o_unconstrained = 0
        sum_F_rand_unconstrained = 0

        # M1 & M2 reference expectations
        sum_m1_causal = 0.0
        sum_m1_event = 0.0
        sum_m2_unconstrained_causal = 0.0
        sum_m2_unconstrained_event = 0.0
        sum_m2_capped_causal = 0.0
        sum_m2_capped_event = 0.0
        n_win_A_ev_le_B = 0
        n_win_A_ev_gt_B = 0

        n_sufficient = 0
        n_sufficient_span = 0
        n_requires_fallback = 0
        n_requires_fallback_span = 0
        n_zero_causal = 0

        feasible_frac_per_win: List[float] = []
        feasible_span_frac_per_win: List[float] = []
        fallback_frac_per_win: List[float] = []
        fallback_tokens_per_win: List[int] = []
        m2_unconstrained_causal_frac_per_win: List[float] = []
        m2_capped_causal_frac_per_win: List[float] = []
        m1_causal_frac_per_win: List[float] = []

        for w in windows:
            E = len(w.eligible_positions)
            B = min(E, round_half_up(mlm_rate * E))
            A_ev = len(w.all_event_positions)
            A_c = len(w.causal_event_positions)
            A_o = len(w.other_event_positions)
            R_c = min(B, round_half_up(alpha * B))

            sum_E += E
            sum_B += B
            sum_A_ev += A_ev
            sum_A_c += A_c
            sum_A_o += A_o
            sum_R_c += R_c

            if B <= 0:
                continue
            n_active += 1

            F_c = min(R_c, A_c)
            fallback = R_c - F_c
            fb_to_other = min(fallback, A_o)
            fb_to_rand = fallback - fb_to_other

            # If remaining budget goes to other events first, then random:
            rem_after_c = B - F_c
            F_o = min(rem_after_c, A_o)
            F_rand = B - F_c - F_o

            # Span-aware strict-cap feasibility (complete causal trigger spans <= R_c)
            causal_spans = [
                wm.window_subword_span
                for wm in w.complete_mentions
                if wm.is_causal_participant
            ]
            F_c_span = max_complete_span_tokens(causal_spans, R_c)
            fallback_span = R_c - F_c_span

            sum_F_c += F_c
            sum_F_c_span += F_c_span
            sum_fallback += fallback
            sum_fallback_span += fallback_span
            sum_fallback_to_other_ev += fb_to_other
            sum_fallback_to_random += fb_to_rand
            sum_F_o_unconstrained += F_o
            sum_F_rand_unconstrained += F_rand

            if A_c >= R_c:
                n_sufficient += 1
            if F_c_span >= R_c:
                n_sufficient_span += 1
            if fallback > 0:
                n_requires_fallback += 1
            if fallback_span > 0:
                n_requires_fallback_span += 1
            if A_c == 0:
                n_zero_causal += 1

            feasible_frac_per_win.append(F_c / B)
            feasible_span_frac_per_win.append(F_c_span / B)
            fallback_frac_per_win.append(fallback / B)
            fallback_tokens_per_win.append(fallback)

            # Reference expectations:
            # M1: uniform across all E eligible tokens
            m1_c = B * (A_c / E) if E > 0 else 0.0
            m1_ev = B * (A_ev / E) if E > 0 else 0.0
            sum_m1_causal += m1_c
            sum_m1_event += m1_ev
            m1_causal_frac_per_win.append(m1_c / B)

            # M2 unconstrained: up to B tokens uniformly from all A_ev event tokens
            if A_ev <= B:
                n_win_A_ev_le_B += 1
            else:
                n_win_A_ev_gt_B += 1
            m2_ev = min(B, A_ev)
            m2_c = m2_ev * (A_c / A_ev) if A_ev > 0 else 0.0
            sum_m2_unconstrained_event += m2_ev
            sum_m2_unconstrained_causal += m2_c
            m2_unconstrained_causal_frac_per_win.append(m2_c / B)

            # M2 matched event cap: event masking capped at R_c (same alpha*B cap)
            m2_cap_ev = min(R_c, A_ev)
            m2_cap_c = m2_cap_ev * (A_c / A_ev) if A_ev > 0 else 0.0
            sum_m2_capped_event += m2_cap_ev
            sum_m2_capped_causal += m2_cap_c
            m2_capped_causal_frac_per_win.append(m2_cap_c / B)

        results.append(
            {
                "max_length": max_length,
                "overlap_fraction": overlap_fraction,
                "mlm_rate": mlm_rate,
                "causal_allocation_target": alpha,
                "rounding_convention": "round_half_up",
                "num_windows": n_windows,
                "num_active_windows_B_gt_0": n_active,
                "total_eligible_tokens": sum_E,
                "total_mlm_budget_tokens": sum_B,
                "total_available_event_tokens": sum_A_ev,
                "total_available_causal_tokens": sum_A_c,
                "total_available_other_event_tokens": sum_A_o,
                "total_requested_causal_tokens": sum_R_c,
                # Capacity sufficiency and fallback rates (unweighted across active windows)
                "frac_windows_sufficient_causal_token": (
                    n_sufficient / n_active if n_active else 0.0
                ),
                "frac_windows_sufficient_causal_span": (
                    n_sufficient_span / n_active if n_active else 0.0
                ),
                "frac_windows_requiring_fallback_token": (
                    n_requires_fallback / n_active if n_active else 0.0
                ),
                "frac_windows_requiring_fallback_span": (
                    n_requires_fallback_span / n_active if n_active else 0.0
                ),
                "frac_windows_zero_causal": n_zero_causal / n_active if n_active else 0.0,
                # Unweighted per-window means & medians
                "unweighted_mean_feasible_causal_frac": (
                    float(np.mean(feasible_frac_per_win)) if feasible_frac_per_win else 0.0
                ),
                "unweighted_median_feasible_causal_frac": (
                    float(np.median(feasible_frac_per_win)) if feasible_frac_per_win else 0.0
                ),
                "unweighted_mean_feasible_causal_span_frac": (
                    float(np.mean(feasible_span_frac_per_win))
                    if feasible_span_frac_per_win
                    else 0.0
                ),
                "unweighted_mean_fallback_frac_of_B": (
                    float(np.mean(fallback_frac_per_win)) if fallback_frac_per_win else 0.0
                ),
                "unweighted_mean_fallback_tokens": (
                    float(np.mean(fallback_tokens_per_win)) if fallback_tokens_per_win else 0.0
                ),
                # Token-count-weighted (MLM-budget-weighted) statistics
                "weighted_feasible_causal_frac_of_B": sum_F_c / sum_B if sum_B else 0.0,
                "weighted_feasible_causal_span_frac_of_B": (
                    sum_F_c_span / sum_B if sum_B else 0.0
                ),
                "weighted_causal_target_fulfillment_token": (
                    sum_F_c / sum_R_c if sum_R_c else 0.0
                ),
                "weighted_causal_target_fulfillment_span": (
                    sum_F_c_span / sum_R_c if sum_R_c else 0.0
                ),
                "weighted_fallback_frac_of_B": sum_fallback / sum_B if sum_B else 0.0,
                "weighted_fallback_span_frac_of_B": sum_fallback_span / sum_B if sum_B else 0.0,
                "weighted_fallback_absorbed_by_other_events_frac": (
                    sum_fallback_to_other_ev / sum_fallback if sum_fallback else 0.0
                ),
                "weighted_fallback_to_random_frac": (
                    sum_fallback_to_random / sum_fallback if sum_fallback else 0.0
                ),
                "weighted_other_event_fill_frac_of_B": (
                    sum_F_o_unconstrained / sum_B if sum_B else 0.0
                ),
                "weighted_random_fill_frac_of_B": (
                    sum_F_rand_unconstrained / sum_B if sum_B else 0.0
                ),
                # Reference baselines & M2 vs M3 contrast diagnostics
                "frac_windows_all_events_fit_in_B": (
                    n_win_A_ev_le_B / n_active if n_active else 0.0
                ),
                "frac_windows_events_exceed_B": n_win_A_ev_gt_B / n_active if n_active else 0.0,
                "weighted_m1_expected_causal_frac_of_B": sum_m1_causal / sum_B if sum_B else 0.0,
                "weighted_m1_expected_event_frac_of_B": sum_m1_event / sum_B if sum_B else 0.0,
                "weighted_m2_unconstrained_event_frac_of_B": (
                    sum_m2_unconstrained_event / sum_B if sum_B else 0.0
                ),
                "weighted_m2_unconstrained_causal_frac_of_B": (
                    sum_m2_unconstrained_causal / sum_B if sum_B else 0.0
                ),
                "weighted_m2_capped_event_frac_of_B": (
                    sum_m2_capped_event / sum_B if sum_B else 0.0
                ),
                "weighted_m2_capped_causal_frac_of_B": (
                    sum_m2_capped_causal / sum_B if sum_B else 0.0
                ),
                "unweighted_m1_expected_causal_frac_of_B": (
                    float(np.mean(m1_causal_frac_per_win)) if m1_causal_frac_per_win else 0.0
                ),
                "unweighted_m2_unconstrained_causal_frac_of_B": (
                    float(np.mean(m2_unconstrained_causal_frac_per_win))
                    if m2_unconstrained_causal_frac_per_win
                    else 0.0
                ),
                "unweighted_m2_capped_causal_frac_of_B": (
                    float(np.mean(m2_capped_causal_frac_per_win))
                    if m2_capped_causal_frac_per_win
                    else 0.0
                ),
                # Distributions for plotting & detailed tables
                "distributions": {
                    "feasible_causal_frac_per_window": summarize_distribution(
                        feasible_frac_per_win
                    ),
                    "feasible_causal_span_frac_per_window": summarize_distribution(
                        feasible_span_frac_per_win
                    ),
                    "fallback_frac_per_window": summarize_distribution(fallback_frac_per_win),
                },
                "raw_feasible_frac_per_window": feasible_frac_per_win,
                "raw_feasible_span_frac_per_window": feasible_span_frac_per_win,
            }
        )
    return results


def compute_shuffled_control_analysis(
    tok_docs: Sequence[TokenizedDocument],
    tokenizer: PreTrainedTokenizerBase,
    window_configs: Sequence[Tuple[int, float]] = ((256, 0.0), (512, 0.0)),
    mlm_rate: float = 0.15,
    causal_allocation: float = 0.50,
    num_trials: int = 30,
    seed: int = 42,
) -> Dict:
    """Section 11 empirical feasibility investigation of document-level M4 shuffled controls.

    Compares:
      1. Event-level shuffling (preserves # causal events per doc, propagates to mentions).
      2. Mention-level shuffling (preserves # causal mentions per doc, ignores coreference).
    Quantifies degenerate docs, coreference/length confounds, label overlap (leakage),
    and realized window-level feasible causal capacity vs true M3.
    """
    n_docs = len(tok_docs)
    n_zero_causal = 0
    n_all_causal = 0
    n_non_degenerate = 0
    n_zero_events = 0

    expected_event_overlap_per_doc: List[float] = []
    expected_event_overlap_nondeg: List[float] = []

    true_total_causal_events = 0
    true_total_causal_mentions = 0
    true_total_causal_subwords = 0

    causal_mentions_per_event: List[int] = []
    noncausal_mentions_per_event: List[int] = []
    causal_subwords_per_mention: List[int] = []
    noncausal_subwords_per_mention: List[int] = []

    # Precompute lightweight per-doc structures for fast Monte Carlo simulation
    doc_event_records = []
    for td in tok_docs:
        doc = td.doc
        ev_list = list(doc.events.values())
        n_ev = len(ev_list)
        k_ev = sum(1 for e in ev_list if e.is_causal_participant)
        if n_ev == 0:
            n_zero_events += 1
        elif k_ev == 0:
            n_zero_causal += 1
        elif k_ev == n_ev:
            n_all_causal += 1
        else:
            n_non_degenerate += 1
            expected_event_overlap_nondeg.append(k_ev / n_ev)
        if n_ev > 0:
            expected_event_overlap_per_doc.append(k_ev / n_ev)

        ev_to_sub_len: Dict[str, int] = {}
        ev_to_mention_cnt: Dict[str, int] = {}
        am_by_ev: Dict[str, List] = defaultdict(list)
        for am in td.aligned_mentions:
            am_by_ev[am.mention.event_id].append(am)
            slen = am.num_subwords
            if am.mention.is_causal_participant:
                causal_subwords_per_mention.append(slen)
            else:
                noncausal_subwords_per_mention.append(slen)

        for e in ev_list:
            ams = am_by_ev.get(e.event_id, [])
            ev_sub_set = set()
            for am in ams:
                ev_sub_set.update(range(am.subword_span[0], am.subword_span[1]))
            ev_to_sub_len[e.event_id] = len(ev_sub_set)
            ev_to_mention_cnt[e.event_id] = len(ams)
            if e.is_causal_participant:
                causal_mentions_per_event.append(len(ams))
            else:
                noncausal_mentions_per_event.append(len(ams))

        true_total_causal_events += k_ev
        true_total_causal_mentions += sum(1 for am in td.aligned_mentions if am.mention.is_causal_participant)
        true_total_causal_subwords += len(td.causal_event_subwords)

        doc_event_records.append(
            {
                "doc_id": doc.doc_id,
                "event_ids": [e.event_id for e in ev_list],
                "true_causal_eids": {e.event_id for e in ev_list if e.is_causal_participant},
                "k_ev": k_ev,
                "ev_to_mention_cnt": ev_to_mention_cnt,
                "ev_to_sub_len": ev_to_sub_len,
                "mention_ids": [am.mention.mention_id for am in td.aligned_mentions],
                "true_causal_mids": {
                    am.mention.mention_id for am in td.aligned_mentions if am.mention.is_causal_participant
                },
                "k_m": sum(1 for am in td.aligned_mentions if am.mention.is_causal_participant),
                "mid_to_sub_len": {am.mention.mention_id: am.num_subwords for am in td.aligned_mentions},
            }
        )

    # Monte Carlo simulation at document level (event-level vs mention-level shuffle)
    rng = random.Random(seed)
    ev_shuf_mentions_totals: List[int] = []
    ev_shuf_subwords_totals: List[int] = []
    ev_shuf_event_overlap_fracs: List[float] = []
    ev_shuf_mention_overlap_fracs: List[float] = []

    m_shuf_subwords_totals: List[int] = []
    m_shuf_mention_overlap_fracs: List[float] = []

    # Also store first trial's shuffled label sets to evaluate window-level capacity
    trial_ev_shuf_sets: List[Dict[str, Set[str]]] = []
    trial_m_shuf_sets: List[Dict[str, Set[str]]] = []

    for t in range(num_trials):
        tot_ev_m = 0
        tot_ev_sub = 0
        ev_ov_cnt = 0
        ev_m_ov_cnt = 0

        tot_m_sub = 0
        m_ov_cnt = 0

        ev_map_t: Dict[str, Set[str]] = {}
        m_map_t: Dict[str, Set[str]] = {}

        for rec in doc_event_records:
            k_ev = rec["k_ev"]
            if k_ev > 0:
                chosen_eids = set(rng.sample(rec["event_ids"], k_ev))
            else:
                chosen_eids = set()
            ev_map_t[rec["doc_id"]] = chosen_eids
            ev_ov_cnt += len(chosen_eids & rec["true_causal_eids"])
            for eid in chosen_eids:
                tot_ev_m += rec["ev_to_mention_cnt"][eid]
                tot_ev_sub += rec["ev_to_sub_len"][eid]
                if eid in rec["true_causal_eids"]:
                    ev_m_ov_cnt += rec["ev_to_mention_cnt"][eid]

            k_m = rec["k_m"]
            if k_m > 0:
                chosen_mids = set(rng.sample(rec["mention_ids"], k_m))
            else:
                chosen_mids = set()
            m_map_t[rec["doc_id"]] = chosen_mids
            m_ov_cnt += len(chosen_mids & rec["true_causal_mids"])
            for mid in chosen_mids:
                tot_m_sub += rec["mid_to_sub_len"][mid]

        ev_shuf_mentions_totals.append(tot_ev_m)
        ev_shuf_subwords_totals.append(tot_ev_sub)
        ev_shuf_event_overlap_fracs.append(
            ev_ov_cnt / true_total_causal_events if true_total_causal_events else 0.0
        )
        ev_shuf_mention_overlap_fracs.append(
            ev_m_ov_cnt / tot_ev_m if tot_ev_m else 0.0
        )

        m_shuf_subwords_totals.append(tot_m_sub)
        m_shuf_mention_overlap_fracs.append(
            m_ov_cnt / true_total_causal_mentions if true_total_causal_mentions else 0.0
        )

        if t < 10:
            trial_ev_shuf_sets.append(ev_map_t)
            trial_m_shuf_sets.append(m_map_t)

    # Evaluate window-level feasible causal capacity under M3 vs M4-event vs M4-mention (10 trials)
    window_comparisons: List[Dict] = []
    for max_len, ov in window_configs:
        windows, _ = build_corpus_windows(tok_docs, tokenizer, max_length=max_len, overlap_fraction=ov)
        sum_B = 0
        sum_F_m3 = 0
        for w in windows:
            E = len(w.eligible_positions)
            B = min(E, round_half_up(mlm_rate * E))
            R_c = min(B, round_half_up(causal_allocation * B))
            sum_B += B
            sum_F_m3 += min(R_c, len(w.causal_event_positions))
        m3_weighted_frac = sum_F_m3 / sum_B if sum_B else 0.0

        ev_trial_fracs: List[float] = []
        m_trial_fracs: List[float] = []
        for t in range(len(trial_ev_shuf_sets)):
            ev_map_t = trial_ev_shuf_sets[t]
            m_map_t = trial_m_shuf_sets[t]
            sum_F_ev = 0
            sum_F_m = 0
            for w in windows:
                E = len(w.eligible_positions)
                B = min(E, round_half_up(mlm_rate * E))
                R_c = min(B, round_half_up(causal_allocation * B))
                chosen_eids = ev_map_t[w.doc_id]
                chosen_mids = m_map_t[w.doc_id]
                pos_ev: Set[int] = set()
                pos_m: Set[int] = set()
                for wm in w.complete_mentions:
                    s, e = wm.window_subword_span
                    if wm.event_id in chosen_eids:
                        pos_ev.update(range(s, e))
                    if wm.mention_id in chosen_mids:
                        pos_m.update(range(s, e))
                sum_F_ev += min(R_c, len(pos_ev))
                sum_F_m += min(R_c, len(pos_m))
            ev_trial_fracs.append(sum_F_ev / sum_B if sum_B else 0.0)
            m_trial_fracs.append(sum_F_m / sum_B if sum_B else 0.0)

        window_comparisons.append(
            {
                "max_length": max_len,
                "overlap_fraction": ov,
                "causal_allocation_target": causal_allocation,
                "m3_weighted_feasible_causal_frac": m3_weighted_frac,
                "m4_event_shuffle_mean_frac": float(np.mean(ev_trial_fracs)),
                "m4_event_shuffle_std_frac": float(np.std(ev_trial_fracs)),
                "m4_event_shuffle_rel_diff_pct": (
                    100.0 * (float(np.mean(ev_trial_fracs)) - m3_weighted_frac) / m3_weighted_frac
                    if m3_weighted_frac
                    else 0.0
                ),
                "m4_mention_shuffle_mean_frac": float(np.mean(m_trial_fracs)),
                "m4_mention_shuffle_std_frac": float(np.std(m_trial_fracs)),
                "m4_mention_shuffle_rel_diff_pct": (
                    100.0 * (float(np.mean(m_trial_fracs)) - m3_weighted_frac) / m3_weighted_frac
                    if m3_weighted_frac
                    else 0.0
                ),
            }
        )

    return {
        "document_degeneracy": {
            "num_docs": n_docs,
            "docs_zero_events": n_zero_events,
            "docs_zero_causal_events": n_zero_causal,
            "docs_zero_causal_frac": n_zero_causal / n_docs if n_docs else 0.0,
            "docs_all_events_causal": n_all_causal,
            "docs_all_events_causal_frac": n_all_causal / n_docs if n_docs else 0.0,
            "docs_degenerate_total": n_zero_events + n_zero_causal + n_all_causal,
            "docs_degenerate_frac": (
                (n_zero_events + n_zero_causal + n_all_causal) / n_docs if n_docs else 0.0
            ),
            "docs_non_degenerate": n_non_degenerate,
            "docs_non_degenerate_frac": n_non_degenerate / n_docs if n_docs else 0.0,
            "mean_expected_event_overlap_all_docs": (
                float(np.mean(expected_event_overlap_per_doc))
                if expected_event_overlap_per_doc
                else 0.0
            ),
            "mean_expected_event_overlap_nondeg_docs": (
                float(np.mean(expected_event_overlap_nondeg))
                if expected_event_overlap_nondeg
                else 0.0
            ),
        },
        "confound_diagnostics": {
            "mean_mentions_per_causal_event": float(np.mean(causal_mentions_per_event)),
            "mean_mentions_per_noncausal_event": float(np.mean(noncausal_mentions_per_event)),
            "mean_subwords_per_causal_mention": float(np.mean(causal_subwords_per_mention)),
            "mean_subwords_per_noncausal_mention": float(np.mean(noncausal_subwords_per_mention)),
            "true_total_causal_events": true_total_causal_events,
            "true_total_causal_mentions": true_total_causal_mentions,
            "true_total_causal_subwords": true_total_causal_subwords,
        },
        "monte_carlo_summary": {
            "num_trials": num_trials,
            "seed": seed,
            "event_level_shuffle": {
                "preserves": "causal_event_count_per_doc",
                "mean_causal_mentions": float(np.mean(ev_shuf_mentions_totals)),
                "std_causal_mentions": float(np.std(ev_shuf_mentions_totals)),
                "mention_count_rel_diff_vs_m3_pct": (
                    100.0
                    * (float(np.mean(ev_shuf_mentions_totals)) - true_total_causal_mentions)
                    / true_total_causal_mentions
                ),
                "mean_causal_subwords": float(np.mean(ev_shuf_subwords_totals)),
                "std_causal_subwords": float(np.std(ev_shuf_subwords_totals)),
                "subword_count_rel_diff_vs_m3_pct": (
                    100.0
                    * (float(np.mean(ev_shuf_subwords_totals)) - true_total_causal_subwords)
                    / true_total_causal_subwords
                ),
                "mean_true_causal_event_overlap_frac": float(
                    np.mean(ev_shuf_event_overlap_fracs)
                ),
                "mean_true_causal_mention_overlap_frac": float(
                    np.mean(ev_shuf_mention_overlap_fracs)
                ),
            },
            "mention_level_shuffle": {
                "preserves": "causal_mention_count_per_doc",
                "mean_causal_mentions": float(true_total_causal_mentions),
                "std_causal_mentions": 0.0,
                "mention_count_rel_diff_vs_m3_pct": 0.0,
                "mean_causal_subwords": float(np.mean(m_shuf_subwords_totals)),
                "std_causal_subwords": float(np.std(m_shuf_subwords_totals)),
                "subword_count_rel_diff_vs_m3_pct": (
                    100.0
                    * (float(np.mean(m_shuf_subwords_totals)) - true_total_causal_subwords)
                    / true_total_causal_subwords
                ),
                "mean_true_causal_mention_overlap_frac": float(
                    np.mean(m_shuf_mention_overlap_fracs)
                ),
            },
        },
        "window_capacity_comparisons": window_comparisons,
    }
