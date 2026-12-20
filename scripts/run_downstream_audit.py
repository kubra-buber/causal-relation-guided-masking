#!/usr/bin/env python3
"""Stage 3 Step B: Empirical downstream dataset, coverage, imbalance, and collator audit.

Operates strictly on ``train`` and ``internal_dev`` partitions (never ``held_out_eval``).
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
import tracemalloc
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.coverage import summarize_distribution
from src.dataset import load_parsed_documents
from src.downstream_collator import (
    DownstreamCausalityCollator,
    estimate_pair_representation_memory_mb,
)
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    build_downstream_split,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.stage3_plotting import (
    extract_real_downstream_examples,
    plot_stage3_fig1_class_imbalance,
    plot_stage3_fig2_distances,
    plot_stage3_fig3_cause_vs_precondition,
    plot_stage3_fig4_mention_vs_event_coverage,
)
from src.tokenization import load_distilroberta_tokenizer


def _audit_split(
    split_name: str,
    window_records: List,
    gold_pairs: List,
) -> Dict:
    """Compute comprehensive Section 8 downstream statistics for train or internal_dev."""
    doc_ids = {w.doc_id for w in window_records}
    n_docs = len(doc_ids)
    n_windows = len(window_records)

    n_mentions = sum(len(w.mentions) for w in window_records)
    unique_events: Set[Tuple[str, str]] = set()
    unique_event_pairs_cand: Set[Tuple[str, str, str]] = set()
    unique_event_pairs_pos_cand: Set[Tuple[str, str, str]] = set()
    unique_event_pairs_neg_cand: Set[Tuple[str, str, str]] = set()

    mp_total = 0
    mp_pos = 0
    mp_neg = 0
    mp_cause_only = 0
    mp_precond_only = 0
    mp_dual = 0

    pos_abs_tok_dist: List[int] = []
    neg_abs_tok_dist: List[int] = []
    pos_abs_sent_dist: List[int] = []
    neg_abs_sent_dist: List[int] = []
    pos_within_sent_mp = 0
    pos_cross_sent_mp = 0

    pos_fwd = 0
    neg_fwd = 0
    pos_cause_fwd = 0
    pos_cause_tot = 0
    pos_pre_fwd = 0
    pos_pre_tot = 0

    pairs_per_win: List[int] = []
    pos_pairs_per_win: List[int] = []
    mentions_per_win: List[int] = []
    wins_no_pairs = 0
    wins_no_pos_pairs = 0

    pairs_per_doc: Counter = Counter()
    pos_pairs_per_doc: Counter = Counter()
    mp_per_event_pair_pos: Counter = Counter()

    for w in window_records:
        mentions_per_win.append(len(w.mentions))
        for m in w.mentions:
            unique_events.add((w.doc_id, m.event_id))

        n_p = len(w.pairs)
        pairs_per_win.append(n_p)
        pairs_per_doc[w.doc_id] += n_p
        if n_p == 0:
            wins_no_pairs += 1

        w_pos = 0
        for p in w.pairs:
            mp_total += 1
            ep_key = (w.doc_id, p.src_event_id, p.tgt_event_id)
            unique_event_pairs_cand.add(ep_key)

            if p.label == 1:
                mp_pos += 1
                w_pos += 1
                pos_pairs_per_doc[w.doc_id] += 1
                unique_event_pairs_pos_cand.add(ep_key)
                mp_per_event_pair_pos[ep_key] += 1
                pos_abs_tok_dist.append(p.abs_token_distance)
                pos_abs_sent_dist.append(p.abs_sentence_distance)
                if p.abs_sentence_distance == 0:
                    pos_within_sent_mp += 1
                else:
                    pos_cross_sent_mp += 1
                if p.is_forward:
                    pos_fwd += 1
                rset = set(p.relation_types)
                if rset == {"CAUSE"}:
                    mp_cause_only += 1
                elif rset == {"PRECONDITION"}:
                    mp_precond_only += 1
                elif len(rset) > 1:
                    mp_dual += 1
                if "CAUSE" in rset:
                    pos_cause_tot += 1
                    if p.is_forward:
                        pos_cause_fwd += 1
                if "PRECONDITION" in rset:
                    pos_pre_tot += 1
                    if p.is_forward:
                        pos_pre_fwd += 1
            else:
                mp_neg += 1
                unique_event_pairs_neg_cand.add(ep_key)
                neg_abs_tok_dist.append(p.abs_token_distance)
                neg_abs_sent_dist.append(p.abs_sentence_distance)
                if p.is_forward:
                    neg_fwd += 1

        pos_pairs_per_win.append(w_pos)
        if w_pos == 0:
            wins_no_pos_pairs += 1

    # Gold event-level pair statistics & coverage
    tot_gold = len(gold_pairs)
    reach_gold = sum(1 for gp in gold_pairs if gp.is_reachable)
    unreach_gold = tot_gold - reach_gold
    reason_counts = Counter(gp.unreachable_reason for gp in gold_pairs)

    gold_cause_only = sum(1 for gp in gold_pairs if set(gp.relation_types) == {"CAUSE"})
    gold_pre_only = sum(1 for gp in gold_pairs if set(gp.relation_types) == {"PRECONDITION"})
    gold_dual = sum(1 for gp in gold_pairs if len(set(gp.relation_types)) > 1)

    gold_within = [gp for gp in gold_pairs if gp.is_within_sentence]
    gold_cross = [gp for gp in gold_pairs if not gp.is_within_sentence]
    gold_cause = [gp for gp in gold_pairs if "CAUSE" in gp.relation_types]
    gold_pre = [gp for gp in gold_pairs if "PRECONDITION" in gp.relation_types]
    gold_single_m = [gp for gp in gold_pairs if not gp.is_multi_mention_pair]
    gold_multi_m = [gp for gp in gold_pairs if gp.is_multi_mention_pair]

    def _cov(sub: List) -> float:
        return sum(1 for g in sub if g.is_reachable) / len(sub) if sub else 0.0

    # Ensure unique_event_pairs_pos_cand matches reach_gold exactly!
    assert len(unique_event_pairs_pos_cand) == reach_gold

    ev_cand_total = len(unique_event_pairs_cand)
    ev_cand_pos = len(unique_event_pairs_pos_cand)
    ev_cand_neg = len(unique_event_pairs_neg_cand)
    assert ev_cand_pos + ev_cand_neg == ev_cand_total

    # Coreference repetition & concentration diagnostics
    rep_counts = list(mp_per_event_pair_pos.values())
    repeated_event_pairs = sum(1 for c in rep_counts if c > 1)

    doc_pair_vals = sorted([pairs_per_doc[d] for d in doc_ids], reverse=True)
    doc_pos_vals = sorted([pos_pairs_per_doc[d] for d in doc_ids], reverse=True)

    def _top_share(sorted_desc: List[int], frac: float) -> float:
        tot = sum(sorted_desc)
        if tot == 0 or not sorted_desc:
            return 0.0
        k = max(1, int(round(len(sorted_desc) * frac)))
        return sum(sorted_desc[:k]) / tot

    # Negative-sampling diagnostic reference sizes (train only useful, computed cleanly for both)
    neg_sampling_ref = {}
    for ratio in (5, 10):
        sampled_negs = min(mp_neg, mp_pos * ratio)
        neg_sampling_ref[f"ratio_1_to_{ratio}"] = {
            "positives": mp_pos,
            "sampled_negatives": sampled_negs,
            "total_pairs": mp_pos + sampled_negs,
            "retention_frac_of_all_pairs": (mp_pos + sampled_negs) / mp_total if mp_total else 0.0,
            "positive_prevalence": mp_pos / (mp_pos + sampled_negs) if (mp_pos + sampled_negs) else 0.0,
        }

    return {
        "split": split_name,
        "num_documents": n_docs,
        "num_windows": n_windows,
        "num_eligible_mentions": n_mentions,
        "num_unique_events_in_windows": len(unique_events),
        # Mention-level pair counts
        "mention_pair_total": mp_total,
        "mention_pair_positives": mp_pos,
        "mention_pair_negatives": mp_neg,
        "mention_pair_positive_prevalence": mp_pos / mp_total if mp_total else 0.0,
        "mention_pair_neg_to_pos_ratio": mp_neg / mp_pos if mp_pos else 0.0,
        "recommended_bce_pos_weight": mp_neg / mp_pos if mp_pos else 1.0,
        "mention_pair_cause_only_count": mp_cause_only,
        "mention_pair_precondition_only_count": mp_precond_only,
        "mention_pair_dual_label_count": mp_dual,
        # Event-level pair counts
        "event_pair_candidates_total": ev_cand_total,
        "event_pair_candidates_positives": ev_cand_pos,
        "event_pair_candidates_negatives": ev_cand_neg,
        "event_pair_positive_prevalence": ev_cand_pos / ev_cand_total if ev_cand_total else 0.0,
        "event_pair_neg_to_pos_ratio": ev_cand_neg / ev_cand_pos if ev_cand_pos else 0.0,
        # Gold event-level coverage & recall ceiling
        "total_gold_event_pairs": tot_gold,
        "reachable_gold_event_pairs": reach_gold,
        "unreachable_gold_event_pairs": unreach_gold,
        "unreachable_reasons": dict(reason_counts),
        "candidate_coverage": reach_gold / tot_gold if tot_gold else 0.0,
        "end_to_end_recall_ceiling": reach_gold / tot_gold if tot_gold else 0.0,
        "gold_cause_only_count": gold_cause_only,
        "gold_precondition_only_count": gold_pre_only,
        "gold_dual_label_count": gold_dual,
        "gold_within_sentence_count": len(gold_within),
        "gold_cross_sentence_count": len(gold_cross),
        "gold_within_sentence_frac": len(gold_within) / tot_gold if tot_gold else 0.0,
        "gold_cross_sentence_frac": len(gold_cross) / tot_gold if tot_gold else 0.0,
        "coverage_cause": _cov(gold_cause),
        "coverage_precondition": _cov(gold_pre),
        "coverage_within_sentence": _cov(gold_within),
        "coverage_cross_sentence": _cov(gold_cross),
        "coverage_single_mention_pairs": _cov(gold_single_m),
        "coverage_multi_mention_pairs": _cov(gold_multi_m),
        # Mention-level directional & distance breakdown
        "mention_pos_within_sentence_frac": pos_within_sent_mp / mp_pos if mp_pos else 0.0,
        "mention_pos_cross_sentence_frac": pos_cross_sent_mp / mp_pos if mp_pos else 0.0,
        "pos_forward_frac": pos_fwd / mp_pos if mp_pos else 0.0,
        "neg_forward_frac": neg_fwd / mp_neg if mp_neg else 0.0,
        "pos_cause_forward_frac": pos_cause_fwd / pos_cause_tot if pos_cause_tot else 0.0,
        "pos_precond_forward_frac": pos_pre_fwd / pos_pre_tot if pos_pre_tot else 0.0,
        # Window emptiness & density
        "windows_without_eligible_pairs": wins_no_pairs,
        "windows_without_eligible_pairs_frac": wins_no_pairs / n_windows if n_windows else 0.0,
        "windows_without_positive_pairs": wins_no_pos_pairs,
        "windows_without_positive_pairs_frac": wins_no_pos_pairs / n_windows if n_windows else 0.0,
        # Coreference repetition & concentration
        "coref_mention_expansion_factor": mp_pos / reach_gold if reach_gold else 0.0,
        "reachable_event_pairs_with_multiple_mention_pairs": repeated_event_pairs,
        "reachable_event_pairs_with_multiple_mention_pairs_frac": (
            repeated_event_pairs / reach_gold if reach_gold else 0.0
        ),
        "max_mention_pairs_for_single_event_pair": max(rep_counts) if rep_counts else 0,
        "top_5pct_docs_share_of_all_pairs": _top_share(doc_pair_vals, 0.05),
        "top_10pct_docs_share_of_all_pairs": _top_share(doc_pair_vals, 0.10),
        "top_5pct_docs_share_of_pos_pairs": _top_share(doc_pos_vals, 0.05),
        "top_10pct_docs_share_of_pos_pairs": _top_share(doc_pos_vals, 0.10),
        # Distributions
        "distributions": {
            "mentions_per_window": summarize_distribution(mentions_per_win),
            "pairs_per_window": summarize_distribution(pairs_per_win),
            "pos_pairs_per_window": summarize_distribution(pos_pairs_per_win),
            "pos_abs_token_distance": summarize_distribution(pos_abs_tok_dist),
            "neg_abs_token_distance": summarize_distribution(neg_abs_tok_dist),
            "pos_abs_sentence_distance": summarize_distribution(pos_abs_sent_dist),
            "neg_abs_sentence_distance": summarize_distribution(neg_abs_sent_dist),
            "mention_pairs_per_reachable_gold_event_pair": summarize_distribution(rep_counts),
        },
        "negative_sampling_diagnostic": neg_sampling_ref,
        "raw_arrays": {
            "pairs_per_window": pairs_per_win,
            "pos_abs_token_dist": pos_abs_tok_dist,
            "neg_abs_token_dist": neg_abs_tok_dist,
            "pos_abs_sent_dist": pos_abs_sent_dist,
            "neg_abs_sent_dist": neg_abs_sent_dist,
        },
    }


def _benchmark_downstream_collator(
    windows_path: Path,
    labels_path: Path,
    pad_token_id: int,
    batch_sizes: List[int],
    hidden_size: int = 768,
) -> Dict:
    """Measure JSONL load time, collator CPU throughput, and pair-head tensor memory estimates."""
    t_load0 = time.perf_counter()
    items = load_downstream_jsonl_items(windows_path, labels_path)
    load_sec = round(time.perf_counter() - t_load0, 3)

    ds = DownstreamCausalityDataset(items, include_labels=True)
    bench: Dict[str, Dict] = {}

    for bs in batch_sizes:
        collator = DownstreamCausalityCollator(
            pad_token_id=pad_token_id,
            include_labels=True,
            record_metadata=True,
            return_metadata=False,
        )
        loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collator)

        tracemalloc.start()
        t0 = time.perf_counter()
        valid_pairs_per_batch: List[int] = []
        padded_pairs_per_batch: List[int] = []
        n_batches = 0
        for batch in loader:
            n_batches += 1
            valid_pairs_per_batch.append(int(batch["pair_mask"].sum().item()))
            padded_pairs_per_batch.append(int(batch["pair_mask"].numel()))
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        max_valid = max(valid_pairs_per_batch)
        max_padded = max(padded_pairs_per_batch)
        p95_padded = int(np.percentile(padded_pairs_per_batch, 95))

        bench[f"batch_size_{bs}"] = {
            "batch_size": bs,
            "num_windows": len(ds),
            "num_batches": n_batches,
            "elapsed_seconds": round(elapsed, 4),
            "windows_per_second": round(len(ds) / elapsed, 1) if elapsed > 0 else 0.0,
            "batches_per_second": round(n_batches / elapsed, 1) if elapsed > 0 else 0.0,
            "peak_traced_cpu_mb": round(peak_bytes / (1024 * 1024), 3),
            "valid_pairs_per_batch_mean": round(float(np.mean(valid_pairs_per_batch)), 1),
            "valid_pairs_per_batch_p95": round(float(np.percentile(valid_pairs_per_batch, 95)), 1),
            "valid_pairs_per_batch_max": int(max_valid),
            "padded_pairs_per_batch_mean": round(float(np.mean(padded_pairs_per_batch)), 1),
            "padded_pairs_per_batch_p95": int(p95_padded),
            "padded_pairs_per_batch_max": int(max_padded),
            "pair_head_mem_peak_fp32_unpacked": estimate_pair_representation_memory_mb(
                max_padded, hidden_size=hidden_size, dtype_bytes=4
            ),
            "pair_head_mem_peak_fp16_unpacked": estimate_pair_representation_memory_mb(
                max_padded, hidden_size=hidden_size, dtype_bytes=2
            ),
            "pair_head_mem_peak_fp16_valid_only": estimate_pair_representation_memory_mb(
                max_valid, hidden_size=hidden_size, dtype_bytes=2
            ),
        }

    return {
        "train_jsonl_load_seconds": load_sec,
        "by_batch_size": bench,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 empirical downstream dataset audit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage3.yaml",
        help="Path to Stage 3 YAML config.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    downstream_dir = REPO_ROOT / cfg["downstream"]["processed_dir"]
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    figures_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = downstream_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing. Run scripts/prepare_downstream_data.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    model_name = cfg["tokenizer"]["model_name"]
    tokenizer = load_distilroberta_tokenizer(
        model_name=model_name, add_prefix_space=bool(cfg["tokenizer"]["add_prefix_space"])
    )
    max_len = int(cfg["windowing"]["max_length"])
    overlap = float(cfg["windowing"]["overlap_fraction"])
    causal_types = tuple(cfg["downstream"]["causal_relation_types"])

    # Audit ONLY train and internal_dev (NEVER held_out_eval!)
    split_stats: Dict[str, Dict] = {}
    train_win_recs = None
    train_gold_pairs = None
    train_docs = None

    for split_name, key in (("train", "train_parsed_jsonl"), ("internal_dev", "internal_dev_parsed_jsonl")):
        docs = load_parsed_documents(REPO_ROOT / cfg["inputs"][key])
        win_recs, gold_pairs = build_downstream_split(
            docs, tokenizer, model_name=model_name, max_length=max_len, overlap_fraction=overlap, causal_relation_types=causal_types
        )
        split_stats[split_name] = _audit_split(split_name, win_recs, gold_pairs)
        if split_name == "train":
            train_win_recs = win_recs
            train_gold_pairs = gold_pairs
            train_docs = docs
        st = split_stats[split_name]
        print(
            f"[downstream_audit] {split_name}: docs={st['num_documents']}, wins={st['num_windows']}, "
            f"mp_total={st['mention_pair_total']:,} (pos={st['mention_pair_positives']:,}, prev={st['mention_pair_positive_prevalence']*100:.2f}%, ratio={st['mention_pair_neg_to_pos_ratio']:.1f}:1), "
            f"gold_ev={st['total_gold_event_pairs']:,} (reach={st['reachable_gold_event_pairs']:,}, cov={st['candidate_coverage']*100:.2f}%)"
        )

    # Save pair_statistics.csv and candidate_coverage.csv
    pair_rows = []
    cov_rows = []
    for sp in ("train", "internal_dev"):
        st = split_stats[sp]
        pair_rows.append(
            {
                "split": sp,
                "num_documents": st["num_documents"],
                "num_windows": st["num_windows"],
                "num_eligible_mentions": st["num_eligible_mentions"],
                "num_unique_events_in_windows": st["num_unique_events_in_windows"],
                "mention_pair_total": st["mention_pair_total"],
                "mention_pair_positives": st["mention_pair_positives"],
                "mention_pair_negatives": st["mention_pair_negatives"],
                "mention_pair_positive_prevalence": st["mention_pair_positive_prevalence"],
                "mention_pair_neg_to_pos_ratio": st["mention_pair_neg_to_pos_ratio"],
                "recommended_bce_pos_weight": st["recommended_bce_pos_weight"],
                "event_pair_candidates_total": st["event_pair_candidates_total"],
                "event_pair_candidates_positives": st["event_pair_candidates_positives"],
                "event_pair_candidates_negatives": st["event_pair_candidates_negatives"],
                "event_pair_positive_prevalence": st["event_pair_positive_prevalence"],
                "event_pair_neg_to_pos_ratio": st["event_pair_neg_to_pos_ratio"],
                "mention_pair_cause_only": st["mention_pair_cause_only_count"],
                "mention_pair_precondition_only": st["mention_pair_precondition_only_count"],
                "mention_pair_dual_label": st["mention_pair_dual_label_count"],
                "windows_without_eligible_pairs": st["windows_without_eligible_pairs"],
                "windows_without_positive_pairs": st["windows_without_positive_pairs"],
                "pairs_per_window_mean": st["distributions"]["pairs_per_window"]["mean"],
                "pairs_per_window_median": st["distributions"]["pairs_per_window"]["median"],
                "pairs_per_window_p95": st["distributions"]["pairs_per_window"]["p95"],
                "pairs_per_window_max": st["distributions"]["pairs_per_window"]["max"],
                "coref_mention_expansion_factor": st["coref_mention_expansion_factor"],
                "pos_forward_frac": st["pos_forward_frac"],
                "neg_forward_frac": st["neg_forward_frac"],
                "top_5pct_docs_share_of_all_pairs": st["top_5pct_docs_share_of_all_pairs"],
                "top_5pct_docs_share_of_pos_pairs": st["top_5pct_docs_share_of_pos_pairs"],
            }
        )
        cov_rows.append(
            {
                "split": sp,
                "total_gold_event_pairs": st["total_gold_event_pairs"],
                "reachable_gold_event_pairs": st["reachable_gold_event_pairs"],
                "unreachable_gold_event_pairs": st["unreachable_gold_event_pairs"],
                "candidate_coverage": st["candidate_coverage"],
                "end_to_end_recall_ceiling": st["end_to_end_recall_ceiling"],
                "gold_cause_only": st["gold_cause_only_count"],
                "gold_precondition_only": st["gold_precondition_only_count"],
                "gold_dual_label": st["gold_dual_label_count"],
                "coverage_cause": st["coverage_cause"],
                "coverage_precondition": st["coverage_precondition"],
                "gold_within_sentence_count": st["gold_within_sentence_count"],
                "gold_cross_sentence_count": st["gold_cross_sentence_count"],
                "coverage_within_sentence": st["coverage_within_sentence"],
                "coverage_cross_sentence": st["coverage_cross_sentence"],
                "coverage_single_mention_pairs": st["coverage_single_mention_pairs"],
                "coverage_multi_mention_pairs": st["coverage_multi_mention_pairs"],
                "unreachable_cross_window_split": st["unreachable_reasons"].get("cross_window_split", 0),
                "unreachable_endpoint_partial_only": st["unreachable_reasons"].get("endpoint_partial_only", 0),
                "unreachable_missing_mentions": st["unreachable_reasons"].get("missing_mentions", 0),
            }
        )

    pair_csv = report_dir / "pair_statistics.csv"
    cov_csv = report_dir / "candidate_coverage.csv"
    pd.DataFrame(pair_rows).to_csv(pair_csv, index=False)
    pd.DataFrame(cov_rows).to_csv(cov_csv, index=False)

    # Collator throughput & memory benchmark on train
    print("[downstream_audit] Benchmarking DownstreamCausalityDataset + Collator on CPU...")
    bench_cfg = cfg["downstream"]["collator_benchmark"]
    collator_bench = _benchmark_downstream_collator(
        windows_path=downstream_dir / "train_windows.jsonl",
        labels_path=downstream_dir / "train_labels.jsonl",
        pad_token_id=int(tokenizer.pad_token_id),
        batch_sizes=[int(b) for b in bench_cfg["batch_sizes"]],
        hidden_size=int(bench_cfg["hidden_size"]),
    )

    # Figures 1-4
    print(f"[downstream_audit] Generating Stage 3 figures 1-4 in {figures_dir}...")
    figures = {
        "fig1_class_imbalance": plot_stage3_fig1_class_imbalance(split_stats, figures_dir),
        "fig2_pair_distances": plot_stage3_fig2_distances(split_stats, figures_dir),
        "fig3_cause_vs_precondition": plot_stage3_fig3_cause_vs_precondition(split_stats, figures_dir),
        "fig4_mention_vs_event_coverage": plot_stage3_fig4_mention_vs_event_coverage(split_stats, figures_dir),
    }

    # Curated real downstream examples
    print("[downstream_audit] Extracting curated real MAVEN-ERE downstream examples...")
    examples = extract_real_downstream_examples(train_win_recs, train_gold_pairs, train_docs, tokenizer)
    examples_path = report_dir / "downstream_examples.json"
    examples_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")

    # Strip raw arrays before saving summary.json
    clean_stats = {
        sp: {k: v for k, v in st.items() if k != "raw_arrays"}
        for sp, st in split_stats.items()
    }

    total_elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 3,
        "manifest_protocol": manifest["protocol"],
        "split_structural_integrity": {
            sp: manifest["splits"][sp]["structural_integrity"]
            for sp in ("train", "internal_dev", "held_out_eval")
        },
        "dataset_storage_bytes": {
            sp: {fk: fv["size_bytes"] for fk, fv in manifest["splits"][sp]["files"].items()}
            for sp in ("train", "internal_dev", "held_out_eval")
        },
        "audit_splits": clean_stats,
        "collator_benchmark_cpu": collator_bench,
        "figures": figures,
        "downstream_examples_count": len(examples),
        "downstream_examples_categories": [ex["category"] for ex in examples],
    }
    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "total_elapsed_seconds": total_elapsed,
        "unresolved_errors": [],
        "outputs": {
            "pair_statistics_csv": str(pair_csv),
            "candidate_coverage_csv": str(cov_csv),
            "downstream_examples_json": str(examples_path),
            "summary_json": str(summary_path),
            "figures": figures,
        },
    }
    exec_log_path = report_dir / "execution_log.json"
    exec_log_path.write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"[downstream_audit] Completed in {total_elapsed}s -> {report_dir}")


if __name__ == "__main__":
    main()
