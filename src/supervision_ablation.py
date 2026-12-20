"""Document-level nested supervision subset construction and auditing for Stage 8A Experiment A.

Guarantees:
- Strictly document-level sampling from the frozen training partition (2,622 docs).
- Strict nesting for every draw: D_10 subseteq D_25 subseteq D_100.
- Independent of model predictions, internal_dev, and held_out_eval.
- Retains ALL eligible candidate windows and mention pairs within selected documents.
- Persists exact doc ID lists, SHA-256 hashes, and complete class/relation statistics.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

from src.dataset import ParsedDocument
from src.downstream_dataset import GoldEventPair
from src.downstream_trainer import CachedWindowMentions


def hash_doc_id_list(doc_ids: Sequence[str]) -> str:
    """Deterministic SHA-256 over sorted document IDs."""
    h = hashlib.sha256()
    for did in sorted(doc_ids):
        h.update((str(did) + "\n").encode("utf-8"))
    return h.hexdigest()


def filter_items_by_doc_ids(items: Sequence[Dict], doc_ids: Set[str]) -> List[Dict]:
    """Retain all window items belonging to ``doc_ids`` in original deterministic order."""
    return [item for item in items if item["doc_id"] in doc_ids]


def filter_cache_by_doc_ids(
    cache: Sequence[CachedWindowMentions], doc_ids: Set[str]
) -> List[CachedWindowMentions]:
    """Slice precomputed frozen mention cache strictly by document IDs."""
    return [c for c in cache if c.doc_id in doc_ids]


def compute_subset_statistics(
    subset_name: str,
    draw_id: int,
    draw_seed: int,
    target_fraction: float,
    selected_doc_ids: Sequence[str],
    all_train_docs_count: int,
    all_train_pairs_count: int,
    docs_by_id: Dict[str, ParsedDocument],
    items_by_doc: Dict[str, List[Dict]],
    gold_by_doc: Dict[str, List[GoldEventPair]],
) -> Dict[str, object]:
    """Compute exact document, window, mention-pair, prevalence, CAUSE/PRECONDITION, and coverage stats."""
    sorted_ids = sorted(selected_doc_ids)
    n_docs = len(sorted_ids)
    n_windows = 0
    n_pairs = 0
    n_pos_pairs = 0
    n_neg_pairs = 0
    n_gold_event_pairs = 0
    n_reach_gold_event_pairs = 0
    n_cause = 0
    n_precond = 0
    n_events = 0
    n_causal_events = 0

    for did in sorted_ids:
        doc = docs_by_id[did]
        n_events += len(doc.events)
        n_causal_events += sum(1 for ev in doc.events.values() if ev.is_causal_participant)
        for r in doc.causal_relations:
            if r.relation_type == "CAUSE":
                n_cause += 1
            elif r.relation_type == "PRECONDITION":
                n_precond += 1
        for item in items_by_doc.get(did, []):
            n_windows += 1
            lbls = item["pair_labels"]
            n_pairs += len(lbls)
            p_cnt = sum(int(y) for y in lbls)
            n_pos_pairs += p_cnt
            n_neg_pairs += len(lbls) - p_cnt
        for gp in gold_by_doc.get(did, []):
            n_gold_event_pairs += 1
            if gp.is_reachable:
                n_reach_gold_event_pairs += 1

    pos_prev = n_pos_pairs / max(1, n_pairs)
    cand_cov = n_reach_gold_event_pairs / max(1, n_gold_event_pairs)
    cause_share = n_cause / max(1, n_cause + n_precond)

    return {
        "subset_name": subset_name,
        "draw_id": int(draw_id),
        "draw_seed": int(draw_seed),
        "target_fraction": float(target_fraction),
        "actual_doc_fraction": round(n_docs / max(1, all_train_docs_count), 6),
        "actual_pair_fraction": round(n_pairs / max(1, all_train_pairs_count), 6),
        "doc_ids_sha256": hash_doc_id_list(sorted_ids),
        "num_docs": n_docs,
        "num_windows": n_windows,
        "num_events": n_events,
        "num_causal_events": n_causal_events,
        "num_mention_pairs": n_pairs,
        "num_positive_pairs": n_pos_pairs,
        "num_negative_pairs": n_neg_pairs,
        "positive_prevalence": round(pos_prev, 6),
        "neg_to_pos_ratio": round(n_neg_pairs / max(1, n_pos_pairs), 3),
        "num_gold_event_pairs": n_gold_event_pairs,
        "num_reachable_gold_event_pairs": n_reach_gold_event_pairs,
        "candidate_coverage": round(cand_cov, 6),
        "cause_relations": n_cause,
        "precondition_relations": n_precond,
        "cause_share_of_causal": round(cause_share, 6),
    }


def construct_nested_supervision_subsets(
    train_docs: Sequence[ParsedDocument],
    train_items_with_labels: Sequence[Dict],
    train_gold_pairs: Sequence[GoldEventPair],
    fractions: Sequence[float] = (0.10, 0.25, 1.00),
    draw_seeds: Sequence[int] = (101, 202, 303),
    forbidden_doc_ids: Set[str] | None = None,
) -> Dict[str, object]:
    """Construct nested document-level training subsets ``D_10 ⊂ D_25 ⊂ D_100`` across draws."""
    sorted_fracs = sorted(float(f) for f in fractions)
    if any(not (0.0 < f <= 1.0) for f in sorted_fracs):
        raise ValueError(f"All fractions must be in (0, 1], got {sorted_fracs}")

    docs_by_id = {d.doc_id: d for d in train_docs}
    all_train_ids = sorted(docs_by_id.keys())
    if forbidden_doc_ids:
        overlap = set(all_train_ids) & set(forbidden_doc_ids)
        if overlap:
            raise AssertionError(f"Training docs overlap forbidden split IDs: {len(overlap)}")

    items_by_doc: Dict[str, List[Dict]] = defaultdict(list)
    all_pairs_count = 0
    for item in train_items_with_labels:
        items_by_doc[item["doc_id"]].append(item)
        all_pairs_count += len(item["pair_labels"])

    gold_by_doc: Dict[str, List[GoldEventPair]] = defaultdict(list)
    for gp in train_gold_pairs:
        gold_by_doc[gp.doc_id].append(gp)

    n_total = len(all_train_ids)
    draws_payload: Dict[str, Dict] = {}
    stats_rows: List[Dict[str, object]] = []

    # First record the single 100% full reference statistics
    full_stats = compute_subset_statistics(
        subset_name="full_100pct",
        draw_id=-1,
        draw_seed=0,
        target_fraction=1.0,
        selected_doc_ids=all_train_ids,
        all_train_docs_count=n_total,
        all_train_pairs_count=all_pairs_count,
        docs_by_id=docs_by_id,
        items_by_doc=items_by_doc,
        gold_by_doc=gold_by_doc,
    )
    stats_rows.append(full_stats)

    sub_fracs = [f for f in sorted_fracs if f < 1.0]
    for draw_idx, dseed in enumerate(draw_seeds):
        rng = random.Random(int(dseed))
        perm = list(all_train_ids)
        rng.shuffle(perm)

        draw_key = f"draw_{draw_idx}"
        draw_entry: Dict[str, object] = {"draw_id": draw_idx, "draw_seed": int(dseed), "subsets": {}}
        prev_set: Set[str] = set()
        for frac in sub_fracs:
            n_sel = max(1, min(n_total - 1, int(round(n_total * frac))))
            sel_ids = sorted(perm[:n_sel])
            cur_set = set(sel_ids)
            # Strict nesting check: previous smaller fraction must be a strict subset
            assert prev_set.issubset(cur_set), f"Nesting violated for draw {draw_idx} frac {frac}!"
            assert cur_set.issubset(set(all_train_ids))
            prev_set = cur_set

            pct_tag = f"{int(round(frac * 100)):02d}pct"
            sname = f"draw{draw_idx}_{pct_tag}"
            st = compute_subset_statistics(
                subset_name=sname,
                draw_id=draw_idx,
                draw_seed=int(dseed),
                target_fraction=frac,
                selected_doc_ids=sel_ids,
                all_train_docs_count=n_total,
                all_train_pairs_count=all_pairs_count,
                docs_by_id=docs_by_id,
                items_by_doc=items_by_doc,
                gold_by_doc=gold_by_doc,
            )
            stats_rows.append(st)
            draw_entry["subsets"][pct_tag] = {
                "subset_name": sname,
                "target_fraction": frac,
                "doc_ids_sha256": st["doc_ids_sha256"],
                "num_docs": len(sel_ids),
                "doc_ids": sel_ids,
                "statistics": st,
            }
        draws_payload[draw_key] = draw_entry

    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_train_docs": n_total,
        "full_train_doc_ids_sha256": full_stats["doc_ids_sha256"],
        "fractions": sorted_fracs,
        "draw_seeds": [int(s) for s in draw_seeds],
        "strict_nesting_verified": True,
        "full_reference_statistics": full_stats,
        "draws": draws_payload,
        "statistics_rows": stats_rows,
    }


def save_supervision_subsets(
    manifest: Dict[str, object],
    splits_out_dir: Path,
    report_out_dir: Path,
) -> Dict[str, str]:
    """Persist doc ID text files, subset_manifest.json, and subset_statistics.csv."""
    splits_out_dir.mkdir(parents=True, exist_ok=True)
    report_out_dir.mkdir(parents=True, exist_ok=True)

    for draw_entry in manifest["draws"].values():
        for pct_tag, sub in draw_entry["subsets"].items():
            txt_path = splits_out_dir / f"{sub['subset_name']}_ids.txt"
            txt_path.write_text("\n".join(sub["doc_ids"]) + "\n", encoding="utf-8")

    manifest_path = report_out_dir / "subset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    csv_path = report_out_dir / "subset_statistics.csv"
    rows = manifest["statistics_rows"]
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "splits_dir": str(splits_out_dir),
        "subset_manifest_json": str(manifest_path),
        "subset_statistics_csv": str(csv_path),
    }
