#!/usr/bin/env python3
"""Stage 3 Step A: Build and verify frozen downstream datasets for train, internal_dev, and held_out_eval.

Mechanically preprocesses all three splits with the identical frozen protocol (L=512, O=0%,
complete triggers only, distinct-event ordered pairs). Runs structural integrity checks on
held_out_eval without inspecting or reporting held_out_eval label distributions.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import assert_splits_disjoint, load_parsed_documents, load_split_manifests
from src.downstream_dataset import build_downstream_split, save_downstream_split
from src.tokenization import get_tokenizer_metadata, load_distilroberta_tokenizer


def _verify_structural_integrity(window_records, gold_pairs, expected_doc_ids) -> Dict:
    """Verify purely structural invariants (safe to run on held_out_eval without leaking labels)."""
    seen_docs = {w.doc_id for w in window_records}
    assert seen_docs == set(expected_doc_ids), "Window doc_ids do not match split manifest."

    seen_pair_ids = set()
    same_event_violations = 0
    self_pair_violations = 0
    span_bounds_violations = 0

    for w in window_records:
        seq_len = len(w.input_ids)
        assert seq_len == len(w.attention_mask)
        assert seq_len <= w.max_length
        for m in w.mentions:
            s, e = m.window_subword_span
            if not (1 <= s < e <= seq_len - 1):
                span_bounds_violations += 1
        for p in w.pairs:
            assert p.pair_id not in seen_pair_ids, f"Duplicate pair_id: {p.pair_id}"
            seen_pair_ids.add(p.pair_id)
            if p.src_idx == p.tgt_idx:
                self_pair_violations += 1
            if p.src_event_id == p.tgt_event_id:
                same_event_violations += 1

    assert same_event_violations == 0
    assert self_pair_violations == 0
    assert span_bounds_violations == 0

    return {
        "num_docs": len(seen_docs),
        "num_windows": len(window_records),
        "num_complete_mentions": sum(len(w.mentions) for w in window_records),
        "num_ordered_mention_pairs": sum(len(w.pairs) for w in window_records),
        "same_event_pair_violations": same_event_violations,
        "self_pair_violations": self_pair_violations,
        "span_bounds_violations": span_bounds_violations,
        "duplicate_pair_id_violations": 0,
        "structural_integrity_passed": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen Stage 3 downstream causality datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage3.yaml",
        help="Path to Stage 3 YAML config.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    splits = load_split_manifests(REPO_ROOT / cfg["inputs"]["splits_dir"])
    assert_splits_disjoint(splits)

    model_name = cfg["tokenizer"]["model_name"]
    tokenizer = load_distilroberta_tokenizer(
        model_name=model_name, add_prefix_space=bool(cfg["tokenizer"]["add_prefix_space"])
    )
    tok_meta = get_tokenizer_metadata(tokenizer, model_name=model_name)

    max_len = int(cfg["windowing"]["max_length"])
    overlap = float(cfg["windowing"]["overlap_fraction"])
    causal_types = tuple(cfg["downstream"]["causal_relation_types"])
    out_dir = REPO_ROOT / cfg["downstream"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    split_inputs = {
        "train": REPO_ROOT / cfg["inputs"]["train_parsed_jsonl"],
        "internal_dev": REPO_ROOT / cfg["inputs"]["internal_dev_parsed_jsonl"],
        "held_out_eval": REPO_ROOT / cfg["inputs"]["held_out_eval_parsed_jsonl"],
    }

    manifest_splits: Dict[str, Dict] = {}
    for split_name, parsed_path in split_inputs.items():
        ts = time.perf_counter()
        docs = load_parsed_documents(parsed_path)
        assert len(docs) == len(splits[split_name])
        win_recs, gold_pairs = build_downstream_split(
            parsed_docs=docs,
            tokenizer=tokenizer,
            model_name=model_name,
            max_length=max_len,
            overlap_fraction=overlap,
            causal_relation_types=causal_types,
        )
        integrity = _verify_structural_integrity(win_recs, gold_pairs, splits[split_name])
        file_meta = save_downstream_split(split_name, win_recs, gold_pairs, out_dir)
        elapsed_s = round(time.perf_counter() - ts, 3)

        manifest_splits[split_name] = {
            "elapsed_seconds": elapsed_s,
            "structural_integrity": integrity,
            "files": file_meta,
        }
        print(
            f"[prepare_downstream] {split_name}: docs={integrity['num_docs']}, "
            f"windows={integrity['num_windows']}, mentions={integrity['num_complete_mentions']}, "
            f"ordered_pairs={integrity['num_ordered_mention_pairs']} "
            f"(integrity=OK, {elapsed_s}s)"
        )

    total_elapsed = round(time.perf_counter() - t0, 3)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 3,
        "protocol": {
            "model_name": model_name,
            "max_length": max_len,
            "overlap_fraction": overlap,
            "complete_triggers_only": True,
            "exclude_same_event_pairs": True,
            "causal_relation_types": list(causal_types),
            "held_out_eval_policy": (
                "Mechanically preprocessed with identical frozen protocol and verified for "
                "structural integrity only; labels are stored in a separate file and NOT inspected "
                "or used for design decisions or baseline evaluation in Stage 3."
            ),
        },
        "tokenizer": tok_meta,
        "disjointness_verified": True,
        "splits": manifest_splits,
        "total_elapsed_seconds": total_elapsed,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[prepare_downstream] Saved manifest to {manifest_path} in {total_elapsed}s.")


if __name__ == "__main__":
    main()
