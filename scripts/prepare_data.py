#!/usr/bin/env python3
"""Stage 1 Step A: Verify MAVEN-ERE raw data, create leakage-safe splits, parse annotations."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.coverage import compute_split_summary
from src.dataset import (
    assert_splits_disjoint,
    compute_sha256,
    create_deterministic_splits,
    load_raw_jsonl,
    parse_document,
    save_parsed_documents,
    save_split_manifests,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare MAVEN-ERE splits and parsed annotations.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage1.yaml",
        help="Path to Stage 1 YAML configuration file.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = REPO_ROOT / cfg["dataset"]["raw_dir"]
    data_subdir = raw_dir / "MAVEN_ERE"
    processed_dir = REPO_ROOT / cfg["dataset"]["processed_dir"]
    splits_dir = REPO_ROOT / cfg["dataset"]["splits_dir"]
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]

    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train_raw_path = data_subdir / "train.jsonl"
    valid_raw_path = data_subdir / "valid.jsonl"
    test_raw_path = data_subdir / "test.jsonl"
    zip_path = raw_dir / "MAVEN-ERE.zip"

    for p in (train_raw_path, valid_raw_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required MAVEN-ERE file not found: {p}. Download MAVEN-ERE v1.0 first."
            )

    print(f"[prepare_data] Loading raw MAVEN-ERE files from {data_subdir}...")
    raw_train = load_raw_jsonl(train_raw_path)
    raw_valid = load_raw_jsonl(valid_raw_path)
    test_doc_count = sum(1 for line in test_raw_path.open("r", encoding="utf-8") if line.strip()) if test_raw_path.exists() else 0

    print(
        f"[prepare_data] Loaded raw splits: official train={len(raw_train)}, "
        f"official valid={len(raw_valid)}, official test={test_doc_count} (excluded; unlabeled)"
    )

    # Record file provenance and SHA-256 checksums
    checksums: Dict[str, str] = {}
    for p in (zip_path, train_raw_path, valid_raw_path, test_raw_path):
        if p.exists():
            checksums[str(p.relative_to(REPO_ROOT))] = compute_sha256(p)

    # Deterministic document-level split: official train -> 90% train / 10% internal_dev;
    # official valid -> held_out_eval.
    seed = int(cfg["splits"]["seed"])
    train_frac = float(cfg["splits"]["train_fraction"])
    splits = create_deterministic_splits(
        official_train_doc_ids=[d["id"] for d in raw_train],
        official_valid_doc_ids=[d["id"] for d in raw_valid],
        train_fraction=train_frac,
        seed=seed,
    )
    assert_splits_disjoint(splits)
    manifest_path = save_split_manifests(splits, splits_dir, seed=seed, train_fraction=train_frac)
    print(
        f"[prepare_data] Saved deterministic split manifest (seed={seed}) to {manifest_path}: "
        f"train={len(splits['train'])}, internal_dev={len(splits['internal_dev'])}, "
        f"held_out_eval={len(splits['held_out_eval'])}"
    )

    # Map raw documents to assigned splits and parse/validate all annotated documents
    raw_by_id = {d["id"]: d for d in raw_train}
    raw_by_id.update({d["id"]: d for d in raw_valid})
    causal_types = tuple(cfg["dataset"]["causal_relation_types"])

    parsed_by_split: Dict[str, List] = {}
    total_issues = 0
    for split_name, doc_ids in splits.items():
        parsed_docs = [
            parse_document(raw_by_id[did], split=split_name, causal_relation_types=causal_types)
            for did in doc_ids
        ]
        parsed_by_split[split_name] = parsed_docs
        out_path = processed_dir / f"{split_name}_parsed.jsonl"
        save_parsed_documents(parsed_docs, out_path)
        n_issues = sum(len(d.issues) for d in parsed_docs)
        total_issues += n_issues
        print(
            f"[prepare_data] Parsed & saved {split_name}: {len(parsed_docs)} docs, "
            f"{sum(len(d.events) for d in parsed_docs)} events, "
            f"{sum(len(d.mentions) for d in parsed_docs)} mentions, "
            f"{sum(len(d.causal_relations) for d in parsed_docs)} causal rels, "
            f"{n_issues} issues -> {out_path}"
        )

    # Compute and save split summary statistics
    split_rows = compute_split_summary(parsed_by_split)
    split_csv_path = report_dir / "split_statistics.csv"
    pd.DataFrame(split_rows).to_csv(split_csv_path, index=False)

    # Save provenance & verification artifact
    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": cfg["dataset"]["name"],
        "dataset_version": cfg["dataset"]["version"],
        "official_repo": cfg["dataset"]["official_repo"],
        "official_repo_main_commit_sha": "ac81a9711a69f43f55bfbc50b3bb573fd11c64b0",
        "official_paper": cfg["dataset"]["official_paper"],
        "acquisition_source": "Official Google Drive mirror listed in THU-KEG/MAVEN-ERE README.md (file id 1fxomYO6zPl5DDrDr_HeWFK14s8BpW1z-)",
        "acquisition_note": (
            "Primary Tsinghua Cloud URL (https://cloud.tsinghua.edu.cn/f/a7d1db6c44ea458bb6f0/?dl=1) "
            "returned a 7.1 KB HTML Seafile page rather than a ZIP archive; the official authors' "
            "Google Drive distribution from the same README returned the 19.6 MB MAVEN-ERE v1.0 archive "
            "(timestamps 2022-11-13) matching the paper's exact 4,480-document schema."
        ),
        "checksums_sha256": checksums,
        "raw_counts": {
            "official_train_docs": len(raw_train),
            "official_valid_docs": len(raw_valid),
            "official_test_docs_excluded": test_doc_count,
            "total_docs": len(raw_train) + len(raw_valid) + test_doc_count,
        },
        "split_protocol": {
            "seed": seed,
            "train_fraction": train_frac,
            "disjointness_verified": True,
            "held_out_eval_source": "official valid.jsonl (reserved; excluded from design decisions)",
            "official_test_status": "excluded (unlabeled)",
        },
        "split_summary": split_rows,
        "total_annotation_issues": total_issues,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    prov_path = processed_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"[prepare_data] Saved provenance to {prov_path} and split table to {split_csv_path}")
    print(f"[prepare_data] Completed in {provenance['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
