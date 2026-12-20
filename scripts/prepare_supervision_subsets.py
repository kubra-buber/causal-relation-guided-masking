"""Construct and persist verified nested document-level training subsets (10% ⊂ 25% ⊂ 100%) for Stage 8A."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_parsed_documents
from src.downstream_dataset import load_downstream_jsonl_items, load_gold_event_pairs
from src.supervision_ablation import construct_nested_supervision_subsets, save_supervision_subsets


def prepare_subsets(config_path: Path) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    exp_a = cfg["experiment_a"]

    split_manifest = json.loads((REPO_ROOT / inp["splits_manifest_json"]).read_text(encoding="utf-8"))
    forbidden_ids = set(split_manifest["splits"]["internal_dev"]) | set(
        split_manifest["splits"]["held_out_eval"]
    )

    train_docs = load_parsed_documents(REPO_ROOT / inp["train_parsed_jsonl"])
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    train_items = load_downstream_jsonl_items(
        ds_dir / "train_windows.jsonl",
        labels_path=ds_dir / "train_labels.jsonl",
    )
    train_gold = load_gold_event_pairs(ds_dir / "train_gold_event_pairs.jsonl")

    manifest = construct_nested_supervision_subsets(
        train_docs=train_docs,
        train_items_with_labels=train_items,
        train_gold_pairs=train_gold,
        fractions=exp_a["fractions"],
        draw_seeds=exp_a["draw_seeds"],
        forbidden_doc_ids=forbidden_ids,
    )
    saved = save_supervision_subsets(
        manifest=manifest,
        splits_out_dir=REPO_ROOT / cfg["outputs"]["splits_dir"],
        report_out_dir=REPO_ROOT / cfg["outputs"]["report_dir"],
    )
    print(f"[prepare_supervision_subsets] Saved nested subsets to {saved['splits_dir']} & {saved['subset_manifest_json']}")
    for row in manifest["statistics_rows"]:
        print(
            f"  {row['subset_name']:14s} | docs={row['num_docs']:4d} ({row['actual_doc_fraction']*100:5.1f}%) "
            f"wins={row['num_windows']:4d} pairs={row['num_mention_pairs']:7,d} "
            f"pos={row['num_positive_pairs']:5,d} prev={row['positive_prevalence']*100:.2f}% "
            f"CAUSE={row['cause_relations']:4d} PRECOND={row['precondition_relations']:5d} "
            f"cov={row['candidate_coverage']*100:.2f}% sha={row['doc_ids_sha256'][:10]}"
        )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare nested Stage 8A supervision subsets.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage8a.yaml")
    args = parser.parse_args()
    prepare_subsets(args.config)


if __name__ == "__main__":
    main()
