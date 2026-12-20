#!/usr/bin/env python3
"""Stage 1 Step B: Run full empirical dataset, window coverage, masking feasibility, and M4 audits.

Operates strictly on the ``train`` partition (never ``held_out_eval``) to prevent
leakage into preprocessing, context-length, or masking-budget design decisions.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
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

from src.coverage import (
    compute_empirical_dataset_audit,
    compute_masking_budget_feasibility,
    compute_shuffled_control_analysis,
    compute_window_coverage_audit,
)
from src.dataset import load_parsed_documents, load_split_manifests
from src.plotting import (
    extract_real_annotated_examples,
    plot_fig1_trigger_coverage,
    plot_fig2_window_causal_presence,
    plot_fig3_relation_endpoint_coverage,
    plot_fig4_feasible_causal_fraction,
    plot_fig5_fallback_analysis,
    plot_fig6_shuffled_control,
)
from src.tokenization import (
    align_documents,
    get_tokenizer_metadata,
    load_distilroberta_tokenizer,
)
from src.windowing import build_corpus_windows


def _flatten_dataset_stats_for_csv(audit: Dict) -> List[Dict]:
    """Flatten aggregate metrics and per-document/trigger distributions for CSV output."""
    rows: List[Dict] = []
    for k, v in audit["aggregates"].items():
        rows.append({"section": "aggregate", "metric": k, "value": v})
    for role, info in audit["event_role_breakdown"].items():
        rows.append({"section": "event_role", "metric": f"{role}_count", "value": info["count"]})
        rows.append({"section": "event_role", "metric": f"{role}_fraction", "value": info["fraction"]})
    for role, info in audit["mention_role_breakdown"].items():
        rows.append({"section": "mention_role", "metric": f"{role}_count", "value": info["count"]})
        rows.append({"section": "mention_role", "metric": f"{role}_fraction", "value": info["fraction"]})
    for rcat, info in audit["event_relation_type_participation"].items():
        rows.append({"section": "event_rel_type", "metric": f"{rcat}_count", "value": info["count"]})
        rows.append({"section": "event_rel_type", "metric": f"{rcat}_fraction", "value": info["fraction"]})
    for dist_name, stats_dict in audit["distributions"].items():
        for stat_k, stat_v in stats_dict.items():
            rows.append({"section": f"dist:{dist_name}", "metric": stat_k, "value": stat_v})
    return rows


def _flatten_window_row_for_csv(row: Dict) -> Dict:
    flat = {k: v for k, v in row.items() if k != "distributions"}
    for dname, dstats in row["distributions"].items():
        for sk in ("mean", "std", "median", "p25", "p75", "p90"):
            flat[f"{dname}_{sk}"] = dstats[sk]
    return flat


def _flatten_feas_row_for_csv(row: Dict) -> Dict:
    skip = {"distributions", "raw_feasible_frac_per_window", "raw_feasible_span_frac_per_window"}
    flat = {k: v for k, v in row.items() if k not in skip}
    for dname, dstats in row["distributions"].items():
        for sk in ("mean", "std", "p10", "p25", "median", "p75", "p90"):
            flat[f"{dname}_{sk}"] = dstats[sk]
    return flat


def _get_package_versions() -> Dict[str, str]:
    pkgs = [
        "transformers",
        "tokenizers",
        "numpy",
        "pandas",
        "matplotlib",
        "scipy",
        "pytest",
        "PyYAML",
        "tqdm",
    ]
    versions: Dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 empirical coverage & feasibility audit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage1.yaml",
        help="Path to Stage 1 YAML configuration file.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    processed_dir = REPO_ROOT / cfg["dataset"]["processed_dir"]
    splits_dir = REPO_ROOT / cfg["dataset"]["splits_dir"]
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    figures_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Verify split disjointness and load ONLY the train split for audit & design decisions
    splits = load_split_manifests(splits_dir)
    train_parsed_path = processed_dir / "train_parsed.jsonl"
    if not train_parsed_path.exists():
        raise FileNotFoundError(
            f"{train_parsed_path} not found. Run scripts/prepare_data.py first."
        )
    train_docs = load_parsed_documents(train_parsed_path)
    assert len(train_docs) == len(splits["train"]), "Mismatch between parsed train docs and manifest."
    assert all(d.split == "train" for d in train_docs), "Non-train doc found in train_parsed.jsonl."
    print(f"[coverage_audit] Loaded {len(train_docs)} train documents (held_out_eval untouched).")

    # Load DistilRoBERTa-base fast tokenizer
    model_name = cfg["tokenizer"]["model_name"]
    add_prefix_space = bool(cfg["tokenizer"]["add_prefix_space"])
    tokenizer = load_distilroberta_tokenizer(model_name=model_name, add_prefix_space=add_prefix_space)
    tok_meta = get_tokenizer_metadata(tokenizer, model_name=model_name)
    print(
        f"[coverage_audit] Tokenizer verified: {tok_meta['tokenizer_class']} "
        f"(is_fast={tok_meta['is_fast']}, add_prefix_space={tok_meta['add_prefix_space']}, "
        f"vocab_size={tok_meta['vocab_size']})"
    )

    # Tokenize and align all training documents
    t_tok = time.perf_counter()
    tok_docs = align_documents(train_docs, tokenizer, model_name=model_name)
    tok_elapsed = time.perf_counter() - t_tok
    total_align_issues = sum(len(td.alignment_issues) for td in tok_docs)
    print(
        f"[coverage_audit] Aligned {len(tok_docs)} documents in {tok_elapsed:.2f}s "
        f"(alignment_issues={total_align_issues})."
    )

    # 1. Empirical dataset audit (Section 8)
    print("[coverage_audit] Running Section 8 empirical dataset audit...")
    dataset_audit = compute_empirical_dataset_audit(tok_docs)
    dataset_csv_path = report_dir / "dataset_statistics.csv"
    pd.DataFrame(_flatten_dataset_stats_for_csv(dataset_audit)).to_csv(dataset_csv_path, index=False)

    # 2 & 3. Window coverage audit (Section 9) & Masking budget feasibility (Section 10)
    max_lengths = [int(x) for x in cfg["windowing"]["max_lengths"]]
    overlaps = [float(x) for x in cfg["windowing"]["overlap_fractions"]]
    mlm_rate = float(cfg["masking_audit"]["mlm_rate"])
    causal_allocations = [float(x) for x in cfg["masking_audit"]["causal_allocations"]]

    window_rows: List[Dict] = []
    feas_rows: List[Dict] = []
    for ml in max_lengths:
        for ov in overlaps:
            print(f"[coverage_audit] Evaluating windows: max_length={ml}, overlap={ov:.2f}...")
            windows, windows_by_doc = build_corpus_windows(
                tok_docs, tokenizer, max_length=ml, overlap_fraction=ov
            )
            w_row = compute_window_coverage_audit(
                tok_docs, windows, windows_by_doc, max_length=ml, overlap_fraction=ov
            )
            window_rows.append(w_row)
            f_rows = compute_masking_budget_feasibility(
                windows,
                max_length=ml,
                overlap_fraction=ov,
                mlm_rate=mlm_rate,
                causal_allocations=causal_allocations,
            )
            feas_rows.extend(f_rows)

            # Persist canonical reusable L=256 O=0% and L=512 O=0% window JSONLs for Stage 2 inspection
            if ov == 0.0 and ml in (256, 512):
                win_out = processed_dir / f"train_windows_L{ml}_O00.jsonl"
                with win_out.open("w", encoding="utf-8") as wf:
                    for w in windows:
                        wf.write(json.dumps(w.to_compact_dict()) + "\n")

    window_csv_path = report_dir / "window_coverage.csv"
    pd.DataFrame([_flatten_window_row_for_csv(r) for r in window_rows]).to_csv(
        window_csv_path, index=False
    )

    feas_csv_path = report_dir / "masking_feasibility.csv"
    pd.DataFrame([_flatten_feas_row_for_csv(r) for r in feas_rows]).to_csv(
        feas_csv_path, index=False
    )

    # 4. Shuffled-control (M4) design investigation (Section 11)
    print("[coverage_audit] Running Section 11 shuffled-control (M4) feasibility investigation...")
    m4_analysis = compute_shuffled_control_analysis(
        tok_docs,
        tokenizer,
        window_configs=((128, 0.0), (256, 0.0), (512, 0.0)),
        mlm_rate=mlm_rate,
        causal_allocation=0.50,
        num_trials=30,
        seed=int(cfg["splits"]["seed"]),
    )
    m4_csv_path = report_dir / "shuffled_control_analysis.csv"
    pd.DataFrame(m4_analysis["window_capacity_comparisons"]).to_csv(m4_csv_path, index=False)

    # 5. Publication-ready figures (Section 14)
    print(f"[coverage_audit] Generating publication-ready figures in {figures_dir}...")
    figure_paths = {
        "fig1_trigger_coverage": plot_fig1_trigger_coverage(dataset_audit, figures_dir),
        "fig2_window_causal_presence": plot_fig2_window_causal_presence(window_rows, figures_dir),
        "fig3_relation_endpoint_coverage": plot_fig3_relation_endpoint_coverage(
            window_rows, figures_dir
        ),
        "fig4_feasible_causal_fraction": plot_fig4_feasible_causal_fraction(feas_rows, figures_dir),
        "fig5_fallback_analysis": plot_fig5_fallback_analysis(feas_rows, figures_dir),
        "fig6_shuffled_control_diagnostics": plot_fig6_shuffled_control(m4_analysis, figures_dir),
    }

    # 6. Curated real annotated examples (Section 14)
    print("[coverage_audit] Extracting curated real MAVEN-ERE annotated examples...")
    real_examples = extract_real_annotated_examples(tok_docs, tokenizer)
    examples_path = report_dir / "annotation_examples.json"
    examples_path.write_text(json.dumps(real_examples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[coverage_audit] Saved {len(real_examples)} real examples to {examples_path}")

    # 7. Machine-readable summary.json & execution_log.json
    provenance_path = processed_dir / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}

    dataset_audit_serializable = {
        k: v for k, v in dataset_audit.items() if k != "raw_arrays_for_plotting"
    }
    feas_rows_serializable = [
        {
            k: v
            for k, v in r.items()
            if k not in ("raw_feasible_frac_per_window", "raw_feasible_span_frac_per_window")
        }
        for r in feas_rows
    ]

    total_elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "audit_split": "train",
        "provenance": provenance,
        "tokenizer": tok_meta,
        "dataset_audit_train": dataset_audit_serializable,
        "window_coverage_train": window_rows,
        "masking_feasibility_train": feas_rows_serializable,
        "shuffled_control_analysis_train": m4_analysis,
        "figures": figure_paths,
        "real_examples_count": len(real_examples),
        "real_examples_categories": [ex["category"] for ex in real_examples],
    }
    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": _get_package_versions(),
        "config_path": str(args.config),
        "tokenization_seconds": round(tok_elapsed, 3),
        "total_elapsed_seconds": total_elapsed,
        "train_docs_audited": len(tok_docs),
        "parse_issues_total": dataset_audit["aggregates"]["parse_issues_total"],
        "alignment_issues_total": dataset_audit["aggregates"]["alignment_issues_total"],
        "unresolved_errors": [],
        "outputs": {
            "dataset_statistics_csv": str(dataset_csv_path),
            "window_coverage_csv": str(window_csv_path),
            "masking_feasibility_csv": str(feas_csv_path),
            "shuffled_control_analysis_csv": str(m4_csv_path),
            "annotation_examples_json": str(examples_path),
            "summary_json": str(summary_path),
            "figures": figure_paths,
        },
    }
    exec_log_path = report_dir / "execution_log.json"
    exec_log_path.write_text(json.dumps(exec_log, indent=2), encoding="utf-8")

    print(f"[coverage_audit] All outputs written to {report_dir} in {total_elapsed}s.")


if __name__ == "__main__":
    main()
