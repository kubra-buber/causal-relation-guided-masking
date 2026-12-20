#!/usr/bin/env python3
"""Stage 2: Empirical validation of controlled masking policies M1-M4 and MLM collator.

Strictly operates on the ``train`` partition for masking audits and ``internal_dev``
for building a reusable fixed MLM evaluation mask set. ``held_out_eval`` is never accessed.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.collator import (
    CausalGuidedMLMCollator,
    MLMWindowDataset,
    build_fixed_eval_mlm_masks,
    save_fixed_eval_mlm_masks,
)
from src.dataset import load_parsed_documents, load_split_manifests
from src.masking import (
    MAIN_METHODS,
    WindowMaskInput,
    build_shuffled_map_from_parsed_docs,
)
from src.stage2_audit import (
    extract_real_masking_examples,
    plot_stage2_fig1_target_composition,
    plot_stage2_fig2_event_budget_parity,
    plot_stage2_fig3_causal_enrichment_seeds,
    plot_stage2_fig4_sensitivity,
    plot_stage2_fig5_overlap_and_contrast,
    run_event_budget_sensitivity,
    run_primary_masking_audit,
)
from src.tokenization import align_documents, get_tokenizer_metadata, load_distilroberta_tokenizer
from src.windowing import build_corpus_windows


def _benchmark_collator_throughput(
    windows: List[WindowMaskInput],
    shuffled_map: Dict[str, set],
    tokenizer,
    batch_size: int = 16,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    base_seed: int = 42,
) -> Dict[str, Dict]:
    """Measure CPU wall-clock throughput and tracemalloc peak memory for M1-M4 DataLoader passes."""
    dataset = MLMWindowDataset(windows)
    results: Dict[str, Dict] = {}

    for m in MAIN_METHODS:
        collator = CausalGuidedMLMCollator(
            tokenizer=tokenizer,
            method=m,
            mlm_rate=mlm_rate,
            event_budget_cap=event_budget_cap,
            base_seed=base_seed,
            exposure_id=0,
            shuffled_causal_map=shuffled_map if m == "M4" else None,
            share_non_event_samples=True,
            record_diagnostics=False,
            return_diagnostics=False,
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

        tracemalloc.start()
        t0 = time.perf_counter()
        n_batches = 0
        total_padded_tokens = 0
        total_nonpad_tokens = 0
        for batch in loader:
            assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
            n_batches += 1
            total_padded_tokens += int(batch["input_ids"].numel())
            total_nonpad_tokens += int(batch["attention_mask"].sum().item())
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results[m] = {
            "batch_size": batch_size,
            "num_windows": len(windows),
            "num_batches": n_batches,
            "elapsed_seconds": round(elapsed, 4),
            "windows_per_second": round(len(windows) / elapsed, 1) if elapsed > 0 else 0.0,
            "batches_per_second": round(n_batches / elapsed, 1) if elapsed > 0 else 0.0,
            "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 3),
            "padding_efficiency_nonpad_ratio": round(total_nonpad_tokens / total_padded_tokens, 4)
            if total_padded_tokens
            else 0.0,
        }
    return results


def _get_environment_info() -> Dict:
    pkgs = [
        "torch",
        "transformers",
        "tokenizers",
        "numpy",
        "pandas",
        "matplotlib",
        "scipy",
        "pytest",
        "PyYAML",
    ]
    versions: Dict[str, str] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not_installed"
    cuda_avail = torch.cuda.is_available()
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": versions,
        "torch_cuda_available": bool(cuda_avail),
        "torch_cuda_version": torch.version.cuda,
        "cuda_device_name": torch.cuda.get_device_name(0) if cuda_avail else None,
        "cuda_total_vram_mb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
            if cuda_avail
            else None
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 controlled masking policy audit.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "stage2.yaml",
        help="Path to Stage 2 YAML config.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    figures_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Verify splits & load ONLY train and internal_dev (never held_out_eval)
    splits = load_split_manifests(REPO_ROOT / cfg["inputs"]["splits_dir"])
    train_docs = load_parsed_documents(REPO_ROOT / cfg["inputs"]["train_parsed_jsonl"])
    dev_docs = load_parsed_documents(REPO_ROOT / cfg["inputs"]["internal_dev_parsed_jsonl"])
    assert len(train_docs) == len(splits["train"]) and all(d.split == "train" for d in train_docs)
    assert len(dev_docs) == len(splits["internal_dev"]) and all(d.split == "internal_dev" for d in dev_docs)
    print(f"[stage2_audit] Loaded train={len(train_docs)} docs, internal_dev={len(dev_docs)} docs (held_out_eval untouched).")

    # Load DistilRoBERTa fast tokenizer & build L=512 O=0% windows
    model_name = cfg["tokenizer"]["model_name"]
    tokenizer = load_distilroberta_tokenizer(
        model_name=model_name, add_prefix_space=bool(cfg["tokenizer"]["add_prefix_space"])
    )
    tok_meta = get_tokenizer_metadata(tokenizer, model_name=model_name)

    max_len = int(cfg["windowing"]["max_length"])
    overlap = float(cfg["windowing"]["overlap_fraction"])
    train_tok_docs = align_documents(train_docs, tokenizer, model_name=model_name)
    train_doc_windows, _ = build_corpus_windows(train_tok_docs, tokenizer, max_length=max_len, overlap_fraction=overlap)
    train_windows = [WindowMaskInput.from_document_window(w) for w in train_doc_windows]
    print(f"[stage2_audit] Built {len(train_windows)} train windows (L={max_len}, O={overlap:.2f}).")

    # 1. Primary empirical masking audit (Sections 7, 8, 9)
    seeds = [int(s) for s in cfg["audit"]["seeds"]]
    reals = int(cfg["audit"]["realizations_per_seed"])
    mlm_rate = float(cfg["masking"]["mlm_rate"])
    event_cap = float(cfg["masking"]["event_budget_cap"])
    share_ne = bool(cfg["masking"]["share_non_event_samples"])
    corr_cfg = cfg["masking"]["corruption"]

    print(
        f"[stage2_audit] Running primary masking audit: {len(train_windows)} windows × "
        f"{len(seeds)} seeds × {reals} realizations × 4 methods..."
    )
    t_primary = time.perf_counter()
    primary_audit = run_primary_masking_audit(
        windows=train_windows,
        parsed_docs=train_docs,
        tokenizer=tokenizer,
        seeds=seeds,
        realizations_per_seed=reals,
        mlm_rate=mlm_rate,
        event_budget_cap=event_cap,
        share_non_event_samples=share_ne,
        mask_prob=float(corr_cfg["mask_prob"]),
        random_prob=float(corr_cfg["random_prob"]),
        keep_prob=float(corr_cfg["keep_prob"]),
        include_uncapped_diagnostic=bool(cfg["audit"]["include_uncapped_diagnostic"]),
    )
    primary_elapsed = round(time.perf_counter() - t_primary, 3)
    print(f"[stage2_audit] Primary audit finished in {primary_elapsed}s.")
    print("[stage2_audit] Fairness checks:", primary_audit["fairness_checks"])

    masking_csv = report_dir / "masking_statistics.csv"
    pd.DataFrame(primary_audit["per_seed_method_rows"]).to_csv(masking_csv, index=False)

    contrast_csv = report_dir / "policy_contrast.csv"
    pd.DataFrame(primary_audit["per_seed_contrast_rows"]).to_csv(contrast_csv, index=False)

    # 2. Event-budget sensitivity analysis (Section 10)
    sens_caps = [float(c) for c in cfg["audit"]["sensitivity_event_caps"]]
    sens_reals = int(cfg["audit"]["sensitivity_realizations_per_seed"])
    print(f"[stage2_audit] Running event-budget sensitivity analysis across caps={sens_caps}...")
    t_sens = time.perf_counter()
    sens_rows = run_event_budget_sensitivity(
        windows=train_windows,
        parsed_docs=train_docs,
        caps=sens_caps,
        seeds=seeds,
        realizations_per_seed=sens_reals,
        mlm_rate=mlm_rate,
        share_non_event_samples=share_ne,
    )
    sens_elapsed = round(time.perf_counter() - t_sens, 3)
    sens_csv = report_dir / "event_budget_sensitivity.csv"
    pd.DataFrame(sens_rows).to_csv(sens_csv, index=False)
    print(f"[stage2_audit] Sensitivity audit finished in {sens_elapsed}s.")

    # 3. PyTorch collator throughput & memory benchmark (Section 13)
    print("[stage2_audit] Benchmarking PyTorch DataLoader + CausalGuidedMLMCollator on CPU...")
    shuf_map_seed0 = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seeds[0])
    collator_bench = _benchmark_collator_throughput(
        windows=train_windows,
        shuffled_map=shuf_map_seed0,
        tokenizer=tokenizer,
        batch_size=int(cfg["audit"]["collator_benchmark_batch_size"]),
        mlm_rate=mlm_rate,
        event_budget_cap=event_cap,
        base_seed=seeds[0],
    )

    # 4. Build & persist common fixed internal-dev MLM evaluation mask set (Section 11)
    print("[stage2_audit] Generating common fixed internal_dev MLM evaluation masks...")
    dev_tok_docs = align_documents(dev_docs, tokenizer, model_name=model_name)
    dev_doc_windows, _ = build_corpus_windows(dev_tok_docs, tokenizer, max_length=max_len, overlap_fraction=overlap)
    dev_windows = [WindowMaskInput.from_document_window(w) for w in dev_doc_windows]
    eval_seed = int(cfg["audit"]["internal_dev_fixed_eval_seed"])
    fixed_dev_records = build_fixed_eval_mlm_masks(
        windows=dev_windows,
        tokenizer=tokenizer,
        mlm_rate=mlm_rate,
        eval_seed=eval_seed,
        mask_prob=float(corr_cfg["mask_prob"]),
        random_prob=float(corr_cfg["random_prob"]),
        keep_prob=float(corr_cfg["keep_prob"]),
    )
    fixed_dev_path = REPO_ROOT / cfg["outputs"]["internal_dev_fixed_masks"]
    save_fixed_eval_mlm_masks(fixed_dev_records, fixed_dev_path)
    print(
        f"[stage2_audit] Saved {len(fixed_dev_records)} fixed internal_dev MLM eval masks "
        f"(seed={eval_seed}, total targets={sum(r['num_targets'] for r in fixed_dev_records)}) -> {fixed_dev_path}"
    )

    # 5. Publication-ready figures (Section 15)
    print(f"[stage2_audit] Generating Stage 2 figures in {figures_dir}...")
    figure_paths = {
        "fig1_target_composition": plot_stage2_fig1_target_composition(primary_audit, figures_dir),
        "fig2_event_budget_parity": plot_stage2_fig2_event_budget_parity(primary_audit, figures_dir),
        "fig3_causal_enrichment_seeds": plot_stage2_fig3_causal_enrichment_seeds(primary_audit, figures_dir),
        "fig4_event_budget_sensitivity": plot_stage2_fig4_sensitivity(sens_rows, figures_dir),
        "fig5_policy_overlap_contrast": plot_stage2_fig5_overlap_and_contrast(primary_audit, figures_dir),
    }

    # 6. Curated real side-by-side M1-M4 masking examples (Section 15)
    print("[stage2_audit] Extracting curated real M1-M4 side-by-side masking examples...")
    examples = extract_real_masking_examples(
        windows=train_windows,
        parsed_docs=train_docs,
        tokenizer=tokenizer,
        base_seed=seeds[0],
        mlm_rate=mlm_rate,
        event_budget_cap=event_cap,
    )
    examples_path = report_dir / "masking_examples.json"
    examples_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")

    # 7. Machine-readable summary.json & execution_log.json
    env_info = _get_environment_info()
    total_elapsed = round(time.perf_counter() - t0, 3)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 2,
        "config": cfg,
        "tokenizer": tok_meta,
        "environment": env_info,
        "train_windows_count": len(train_windows),
        "internal_dev_fixed_eval_masks": {
            "path": str(fixed_dev_path),
            "num_windows": len(fixed_dev_records),
            "eval_seed": eval_seed,
            "total_eligible_tokens": sum(r["num_eligible"] for r in fixed_dev_records),
            "total_targets": sum(r["num_targets"] for r in fixed_dev_records),
        },
        "fairness_checks": primary_audit["fairness_checks"],
        "method_summary": primary_audit["method_summary"],
        "contrast_summary": primary_audit["contrast_summary"],
        "confound_summary": primary_audit["confound_summary"],
        "uncapped_diagnostic": primary_audit["uncapped_diagnostic"],
        "event_budget_sensitivity": sens_rows,
        "collator_benchmark_cpu": collator_bench,
        "figures": figure_paths,
        "masking_examples_count": len(examples),
        "masking_examples_categories": [ex["category"] for ex in examples],
    }
    summary_path = report_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "environment": env_info,
        "config_path": str(args.config),
        "primary_audit_seconds": primary_elapsed,
        "sensitivity_audit_seconds": sens_elapsed,
        "total_elapsed_seconds": total_elapsed,
        "collator_benchmark_cpu": collator_bench,
        "fairness_checks": primary_audit["fairness_checks"],
        "unresolved_errors": [],
        "outputs": {
            "summary_json": str(summary_path),
            "masking_statistics_csv": str(masking_csv),
            "policy_contrast_csv": str(contrast_csv),
            "event_budget_sensitivity_csv": str(sens_csv),
            "masking_examples_json": str(examples_path),
            "internal_dev_fixed_masks_jsonl": str(fixed_dev_path),
            "figures": figure_paths,
        },
    }
    exec_log_path = report_dir / "execution_log.json"
    exec_log_path.write_text(json.dumps(exec_log, indent=2), encoding="utf-8")

    print(f"[stage2_audit] Completed all Stage 2 artifacts in {total_elapsed}s -> {report_dir}")


if __name__ == "__main__":
    main()
