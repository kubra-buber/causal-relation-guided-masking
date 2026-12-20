"""Run complete Stage 5 matched-budget intermediate MLM campaign (M1-M4, seed 42) + audit + figures."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
import transformers
import yaml
from transformers import AutoModelForMaskedLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_mlm import build_config_from_yaml
from src.collator import load_fixed_eval_mlm_masks
from src.dataset import load_parsed_documents
from src.masking import MAIN_METHODS, build_shuffled_map_from_parsed_docs
from src.mlm_trainer import (
    build_dev_target_strata_lookup,
    compute_file_sha256,
    evaluate_fixed_mlm_masks,
    load_train_windows_jsonl,
    train_intermediate_mlm,
    verify_checkpoint_and_downstream_transfer,
    verify_mlm_model_initialization,
)
from src.stage5_plotting import (
    plot_fig1_mlm_gpu_profiling,
    plot_fig2_mlm_training_loss,
    plot_fig3_mlm_validation_loss,
    plot_fig4_mlm_validation_accuracy,
    plot_fig5_training_masking_distributions,
    plot_fig6_runtime_and_resources,
    plot_fig7_stratified_mlm_validation,
)
from src.tokenization import load_distilroberta_tokenizer


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute full Stage 5 matched-budget MLM runs (M1-M4).")
    parser.add_argument("--config", type=str, default="configs/stage5.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else raw_cfg["training"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"

    report_dir = Path(raw_cfg["outputs"]["report_dir"])
    figures_dir = Path(raw_cfg["outputs"]["figures_dir"])
    ckpt_root = Path(raw_cfg["outputs"]["checkpoints_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_windows_path = Path(raw_cfg["inputs"]["train_windows_jsonl"])
    train_parsed_path = Path(raw_cfg["inputs"]["train_parsed_jsonl"])
    dev_parsed_path = Path(raw_cfg["inputs"]["internal_dev_parsed_jsonl"])
    dev_masks_path = Path(raw_cfg["inputs"]["internal_dev_fixed_mlm_masks_jsonl"])

    dataset_hashes = {
        "train_windows_sha256": compute_file_sha256(train_windows_path),
        "train_parsed_sha256": compute_file_sha256(train_parsed_path),
        "internal_dev_parsed_sha256": compute_file_sha256(dev_parsed_path),
        "internal_dev_fixed_mlm_masks_sha256": compute_file_sha256(dev_masks_path),
    }

    base_ckpt = str(raw_cfg["model"]["base_checkpoint"])
    tokenizer = load_distilroberta_tokenizer(base_ckpt)
    train_windows = load_train_windows_jsonl(train_windows_path)
    fixed_eval_records = load_fixed_eval_mlm_masks(dev_masks_path)
    dev_strata_lookup = build_dev_target_strata_lookup(
        dev_parsed_path, tokenizer, max_length=int(raw_cfg["model"]["max_length"])
    )

    # Precompute document-level M4 shuffled causal assignments strictly from train_parsed.jsonl
    train_docs = load_parsed_documents(train_parsed_path)
    m4_shuffled_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)

    # 1. Baseline M0 evaluation & starting parameter fingerprint
    m0_model = AutoModelForMaskedLM.from_pretrained(base_ckpt).to(device)
    m0_init = verify_mlm_model_initialization(
        m0_model, tokenizer, max_length=int(raw_cfg["model"]["max_length"])
    )
    m0_val = evaluate_fixed_mlm_masks(
        model=m0_model,
        fixed_eval_records=fixed_eval_records,
        pad_token_id=int(tokenizer.pad_token_id),
        device=device,
        batch_size=int(raw_cfg["training"]["eval_batch_size"]),
        fp16=bool(raw_cfg["training"]["fp16"]),
        dev_strata_lookup=dev_strata_lookup,
    )
    print(
        f"[stage5:M0] Pretrained baseline | CE={m0_val['mean_ce']:.4f} "
        f"acc={m0_val['accuracy']*100:.2f}% ppl={m0_val['masked_token_perplexity']:.2f} "
        f"init_sha={m0_init['full_state_sha256'][:12]}"
    )
    del m0_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Execute four independent matched-budget runs (M1, M2, M3, M4)
    results_by_method: Dict[str, Dict] = {}
    training_history_by_method: Dict[str, List[Dict]] = {}
    all_train_rows: List[Dict] = []
    all_val_rows: List[Dict] = []
    audit_by_method: Dict[str, Dict] = {}
    compute_by_method: Dict[str, Dict] = {}
    transfer_by_method: Dict[str, Dict] = {}

    for method in MAIN_METHODS:
        print(f"\n==================== STAGE 5 RUN: {method} (seed={seed}) ====================")
        tcfg = build_config_from_yaml(raw_cfg, method=method, seed=seed)
        ckpt_dir = ckpt_root / method / f"seed{seed}"
        res = train_intermediate_mlm(
            cfg=tcfg,
            train_windows=train_windows,
            tokenizer=tokenizer,
            fixed_eval_records=fixed_eval_records,
            device=device,
            shuffled_causal_map=(m4_shuffled_map if method == "M4" else None),
            dev_strata_lookup=dev_strata_lookup,
            checkpoint_dir=ckpt_dir,
            dataset_hashes=dataset_hashes,
        )
        # Assert exact starting parameter equality with M0
        assert res["init_verification"]["full_state_sha256"] == m0_init["full_state_sha256"], (
            f"Starting weight mismatch for {method}!"
        )
        assert res["init_verification"]["encoder_state_sha256"] == m0_init["encoder_state_sha256"]

        # Free training model before verifying reload & transfer from disk
        del res["model"]
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        transfer_res = verify_checkpoint_and_downstream_transfer(
            checkpoint_dir=ckpt_dir,
            sample_records=fixed_eval_records,
            pad_token_id=int(tokenizer.pad_token_id),
            device=device,
        )
        assert transfer_res["full_state_sha256_match"], f"Checkpoint reload SHA mismatch for {method}"
        assert transfer_res["encoder_state_sha256_match"], f"Encoder reload SHA mismatch for {method}"
        assert transfer_res["encoder_updated_from_m0"], f"Encoder unchanged from M0 for {method}"
        assert not transfer_res["downstream_has_lm_head"], f"lm_head leaked into downstream classifier for {method}"
        assert transfer_res["encoder_transfer_max_abs_hidden_diff"] < 1e-6, (
            f"Encoder transfer hidden diff too large for {method}: {transfer_res['encoder_transfer_max_abs_hidden_diff']}"
        )
        print(
            f"[stage5:{method}] Verified reload & transfer: sha_ok=True, "
            f"max_hidden_diff={transfer_res['encoder_transfer_max_abs_hidden_diff']:.2e}"
        )

        results_by_method[method] = res
        training_history_by_method[method] = res["train_step_history"]
        all_train_rows.extend(res["train_step_history"])
        all_val_rows.extend(res["validation_history"])
        audit_by_method[method] = res["masking_audit"]
        compute_by_method[method] = res["compute_summary"]
        transfer_by_method[method] = transfer_res

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Strict cross-condition compute & fairness parity assertions
    ref_m1 = compute_by_method["M1"]
    ref_m2 = compute_by_method["M2"]
    parity_checks = {
        "all_equal_starting_weights_sha256": all(
            results_by_method[m]["init_verification"]["full_state_sha256"] == m0_init["full_state_sha256"]
            for m in MAIN_METHODS
        ),
        "all_equal_successful_updates": len({compute_by_method[m]["successful_updates"] for m in MAIN_METHODS}) == 1,
        "all_zero_skipped_updates": all(compute_by_method[m]["skipped_updates"] == 0 for m in MAIN_METHODS),
        "all_equal_exposure_order_sha256": all(
            compute_by_method[m]["exposure_order_sha256"] == ref_m1["exposure_order_sha256"]
            for m in MAIN_METHODS
        ),
        "all_equal_total_windows": len({compute_by_method[m]["total_windows_seen"] for m in MAIN_METHODS}) == 1,
        "all_equal_total_input_tokens": len({compute_by_method[m]["total_input_tokens"] for m in MAIN_METHODS}) == 1,
        "all_equal_total_eligible_tokens": len({compute_by_method[m]["total_eligible_tokens"] for m in MAIN_METHODS}) == 1,
        "all_equal_total_mlm_targets": len({compute_by_method[m]["total_mlm_targets"] for m in MAIN_METHODS}) == 1,
        "m2_m3_m4_equal_total_event_targets": len({compute_by_method[m]["total_event_targets"] for m in ("M2", "M3", "M4")}) == 1,
        "m2_m3_m4_equal_event_quota_sha256": all(
            compute_by_method[m]["event_quota_sha256"] == ref_m2["event_quota_sha256"]
            for m in ("M2", "M3", "M4")
        ),
        "m2_m3_m4_equal_non_event_positions_sha256": all(
            compute_by_method[m]["non_event_positions_sha256"] == ref_m2["non_event_positions_sha256"]
            for m in ("M2", "M3", "M4")
        ),
        "all_zero_masking_and_schema_violations": all(
            (
                audit_by_method[m]["special_token_violations"]
                + audit_by_method[m]["padding_violations"]
                + audit_by_method[m]["duplicate_position_violations"]
                + audit_by_method[m]["budget_violations"]
                + audit_by_method[m]["partial_trigger_violations"]
                + audit_by_method[m]["schema_leakage_violations"]
            ) == 0
            for m in MAIN_METHODS
        ),
        "m3_true_causal_enriched_over_m2_and_m4": (
            audit_by_method["M3"]["true_causal_target_share_pct"] > audit_by_method["M2"]["true_causal_target_share_pct"] + 5.0
            and audit_by_method["M3"]["true_causal_target_share_pct"] > audit_by_method["M4"]["true_causal_target_share_pct"] + 5.0
        ),
        "all_checkpoints_distinct_from_each_other": (
            len({transfer_by_method[m]["reloaded_encoder_state_sha256"] for m in MAIN_METHODS}) == 4
        ),
    }
    print("\n=== CROSS-CONDITION PARITY & FAIRNESS CHECKS ===")
    for k, v in parity_checks.items():
        print(f"  {k:48s}: {v}")
        assert v, f"Parity check failed: {k}"

    # 4. Write machine-readable CSVs and JSON manifests
    _write_csv(report_dir / "training_history.csv", all_train_rows)

    flat_val_rows: List[Dict] = []
    # Include M0 baseline row first
    m0_flat = {
        "method": "M0",
        "update": 0,
        "num_windows": m0_val["num_windows"],
        "num_targets": m0_val["num_targets"],
        "mean_ce": round(m0_val["mean_ce"], 6),
        "accuracy": round(m0_val["accuracy"], 6),
        "masked_token_perplexity": round(m0_val["masked_token_perplexity"], 4),
        "eval_seconds": m0_val["eval_seconds"],
    }
    for sname, svals in m0_val["stratified"].items():
        m0_flat[f"{sname}_n"] = svals["num_targets"]
        m0_flat[f"{sname}_ce"] = round(svals["mean_ce"], 6)
        m0_flat[f"{sname}_acc"] = round(svals["accuracy"], 6)
        m0_flat[f"{sname}_ppl"] = round(svals["masked_token_perplexity"], 4)
    flat_val_rows.append(m0_flat)

    for row in all_val_rows:
        fr = {
            "method": row["method"],
            "update": row["update"],
            "num_windows": row["num_windows"],
            "num_targets": row["num_targets"],
            "mean_ce": round(row["mean_ce"], 6),
            "accuracy": round(row["accuracy"], 6),
            "masked_token_perplexity": round(row["masked_token_perplexity"], 4),
            "eval_seconds": row["eval_seconds"],
        }
        for sname, svals in row["stratified"].items():
            fr[f"{sname}_n"] = svals["num_targets"]
            fr[f"{sname}_ce"] = round(svals["mean_ce"], 6)
            fr[f"{sname}_acc"] = round(svals["accuracy"], 6)
            fr[f"{sname}_ppl"] = round(svals["masked_token_perplexity"], 4)
        flat_val_rows.append(fr)
    _write_csv(report_dir / "mlm_validation_results.csv", flat_val_rows)

    audit_rows = [
        {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in audit_by_method[m].items()}
        for m in MAIN_METHODS
    ]
    _write_csv(report_dir / "training_masking_audit.csv", audit_rows)

    compute_rows = [compute_by_method[m] for m in MAIN_METHODS]
    _write_csv(report_dir / "compute_parity.csv", compute_rows)

    checkpoint_manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "base_checkpoint": base_ckpt,
        "seed": seed,
        "starting_full_state_sha256": m0_init["full_state_sha256"],
        "starting_encoder_state_sha256": m0_init["encoder_state_sha256"],
        "dataset_hashes": dataset_hashes,
        "checkpoints": {
            m: {
                "path": str(ckpt_root / m / f"seed{seed}"),
                "successful_updates": compute_by_method[m]["successful_updates"],
                "transfer_verification": transfer_by_method[m],
                "final_validation": results_by_method[m]["validation_history"][-1],
            }
            for m in MAIN_METHODS
        },
    }
    (report_dir / "checkpoint_manifest.json").write_text(
        json.dumps(checkpoint_manifest, indent=2), encoding="utf-8"
    )

    # 5. Generate all 7 figures
    figures: Dict[str, Dict[str, str]] = {}
    prof_summary_path = report_dir / "gpu_profiling_summary.json"
    gpu_prof_data = None
    if prof_summary_path.exists():
        gpu_prof_data = json.loads(prof_summary_path.read_text(encoding="utf-8"))
        figures["fig1_mlm_gpu_profiling"] = plot_fig1_mlm_gpu_profiling(
            gpu_prof_data["profiling_rows"],
            vram_total_mb=float(gpu_prof_data["vram_total_mb"]),
            out_dir=figures_dir,
        )

    figures["fig2_mlm_training_loss"] = plot_fig2_mlm_training_loss(
        training_history_by_method, out_dir=figures_dir
    )
    figures["fig3_mlm_validation_loss"] = plot_fig3_mlm_validation_loss(
        all_val_rows, m0_val=m0_val, out_dir=figures_dir
    )
    figures["fig4_mlm_validation_accuracy"] = plot_fig4_mlm_validation_accuracy(
        all_val_rows, m0_val=m0_val, out_dir=figures_dir
    )
    figures["fig5_training_masking_distributions"] = plot_fig5_training_masking_distributions(
        audit_by_method, out_dir=figures_dir
    )
    figures["fig6_runtime_and_resources"] = plot_fig6_runtime_and_resources(
        compute_by_method, out_dir=figures_dir
    )
    final_val_by_method = {m: results_by_method[m]["validation_history"][-1] for m in MAIN_METHODS}
    figures["fig7_stratified_mlm_validation"] = plot_fig7_stratified_mlm_validation(
        m0_val=m0_val, final_val_by_method=final_val_by_method, out_dir=figures_dir
    )

    # 6. Runtime projections for remaining campaign
    measured_4_mlm_sec = sum(
        compute_by_method[m]["total_wall_seconds"] + compute_by_method[m]["checkpoint_save_seconds"]
        for m in MAIN_METHODS
    )
    mean_1_mlm_min = (measured_4_mlm_sec / 4.0) / 60.0
    # Stage 4 measured durations from reports/stage4/summary.json
    stage4_e2e_min = 4.80
    stage4_frozen_min = 1.56
    runtime_projections = {
        "measured_4_mlm_runs_seed42_minutes": round(measured_4_mlm_sec / 60.0, 2),
        "measured_mean_1_mlm_run_minutes": round(mean_1_mlm_min, 2),
        "projected_12_mlm_runs_3seeds_minutes": round(12.0 * mean_1_mlm_min, 2),
        "projected_8_remaining_mlm_runs_seeds137_2026_minutes": round(8.0 * mean_1_mlm_min, 2),
        "projected_15_downstream_e2e_runs_minutes": round(15.0 * stage4_e2e_min, 2),
        "projected_15_downstream_frozen_probes_minutes": round(15.0 * stage4_frozen_min, 2),
        "projected_complete_remaining_campaign_e2e_only_minutes": round(
            8.0 * mean_1_mlm_min + 14.0 * stage4_e2e_min, 2
        ),
        "projected_complete_remaining_campaign_with_frozen_probes_minutes": round(
            8.0 * mean_1_mlm_min + 14.0 * stage4_e2e_min + 14.0 * stage4_frozen_min, 2
        ),
    }

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 5,
        "seed": seed,
        "base_checkpoint": base_ckpt,
        "device_name": device_name,
        "dataset_hashes": dataset_hashes,
        "m0_init_verification": m0_init,
        "m0_fixed_validation": m0_val,
        "gpu_profiling_summary": gpu_prof_data,
        "parity_checks": parity_checks,
        "compute_by_method": compute_by_method,
        "masking_audit_by_method": audit_by_method,
        "final_validation_by_method": final_val_by_method,
        "transfer_verification_by_method": transfer_by_method,
        "runtime_projections": runtime_projections,
        "figures": figures,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    total_elapsed = round(time.perf_counter() - t_all0, 3)
    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"scripts/run_stage5.py --config {args.config} --seed {seed}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_device": device_name,
        "total_elapsed_seconds": total_elapsed,
        "unresolved_errors": [],
        "outputs": {
            "summary_json": str(report_dir / "summary.json"),
            "gpu_profiling_csv": str(report_dir / "gpu_profiling.csv"),
            "training_history_csv": str(report_dir / "training_history.csv"),
            "mlm_validation_results_csv": str(report_dir / "mlm_validation_results.csv"),
            "training_masking_audit_csv": str(report_dir / "training_masking_audit.csv"),
            "compute_parity_csv": str(report_dir / "compute_parity.csv"),
            "checkpoint_manifest_json": str(report_dir / "checkpoint_manifest.json"),
            "checkpoints": {m: str(ckpt_root / m / f"seed{seed}") for m in MAIN_METHODS},
            "figures": figures,
        },
    }
    (report_dir / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"\n[run_stage5] Complete in {total_elapsed:.1f}s! Saved all Stage 5 artifacts to {report_dir}")


if __name__ == "__main__":
    main()
