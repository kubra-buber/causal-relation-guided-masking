"""Execute complete Stage 7 independent implementation audit, representation analysis, and diagnostic probes.

Strictly read-only with respect to Stages 1-6 artifacts and checkpoints.
Never accesses or evaluates held_out_eval.
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostic_probes import run_diagnostic_probes
from src.representation_analysis import run_representation_analysis
from src.stage7_audit import (
    audit_checkpoints_and_parameter_distances,
    audit_data_and_annotations,
    audit_downstream_model_and_gradients,
    audit_evaluation_and_prediction_agreement,
    audit_masking_and_exposure_concentration,
    audit_mlm_optimization,
)
from src.stage7_plotting import (
    plot_fig1_parameter_changes,
    plot_fig2_representation_similarity,
    plot_fig3_causal_vs_other_repr_diff,
    plot_fig4_pre_vs_post_finetuning_repr,
    plot_fig5_diagnostic_probes,
    plot_fig6_prediction_agreement,
    plot_fig7_masking_exposure_concentration,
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
    parser = argparse.ArgumentParser(description="Execute Stage 7 independent audit and representation analysis.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage7.yaml")
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    aud = cfg["audit"]
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    figures_dir = REPO_ROOT / cfg["outputs"]["figures_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    tokenizer = load_distilroberta_tokenizer(cfg["checkpoints"]["base_encoder"], add_prefix_space=True)
    stage5_cfg = yaml.safe_load((REPO_ROOT / inp["stage5_config_yaml"]).read_text(encoding="utf-8"))

    # Resolve checkpoint & prediction maps cleanly
    def _resolve_map(raw_map: Dict[str, str]) -> Dict[str, str]:
        out = {}
        for k, v in raw_map.items():
            if v == "distilroberta-base":
                out[k] = v
            else:
                out[k] = str(REPO_ROOT / v)
        return out

    mlm_map = _resolve_map(cfg["checkpoints"]["mlm_seed42"])
    frozen_map = _resolve_map(cfg["checkpoints"]["frozen_seed42"])
    ft_map = _resolve_map(cfg["checkpoints"]["finetuned_seed42"])
    preds_map = {
        "frozen": _resolve_map(cfg["predictions"]["frozen_seed42"]),
        "finetuned": _resolve_map(cfg["predictions"]["finetuned_seed42"]),
    }

    timings: Dict[str, float] = {}

    # 1. Section 4 — Data & Annotation Correctness Audit
    print("\n[stage7] 1/7 Auditing data, splits, MAVEN-ERE annotation semantics, and leakage...")
    ts = time.perf_counter()
    data_audit = audit_data_and_annotations(
        raw_train_jsonl=REPO_ROOT / inp["raw_train_jsonl"],
        splits_manifest_json=REPO_ROOT / inp["splits_manifest_json"],
        train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
        dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
        downstream_dir=REPO_ROOT / inp["downstream_dir"],
        stage6_event_preds_m3_path=REPO_ROOT / "reports/stage6/event_predictions/event_preds_M3_finetuned_seed42_dev.jsonl",
        tokenizer=tokenizer,
        seed=int(aud["seed"]),
        num_traced_relations=int(aud["num_traced_relations"]),
    )
    timings["section4_data_audit_sec"] = round(time.perf_counter() - ts, 2)
    print(
        f"  -> Disjoint={data_audit['split_disjointness']['all_disjoint']}, "
        f"reparse_mismatches={data_audit['reparse_50_docs_mismatches']}, "
        f"dev_label_errors={data_audit['dev_downstream_pair_verification']['label_mismatches_against_gold']} "
        f"({timings['section4_data_audit_sec']}s)"
    )

    # 2. Section 5 — Independent Masking Audit & Exposure Concentration
    print("\n[stage7] 2/7 Auditing masking invariants & reconstructing exact 500-update exposure concentration...")
    ts = time.perf_counter()
    masking_audit = audit_masking_and_exposure_concentration(
        train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
        train_windows_jsonl=REPO_ROOT / inp["train_windows_jsonl"],
        stage5_cfg=stage5_cfg,
        stage5_masking_audit_csv=REPO_ROOT / inp["stage5_masking_audit_csv"],
        tokenizer=tokenizer,
        spotcheck_windows=int(aud["masking_spotcheck_windows"]),
    )
    _write_csv(report_dir / "masking_exposure_analysis.csv", masking_audit["exposure_concentration_rows"])
    timings["section5_masking_audit_sec"] = round(time.perf_counter() - ts, 2)
    sat = masking_audit["window_causal_saturation_analysis"]
    print(
        f"  -> Zero invariant violations={masking_audit['all_invariants_zero_violations']}, "
        f"causal windows saturated by M3={sat['pct_causal_windows_fully_saturated_by_M3']}% "
        f"({sat['windows_where_causal_tokens_le_E']}/{sat['windows_with_any_causal_trigger']}) "
        f"({timings['section5_masking_audit_sec']}s)"
    )
    for r in masking_audit["exposure_concentration_rows"]:
        print(
            f"     {r['method']}: sha256_exact={r['reconstruct_matches_stage5_logged']} | "
            f"unique_causal_cov={r['unique_causal_pos_coverage_pct']}% | "
            f"always_selected={r['causal_pos_selected_every_exposure_pct']}% | "
            f"mean_cnt={r['causal_pos_mean_sel_count']:.2f} (p90={r['causal_pos_p90_sel_count']:.1f})"
        )

    # 3. Section 6 — Intermediate MLM Optimization Audit
    print("\n[stage7] 3/7 Auditing Stage 5 MLM training states & running read-only gradient diagnostic...")
    ts = time.perf_counter()
    mlm_opt_audit = audit_mlm_optimization(
        mlm_ckpt_map=mlm_map,
        train_windows_jsonl=REPO_ROOT / inp["train_windows_jsonl"],
        stage5_cfg=stage5_cfg,
        tokenizer=tokenizer,
        device=device,
    )
    timings["section6_mlm_opt_audit_sec"] = round(time.perf_counter() - ts, 2)
    dg = mlm_opt_audit["diagnostic_gradient_test"]
    print(
        f"  -> Identical starts={mlm_opt_audit['all_four_runs_identical_starting_weights']}, "
        f"loss_finite={dg['loss_is_finite']}, step_ok={dg['step_succeeded']}, "
        f"enc_delta_L2={dg['encoder_step_delta_l2']}, none_grads={dg['none_grad_params']} "
        f"({timings['section6_mlm_opt_audit_sec']}s)"
    )

    # 4. Sections 7 & 8 — Checkpoint Provenance, Transfer, and Parameter Distances
    print("\n[stage7] 4/7 Verifying all 15 checkpoints & computing layer-wise parameter distances...")
    ts = time.perf_counter()
    ckpt_param_audit = audit_checkpoints_and_parameter_distances(
        mlm_ckpt_map=mlm_map,
        frozen_ckpt_map=frozen_map,
        finetuned_ckpt_map=ft_map,
        stage5_manifest_path=REPO_ROOT / inp["stage5_checkpoint_manifest"],
        stage6_fairness_path=REPO_ROOT / inp["stage6_fairness_audit_json"],
        seed=int(aud["seed"]),
    )
    _write_csv(report_dir / "checkpoint_verification.csv", ckpt_param_audit["checkpoint_verification_rows"])
    _write_csv(report_dir / "parameter_distances.csv", ckpt_param_audit["parameter_distance_rows"])
    timings["section7_8_ckpt_param_sec"] = round(time.perf_counter() - ts, 2)
    print(f"  -> Checkpoint checks: {ckpt_param_audit['summary_checks']} ({timings['section7_8_ckpt_param_sec']}s)")
    for r in ckpt_param_audit["parameter_distance_rows"]:
        if r["group_name"] == "all_encoder" and (
            r["comparison_family"] in ("pre_ft_vs_m0", "ft_drift_from_init")
            or (r["model_a"], r["model_b"]) in (("M3", "M2"), ("M3", "M4"), ("M2", "M4"), ("FT_M3", "FT_M2"), ("FT_M3", "FT_M4"))
        ):
            print(
                f"     [{r['comparison_family']:18s}] {r['model_a']:5s} vs {r['model_b']:5s}: "
                f"rel_L2={r['rel_l2_diff']*100:.4f}% abs_L2={r['abs_l2_diff']:.3f} cos={r['cosine_similarity']:.6f}"
            )

    # 5. Sections 9 & 10 — Pre- and Post-Fine-Tuning Representation Analysis
    print("\n[stage7] 5/7 Running layer-wise representation analysis (Pre-FT & Post-FT, all 7 layers)...")
    ts = time.perf_counter()
    repr_audit = run_representation_analysis(
        mlm_ckpt_map=mlm_map,
        finetuned_ckpt_map=ft_map,
        downstream_dir=REPO_ROOT / inp["downstream_dir"],
        train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
        dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
        tokenizer=tokenizer,
        device=device,
        batch_size=int(aud["repr_batch_size"]),
        train_sample_windows=int(aud["repr_train_sample_windows"]),
        non_event_tokens_per_window=int(aud["repr_non_event_tokens_per_window"]),
        cka_max_samples=int(aud["repr_cka_max_samples"]),
        seed=int(aud["seed"]),
    )
    _write_csv(report_dir / "representation_similarity.csv", repr_audit["representation_similarity_rows"])
    timings["section9_10_repr_analysis_sec"] = round(time.perf_counter() - ts, 2)
    print(
        f"  -> Extracted dev ({repr_audit['dev_num_windows']} win, {repr_audit['dev_num_mentions']} mentions) "
        f"& train_sample ({repr_audit['train_sample_num_windows']} win) in {timings['section9_10_repr_analysis_sec']}s"
    )
    for r in repr_audit["representation_similarity_rows"]:
        if (
            r["split"] == "internal_dev"
            and int(r["layer"]) == 6
            and r["group"] in ("true_causal_trigger", "other_event_trigger")
            and (r["model_a"], r["model_b"]) in (("M3", "M0"), ("M2", "M0"), ("M3", "M2"), ("M3", "M4"), ("FT_M3", "FT_M2"), ("FT_M3", "FT_M4"), ("FT_M3", "M3"))
        ):
            print(
                f"     L6 {r['group']:19s} | {r['model_a']:5s} vs {r['model_b']:5s}: "
                f"cos={r['cosine_mean']:.4f} rel_L2={r['rel_l2_mean']*100:.2f}% CKA={r['linear_cka']:.4f}"
            )

    # 6. Section 11 — Diagnostic Probes (Causal Participation vs Causal Edge, Layer-wise)
    print("\n[stage7] 6/7 Running diagnostic linear probes (Participation L1-6 + Edge L2/4/6) across M0-M4...")
    ts = time.perf_counter()
    probes_audit = run_diagnostic_probes(
        mlm_ckpt_map=mlm_map,
        downstream_dir=REPO_ROOT / inp["downstream_dir"],
        train_parsed_jsonl=REPO_ROOT / inp["train_parsed_jsonl"],
        dev_parsed_jsonl=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
        stage6_frozen_group_fpr_csv=REPO_ROOT / inp["stage6_participant_group_fpr_csv"],
        stage6_frozen_dir_csv=REPO_ROOT / inp["stage6_directional_diagnostics_csv"],
        tokenizer=tokenizer,
        device=device,
        participation_layers=aud["probe_layers_participation"],
        pair_layers=aud["probe_layers_pair"],
        max_train_neg_per_pos=int(aud["probe_pair_max_train_neg_per_pos"]),
        c_reg=float(aud["probe_logreg_c"]),
        max_iter=int(aud["probe_logreg_max_iter"]),
        batch_size=int(aud["repr_batch_size"]),
        seed=int(aud["seed"]),
    )
    _write_csv(report_dir / "diagnostic_probe_results.csv", probes_audit["diagnostic_probe_rows"])
    timings["section11_diagnostic_probes_sec"] = round(time.perf_counter() - ts, 2)
    print(f"  -> Completed {len(probes_audit['diagnostic_probe_rows'])} probe evaluations in {timings['section11_diagnostic_probes_sec']}s")
    for fam in (
        "probe_A_participation_event_mean",
        "probe_B_edge_linear_participant_matched",
        "probe_B_edge_linear_reverse_direction",
    ):
        vals = [
            f"{r['condition']}={float(r['ap'])*100:.2f}%"
            if fam != "probe_B_edge_linear_reverse_direction"
            else f"{r['condition']}={float(r['dir_rank_acc'])*100:.2f}%"
            for r in probes_audit["diagnostic_probe_rows"]
            if r["probe_family"] == fam and int(r["layer"]) == 6
        ]
        print(f"     L6 {fam}: " + " | ".join(vals))

    # 7. Sections 12 & 13 — Downstream Code Audit, Recomputed Metrics & Prediction Agreement
    print("\n[stage7] 7/7 Auditing downstream model/gradients, recomputing Stage 6 metrics & prediction agreement...")
    ts = time.perf_counter()
    ds_grad_audit = audit_downstream_model_and_gradients(
        m3_mlm_ckpt=mlm_map["M3"],
        downstream_dir=REPO_ROOT / inp["downstream_dir"],
        tokenizer=tokenizer,
        device=device,
    )
    eval_audit = audit_evaluation_and_prediction_agreement(
        pred_paths_by_mode=preds_map,
        dev_gold_path=REPO_ROOT / inp["downstream_dir"] / "internal_dev_gold_event_pairs.jsonl",
        dev_parsed_path=REPO_ROOT / inp["internal_dev_parsed_jsonl"],
        stage6_baseline_csv=REPO_ROOT / inp["stage6_baseline_comparison_csv"],
        stage6_group_fpr_csv=REPO_ROOT / inp["stage6_participant_group_fpr_csv"],
        stage6_dir_csv=REPO_ROOT / inp["stage6_directional_diagnostics_csv"],
        bootstrap_resamples=int(aud["bootstrap_resamples"]),
        seed=int(aud["seed"]),
    )
    _write_csv(report_dir / "recomputed_metrics.csv", eval_audit["recomputed_metrics_rows"])
    _write_csv(report_dir / "prediction_agreement.csv", eval_audit["prediction_agreement_rows"])
    timings["section12_13_downstream_eval_sec"] = round(time.perf_counter() - ts, 2)
    print(
        f"  -> Recomputed exact match={eval_audit['all_recomputed_exact_match']}, "
        f"discrepancies={len(eval_audit['discrepancies'])}, "
        f"pooling_exact={ds_grad_audit['pooling_exact']}, "
        f"ft_none_grads={ds_grad_audit['finetune_encoder_params_with_none_grad']} "
        f"({timings['section12_13_downstream_eval_sec']}s)"
    )
    for r in eval_audit["prediction_agreement_rows"]:
        if (r["model_b"], r["model_a"]) in (("M3", "M2"), ("M3", "M4"), ("M2", "M4"), ("M1", "M0")):
            print(
                f"     [{r['mode']:9s}] {r['model_b']} vs {r['model_a']}: "
                f"r_logit={r['pearson_r_logits_all']:.4f}, topK_Jacc={r['pos_pred_jaccard_matched_topk']*100:.1f}%, "
                f"TP_turnover=+{r['b_tp_a_fn_dev_thr']}/-{r['a_tp_b_fn_dev_thr']} (topK: +{r['b_tp_a_fn_matched_topk']}/-{r['a_tp_b_fn_matched_topk']})"
            )

    # 8. Generate all 7 publication figures (PNG + PDF)
    print("\n[stage7] Generating 7 figures (PNG + PDF)...")
    ts = time.perf_counter()
    figures = {
        "fig1_parameter_changes": plot_fig1_parameter_changes(
            ckpt_param_audit["parameter_distance_rows"], figures_dir
        ),
        "fig2_representation_similarity": plot_fig2_representation_similarity(
            repr_audit["representation_similarity_rows"], figures_dir
        ),
        "fig3_causal_vs_other_repr_diff": plot_fig3_causal_vs_other_repr_diff(
            repr_audit["representation_similarity_rows"], figures_dir
        ),
        "fig4_pre_vs_post_finetuning_repr": plot_fig4_pre_vs_post_finetuning_repr(
            repr_audit["representation_similarity_rows"], figures_dir
        ),
        "fig5_diagnostic_probes": plot_fig5_diagnostic_probes(
            probes_audit["diagnostic_probe_rows"], figures_dir
        ),
        "fig6_prediction_agreement": plot_fig6_prediction_agreement(
            eval_audit["prediction_agreement_rows"], figures_dir
        ),
        "fig7_masking_exposure_concentration": plot_fig7_masking_exposure_concentration(
            masking_audit, figures_dir
        ),
    }
    timings["figures_sec"] = round(time.perf_counter() - ts, 2)

    # 9. Save master summary.json & execution_log.json
    total_sec = round(time.perf_counter() - t0, 2)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 7,
        "held_out_eval_accessed": False,
        "device_name": device_name,
        "total_elapsed_seconds": total_sec,
        "timings_seconds": timings,
        "data_and_annotation_audit": data_audit,
        "masking_and_exposure_audit": {
            "spotcheck_windows": masking_audit["spotcheck_windows"],
            "invariant_violations": masking_audit["invariant_violations"],
            "all_invariants_zero_violations": masking_audit["all_invariants_zero_violations"],
            "m4_doc_level_shuffle_audit": masking_audit["m4_doc_level_shuffle_audit"],
            "window_causal_saturation_analysis": masking_audit["window_causal_saturation_analysis"],
            "exposure_concentration_rows": masking_audit["exposure_concentration_rows"],
            "exposure_concentration_histograms": {
                m: masking_audit["exposure_concentration_details"][m]["causal_pos_selection_count_histogram"]
                for m in ("M1", "M2", "M3", "M4")
            },
        },
        "mlm_optimization_audit": mlm_opt_audit,
        "checkpoint_and_parameter_audit": {
            "summary_checks": ckpt_param_audit["summary_checks"],
            "transfer_checks": ckpt_param_audit["transfer_checks"],
            "all_encoder_parameter_distances": [
                r for r in ckpt_param_audit["parameter_distance_rows"] if r["group_name"] == "all_encoder"
            ],
        },
        "representation_analysis_summary": {
            "dev_num_windows": repr_audit["dev_num_windows"],
            "dev_num_mentions": repr_audit["dev_num_mentions"],
            "dev_num_non_event_tokens": repr_audit["dev_num_non_event_tokens"],
            "dev_group_counts": repr_audit["dev_group_counts"],
            "train_sample_num_windows": repr_audit["train_sample_num_windows"],
            "intermediate_epoch_checkpoints_available": repr_audit["intermediate_epoch_checkpoints_available"],
            "layer6_highlights": [
                r
                for r in repr_audit["representation_similarity_rows"]
                if r["split"] == "internal_dev"
                and int(r["layer"]) == 6
                and r["group"] in ("all_event_trigger", "true_causal_trigger", "other_event_trigger", "non_event_token")
            ],
        },
        "diagnostic_probes_summary": {
            "protocol": probes_audit["probe_protocol"],
            "rows": probes_audit["diagnostic_probe_rows"],
        },
        "downstream_implementation_audit": ds_grad_audit,
        "evaluation_and_agreement_audit": {
            "discrepancies": eval_audit["discrepancies"],
            "all_recomputed_exact_match": eval_audit["all_recomputed_exact_match"],
            "consistency_checks": eval_audit["consistency_checks"],
        },
        "figures": figures,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"scripts/run_stage7_audit.py --config {args.config}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": importlib.metadata.version("transformers"),
        "cuda_device": device_name,
        "held_out_eval_accessed": False,
        "total_elapsed_seconds": total_sec,
        "timings_seconds": timings,
        "unresolved_errors": eval_audit["discrepancies"],
        "outputs": {
            "summary_json": str(report_dir / "summary.json"),
            "checkpoint_verification_csv": str(report_dir / "checkpoint_verification.csv"),
            "parameter_distances_csv": str(report_dir / "parameter_distances.csv"),
            "representation_similarity_csv": str(report_dir / "representation_similarity.csv"),
            "masking_exposure_analysis_csv": str(report_dir / "masking_exposure_analysis.csv"),
            "diagnostic_probe_results_csv": str(report_dir / "diagnostic_probe_results.csv"),
            "prediction_agreement_csv": str(report_dir / "prediction_agreement.csv"),
            "recomputed_metrics_csv": str(report_dir / "recomputed_metrics.csv"),
            "figures": figures,
        },
    }
    (report_dir / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"\n[run_stage7_audit] Complete in {total_sec:.1f}s ({total_sec/60:.2f} min)!")


if __name__ == "__main__":
    main()
