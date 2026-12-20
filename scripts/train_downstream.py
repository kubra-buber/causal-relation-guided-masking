#!/usr/bin/env python3
"""Reusable Stage 4+ downstream causality trainer (M0 baseline & future M1-M4 conditions).

Supports:
  --mode full_m0_stage4 : Complete Stage 4 M0 campaign (mention cache verification,
                          economical frozen pos_weight screening, Frozen M0 checkpoint,
                          independent End-to-End Fine-Tuned M0 checkpoint, reload check,
                          error analysis, CSVs/JSONs, and 6 PNG+PDF figures).
  --mode frozen         : Train a single reusable frozen-encoder MLP probe for any encoder.
  --mode finetune       : Train a single reusable end-to-end classifier for any encoder.

Strictly uses ``train`` and ``internal_dev`` only (``held_out_eval`` is never accessed).
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_sanity_baselines import (
    _extract_inference_features_and_labels,
    _fit_class_weighted_logreg,
    _predict_logits,
)
from src.dataset import load_parsed_documents
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    DownstreamTrainConfig,
    build_frozen_mention_cache,
    compute_direction_stratified_recall_and_error_analysis,
    predict_from_mention_cache,
    predict_on_dataset,
    save_predictions_jsonl,
    set_all_seeds,
    train_end_to_end,
    train_frozen_probe_cached,
)
from src.evaluation import (
    MentionPairPrediction,
    evaluate_event_level_predictions,
    select_best_threshold_on_dev,
)
from src.stage4_plotting import (
    PALETTE,
    plot_stage4_fig1_gpu_profiling,
    plot_stage4_fig2_learning_curves,
    plot_stage4_fig3_baseline_comparison,
    plot_stage4_fig4_pr_curves,
    plot_stage4_fig5_stratified_recall,
    plot_stage4_fig6_error_analysis,
)
from src.tokenization import load_distilroberta_tokenizer


def _flatten_baseline_row(
    model_id: str,
    display_label: str,
    threshold_type: str,
    eval_res: Dict,
    mention_eval: Dict | None = None,
    extra: Dict | None = None,
) -> Dict:
    e2e = eval_res["end_to_end"]
    cr = eval_res["candidate_restricted"]
    row = {
        "model_id": model_id,
        "display_label": display_label,
        "split": "internal_dev",
        "aggregation": eval_res["aggregation"],
        "threshold_type": threshold_type,
        "threshold": eval_res["threshold"],
        "e2e_precision": e2e["precision"],
        "e2e_recall": e2e["recall"],
        "e2e_f1": e2e["f1"],
        "e2e_macro_f1": e2e["macro_f1"],
        "e2e_pr_auc_ap": e2e["pr_auc_ap"],
        "e2e_tp": e2e["tp"],
        "e2e_fp": e2e["fp"],
        "e2e_fn": e2e["fn"],
        "e2e_tn": e2e["tn"],
        "unreachable_fn": e2e["unreachable_gold_positives_fn"],
        "cand_precision": cr["precision"],
        "cand_recall": cr["recall"],
        "cand_f1": cr["f1"],
        "cand_pr_auc_ap": cr["pr_auc_ap"],
        "mention_f1": mention_eval["f1"] if mention_eval else None,
        "mention_pr_auc_ap": mention_eval["pr_auc_ap"] if mention_eval else None,
    }
    if extra:
        row.update(extra)
    return row


def _collect_stratified_recall_map(eval_res: Dict, dir_err: Dict) -> Dict[str, float]:
    out = {k: v["end_to_end_recall"] for k, v in eval_res["stratified_recall"].items()}
    for dk, dv in dir_err["direction_stratified_recall"].items():
        out[dk] = dv["end_to_end_recall"]
    return out


def _get_logreg_dev_predictions(ds_dir: Path, dev_gold) -> tuple[List[MentionPairPrediction], Dict, Dict]:
    """Recompute Stage 3 train-fitted LogReg predictions on internal_dev for exact PR/stratified comparison."""
    X_tr, y_tr, _ = _extract_inference_features_and_labels(
        ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl"
    )
    X_dv, _, dv_meta = _extract_inference_features_and_labels(
        ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl"
    )
    w, b, mu, sd = _fit_class_weighted_logreg(X_tr, y_tr, l2_reg=1.0)
    logits = _predict_logits(X_dv, w, b, mu, sd)
    preds = [
        MentionPairPrediction(doc_id=m[0], src_event_id=m[1], tgt_event_id=m[2], logit=float(lg), pair_id=m[3], gold_label=m[4])
        for m, lg in zip(dv_meta, logits)
    ]
    thr = select_best_threshold_on_dev(preds, dev_gold, split_name="internal_dev", aggregation="mean_logit")
    ev_def = evaluate_event_level_predictions(preds, dev_gold, threshold=0.50, aggregation="mean_logit")
    ev_tuned = evaluate_event_level_predictions(preds, dev_gold, threshold=thr["best_threshold"], aggregation="mean_logit")
    return preds, ev_def, ev_tuned


def main() -> None:
    parser = argparse.ArgumentParser(description="Train downstream DistilRoBERTa causality classifier.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage4.yaml")
    parser.add_argument("--mode", type=str, default="full_m0_stage4", choices=["full_m0_stage4", "frozen", "finetune"])
    parser.add_argument("--condition", type=str, default="M0")
    parser.add_argument("--encoder-checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument("--microbatch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    t_all0 = time.perf_counter()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_dir = REPO_ROOT / cfg["inputs"]["downstream_dir"]
    report_dir = args.output_dir if args.output_dir else (REPO_ROOT / cfg["outputs"]["report_dir"])
    figures_dir = report_dir / "figures"
    ckpt_root = REPO_ROOT / cfg["outputs"]["checkpoints_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    enc_ckpt = args.encoder_checkpoint or cfg["model"]["encoder_checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_distilroberta_tokenizer(enc_ckpt, add_prefix_space=True)
    pad_id = int(tokenizer.pad_token_id)

    print(f"[train_downstream] Device={device}, encoder={enc_ckpt}, mode={args.mode}")
    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_parsed = load_parsed_documents(REPO_ROOT / cfg["inputs"]["internal_dev_parsed_jsonl"])

    train_ds = DownstreamCausalityDataset(train_items, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)
    print(f"[train_downstream] Loaded train={len(train_ds)} windows, internal_dev={len(dev_ds)} windows (held_out_eval untouched).")

    # Single-mode reusable entry points for future M1-M4 runs
    if args.mode in ("frozen", "finetune"):
        seed = int(args.seed if args.seed is not None else cfg["finetuned_m0"]["seed"])
        pw = float(args.pos_weight if args.pos_weight is not None else 10.0)
        if args.mode == "frozen":
            f_cfg = cfg["frozen_m0"]
            tcfg = DownstreamTrainConfig(
                condition_name=args.condition,
                encoder_checkpoint=enc_ckpt,
                mode="frozen",
                seed=seed,
                mlp_hidden_size=int(cfg["model"]["mlp_hidden_size"]),
                mlp_dropout=float(cfg["model"]["mlp_dropout"]),
                pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
                microbatch_size=int(args.microbatch_size or f_cfg["batch_size"]),
                lr_head=float(f_cfg["lr_head"]),
                weight_decay=float(f_cfg["weight_decay"]),
                warmup_ratio=float(f_cfg["warmup_ratio"]),
                max_grad_norm=float(f_cfg["max_grad_norm"]),
                pos_weight=pw,
                epochs=int(args.epochs or f_cfg["epochs"]),
                early_stopping_patience=int(f_cfg["early_stopping_patience"]),
            )
            enc_model = EventCausalityClassifier(enc_ckpt, freeze_encoder=True, pretrained=True).to(device)
            tr_cache, _ = build_frozen_mention_cache(enc_model, train_ds, pad_id, device, batch_size=16, fp16=True)
            dv_cache, _ = build_frozen_mention_cache(enc_model, dev_ds, pad_id, device, batch_size=16, fp16=True)
            del enc_model
            res = train_frozen_probe_cached(
                tr_cache, dv_cache, dev_gold, tcfg, device, checkpoint_dir=ckpt_root / f"{args.condition}_frozen_seed{seed}"
            )
        else:
            e_cfg = cfg["finetuned_m0"]
            tcfg = DownstreamTrainConfig(
                condition_name=args.condition,
                encoder_checkpoint=enc_ckpt,
                mode="finetune",
                seed=seed,
                mlp_hidden_size=int(cfg["model"]["mlp_hidden_size"]),
                mlp_dropout=float(cfg["model"]["mlp_dropout"]),
                pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
                pair_head_grad_checkpoint=bool(cfg["model"]["pair_head_grad_checkpoint"]),
                encoder_gradient_checkpointing=bool(e_cfg["gradient_checkpointing"]),
                microbatch_size=int(args.microbatch_size or e_cfg["microbatch_size"]),
                grad_accum_steps=int(args.grad_accum_steps or e_cfg["grad_accum_steps"]),
                eval_batch_size=int(e_cfg["eval_batch_size"]),
                use_length_grouped_batching=bool(e_cfg["use_length_grouped_batching"]),
                lr_encoder=float(e_cfg["lr_encoder"]),
                lr_head=float(e_cfg["lr_head"]),
                weight_decay=float(e_cfg["weight_decay"]),
                warmup_ratio=float(e_cfg["warmup_ratio"]),
                scheduler=str(e_cfg["scheduler"]),
                max_grad_norm=float(e_cfg["max_grad_norm"]),
                pos_weight=pw,
                fp16=bool(e_cfg["fp16"]),
                epochs=int(args.epochs or e_cfg["epochs"]),
                early_stopping_patience=int(e_cfg["early_stopping_patience"]),
            )
            res = train_end_to_end(
                train_ds, dev_ds, dev_gold, pad_id, tcfg, device, checkpoint_dir=ckpt_root / f"{args.condition}_finetuned_seed{seed}"
            )
        save_predictions_jsonl(res["best_dev_predictions"], report_dir / f"predictions_{args.condition}_{args.mode}_seed{seed}_dev.jsonl")
        print(f"[train_downstream] Finished {args.condition} ({args.mode}, seed={seed}): best dev F1={res['best_dev_e2e_f1_tuned']*100:.2f}%")
        return

    # =========================================================================
    # Full Stage 4 M0 Baseline Pipeline (Mode A Frozen + pos_weight Screen + Mode B Fine-Tuned)
    # =========================================================================
    seed = int(args.seed if args.seed is not None else cfg["finetuned_m0"]["seed"])

    # Step 1: Extract & cache frozen M0 contextual mention embeddings + verify numerical equivalence!
    print("[stage4_m0] Step 1: Extracting frozen DistilRoBERTa-base mention embeddings & verifying cache...")
    set_all_seeds(seed)
    frozen_enc = EventCausalityClassifier(
        encoder_checkpoint=enc_ckpt,
        mlp_hidden_size=int(cfg["model"]["mlp_hidden_size"]),
        mlp_dropout=0.0,
        freeze_encoder=True,
        pretrained=True,
    ).to(device)
    tr_cache, tr_cache_sec = build_frozen_mention_cache(frozen_enc, train_ds, pad_id, device, batch_size=16, fp16=True)
    dv_cache, dv_cache_sec = build_frozen_mention_cache(frozen_enc, dev_ds, pad_id, device, batch_size=16, fp16=True)

    # Verify cached vs online equivalence on first 10 dev windows
    sub_dev_ds = DownstreamCausalityDataset(dev_items[:10], include_labels=True)
    online_p, _ = predict_on_dataset(frozen_enc, sub_dev_ds, pad_id, device, batch_size=4, fp16=True)
    cached_p, _ = predict_from_mention_cache(frozen_enc, dv_cache[:10], device, batch_size=10)
    max_cache_diff = max(abs(a.logit - b.logit) for a, b in zip(online_p, cached_p))
    assert max_cache_diff < 5e-3, f"Cache vs online mismatch too large: {max_cache_diff}"
    print(
        f"[stage4_m0] Frozen mention cache built (train={tr_cache_sec:.2f}s, dev={dv_cache_sec:.2f}s; "
        f"verified online vs cached max |Δlogit|={max_cache_diff:.2e})."
    )
    del frozen_enc
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 2: Screen pos_weight in {5.0, 10.0, 39.6737} via economical Frozen M0 probe!
    f_cfg = cfg["frozen_m0"]
    screen_weights = [float(w) for w in cfg["imbalance"]["screen_pos_weights"]]
    screen_results: List[Dict] = []
    frozen_runs: Dict[float, Dict] = {}

    print(f"[stage4_m0] Step 2: Screening pos_weight={screen_weights} via Frozen M0 MLP probe...")
    for pw in screen_weights:
        tcfg_f = DownstreamTrainConfig(
            condition_name="M0_frozen",
            encoder_checkpoint=enc_ckpt,
            mode="frozen",
            seed=seed,
            mlp_hidden_size=int(cfg["model"]["mlp_hidden_size"]),
            mlp_dropout=float(cfg["model"]["mlp_dropout"]),
            pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
            microbatch_size=int(f_cfg["batch_size"]),
            lr_head=float(f_cfg["lr_head"]),
            weight_decay=float(f_cfg["weight_decay"]),
            warmup_ratio=float(f_cfg["warmup_ratio"]),
            max_grad_norm=float(f_cfg["max_grad_norm"]),
            pos_weight=pw,
            epochs=int(f_cfg["epochs"]),
            early_stopping_patience=int(f_cfg["early_stopping_patience"]),
        )
        f_res = train_frozen_probe_cached(tr_cache, dv_cache, dev_gold, tcfg_f, device, checkpoint_dir=None)
        frozen_runs[pw] = f_res
        ev_d = f_res["best_eval_default"]["end_to_end"]
        ev_t = f_res["best_eval_tuned"]["end_to_end"]
        screen_results.append(
            {
                "pos_weight": pw,
                "best_epoch": f_res["best_epoch"],
                "best_threshold": f_res["best_threshold"],
                "dev_e2e_f1_thr05": ev_d["f1"],
                "dev_e2e_f1_tuned": ev_t["f1"],
                "dev_e2e_prec_tuned": ev_t["precision"],
                "dev_e2e_rec_tuned": ev_t["recall"],
                "dev_e2e_ap": ev_t["pr_auc_ap"],
                "train_seconds": f_res["total_train_seconds"],
            }
        )
        print(
            f"  [Frozen M0, pos_weight={pw:.2f}] ep={f_res['best_epoch']} | "
            f"F1(0.5)={ev_d['f1']*100:.2f}% F1(thr={f_res['best_threshold']:.2f})={ev_t['f1']*100:.2f}% "
            f"(P={ev_t['precision']*100:.1f}%, R={ev_t['recall']*100:.1f}%) AP={ev_t['pr_auc_ap']*100:.2f}% ({f_res['total_train_seconds']:.1f}s)"
        )

    # Select winning pos_weight strictly on internal_dev (end-to-end tuned F1, tie-break by AP)
    best_screen = max(screen_results, key=lambda r: (round(r["dev_e2e_f1_tuned"], 5), r["dev_e2e_ap"]))
    selected_pw = float(args.pos_weight if args.pos_weight is not None else best_screen["pos_weight"])
    print(f"[stage4_m0] Selected pos_weight={selected_pw} strictly from internal_dev frozen screening.")

    # Save best Frozen M0 checkpoint & predictions
    frozen_best = frozen_runs[selected_pw]
    frozen_ckpt_dir = ckpt_root / f"frozen_seed{seed}"
    frozen_best["model"].save_checkpoint(
        frozen_ckpt_dir,
        extra_metadata={
            "train_config": frozen_best["config"],
            "best_epoch": frozen_best["best_epoch"],
            "best_threshold": frozen_best["best_threshold"],
            "best_dev_e2e_f1_tuned": frozen_best["best_dev_e2e_f1_tuned"],
            "selected_pos_weight": selected_pw,
        },
    )
    frozen_preds_path = report_dir / f"predictions_m0_frozen_seed{seed}_dev.jsonl"
    save_predictions_jsonl(frozen_best["best_dev_predictions"], frozen_preds_path)

    # Free frozen models & cache before end-to-end GPU run
    for fr in frozen_runs.values():
        fr["model"] = None
    del tr_cache, dv_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 3: Independent End-to-End Fine-Tuned M0 training (initialized fresh from distilroberta-base!)
    e_cfg = cfg["finetuned_m0"]
    e2e_cfg = DownstreamTrainConfig(
        condition_name="M0_finetuned",
        encoder_checkpoint=enc_ckpt,
        mode="finetune",
        seed=seed,
        mlp_hidden_size=int(cfg["model"]["mlp_hidden_size"]),
        mlp_dropout=float(cfg["model"]["mlp_dropout"]),
        pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
        pair_head_grad_checkpoint=bool(cfg["model"]["pair_head_grad_checkpoint"]),
        encoder_gradient_checkpointing=bool(e_cfg["gradient_checkpointing"]),
        microbatch_size=int(args.microbatch_size or e_cfg["microbatch_size"]),
        grad_accum_steps=int(args.grad_accum_steps or e_cfg["grad_accum_steps"]),
        eval_batch_size=int(e_cfg["eval_batch_size"]),
        use_length_grouped_batching=bool(e_cfg["use_length_grouped_batching"]),
        lr_encoder=float(e_cfg["lr_encoder"]),
        lr_head=float(e_cfg["lr_head"]),
        weight_decay=float(e_cfg["weight_decay"]),
        warmup_ratio=float(e_cfg["warmup_ratio"]),
        scheduler=str(e_cfg["scheduler"]),
        max_grad_norm=float(e_cfg["max_grad_norm"]),
        pos_weight=selected_pw,
        fp16=bool(e_cfg["fp16"]),
        epochs=int(args.epochs or e_cfg["epochs"]),
        early_stopping_patience=int(e_cfg["early_stopping_patience"]),
    )

    finetuned_ckpt_dir = ckpt_root / f"finetuned_seed{seed}"
    print(
        f"[stage4_m0] Step 3: Training independent End-to-End Fine-Tuned M0 "
        f"(bs={e2e_cfg.microbatch_size}x{e2e_cfg.grad_accum_steps}, pos_weight={selected_pw}, epochs={e2e_cfg.epochs})..."
    )
    e2e_res = train_end_to_end(
        train_dataset=train_ds,
        dev_dataset=dev_ds,
        dev_gold_pairs=dev_gold,
        pad_token_id=pad_id,
        cfg=e2e_cfg,
        device=device,
        checkpoint_dir=finetuned_ckpt_dir,
    )
    finetuned_preds_path = report_dir / f"predictions_m0_finetuned_seed{seed}_dev.jsonl"
    save_predictions_jsonl(e2e_res["best_dev_predictions"], finetuned_preds_path)

    # Step 4: Verify exact checkpoint reload equivalence on saved Fine-Tuned M0
    e2e_res["model"] = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    reloaded_m, rel_meta = EventCausalityClassifier.load_checkpoint(finetuned_ckpt_dir, device=device)
    rel_preds, rel_eval_sec = predict_on_dataset(
        reloaded_m, dev_ds, pad_token_id=pad_id, device=device, batch_size=e2e_cfg.eval_batch_size, fp16=e2e_cfg.fp16
    )
    max_reload_diff = max(abs(a.logit - b.logit) for a, b in zip(e2e_res["best_dev_predictions"], rel_preds))
    assert max_reload_diff < 1e-3, f"Checkpoint reload prediction mismatch: {max_reload_diff}"
    print(f"[stage4_m0] Verified Fine-Tuned M0 checkpoint reload: max |Δlogit|={max_reload_diff:.2e} ({rel_eval_sec:.2f}s).")
    del reloaded_m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Step 5: Extended stratified recall (incl. forward/backward order) & FP/FN error analysis
    print("[stage4_m0] Step 4: Computing stratified recall, error analysis, and Stage 3 baseline comparison...")
    lr_preds, lr_eval_def, lr_eval_tuned = _get_logreg_dev_predictions(ds_dir, dev_gold)
    lr_dir_err = compute_direction_stratified_recall_and_error_analysis(
        lr_preds, dev_gold, dev_parsed, threshold=lr_eval_tuned["threshold"], aggregation="mean_logit"
    )
    frozen_dir_err = compute_direction_stratified_recall_and_error_analysis(
        frozen_best["best_dev_predictions"], dev_gold, dev_parsed, threshold=frozen_best["best_threshold"], aggregation="mean_logit"
    )
    e2e_dir_err = compute_direction_stratified_recall_and_error_analysis(
        e2e_res["best_dev_predictions"],
        dev_gold,
        dev_parsed,
        threshold=e2e_res["best_threshold"],
        aggregation="mean_logit",
        sample_size=int(cfg["evaluation"]["error_analysis_sample_size"]),
    )

    # Save training_history.csv
    hist_rows = []
    for h in frozen_best["history"]:
        hist_rows.append({"model": "M0_frozen", "pos_weight": selected_pw, **h})
    for h in e2e_res["history"]:
        hist_rows.append({"model": "M0_finetuned", "pos_weight": selected_pw, **h})
    pd.DataFrame(hist_rows).to_csv(report_dir / "training_history.csv", index=False)

    # Save baseline_results.csv (Stage 3 non-neural + Frozen M0 + Fine-tuned M0 at default 0.50 & dev-tuned thr)
    s3_base = pd.read_csv(REPO_ROOT / "reports/stage3/baseline_results.csv")
    always_neg = s3_base[s3_base["baseline_id"] == "always_negative"].iloc[0]
    always_pos = s3_base[s3_base["baseline_id"] == "always_positive_reachable"].iloc[0]

    baseline_table = [
        {
            "model_id": "always_negative",
            "display_label": "Always\nNegative",
            "split": "internal_dev",
            "aggregation": "mean_logit",
            "threshold_type": "default_0.50",
            "threshold": 0.50,
            "e2e_precision": float(always_neg["e2e_precision"]),
            "e2e_recall": float(always_neg["e2e_recall"]),
            "e2e_f1": float(always_neg["e2e_f1"]),
            "e2e_macro_f1": float(always_neg["e2e_macro_f1"]),
            "e2e_pr_auc_ap": float(always_neg["e2e_pr_auc_ap"]),
            "e2e_tp": int(always_neg["e2e_tp"]),
            "e2e_fp": int(always_neg["e2e_fp"]),
            "e2e_fn": int(always_neg["e2e_fn"]),
            "e2e_tn": int(always_neg["e2e_tn"]),
            "unreachable_fn": int(always_neg["unreachable_fn"]),
            "cand_precision": float(always_neg["cand_precision"]),
            "cand_recall": float(always_neg["cand_recall"]),
            "cand_f1": float(always_neg["cand_f1"]),
            "cand_pr_auc_ap": float(always_neg["cand_pr_auc_ap"]),
            "mention_f1": float(always_neg["mention_f1"]),
            "mention_pr_auc_ap": float(always_neg["mention_pr_auc_ap"]),
        },
        {
            "model_id": "always_positive",
            "display_label": "Always\nPositive",
            "split": "internal_dev",
            "aggregation": "mean_logit",
            "threshold_type": "default_0.50",
            "threshold": 0.50,
            "e2e_precision": float(always_pos["e2e_precision"]),
            "e2e_recall": float(always_pos["e2e_recall"]),
            "e2e_f1": float(always_pos["e2e_f1"]),
            "e2e_macro_f1": float(always_pos["e2e_macro_f1"]),
            "e2e_pr_auc_ap": float(always_pos["e2e_pr_auc_ap"]),
            "e2e_tp": int(always_pos["e2e_tp"]),
            "e2e_fp": int(always_pos["e2e_fp"]),
            "e2e_fn": int(always_pos["e2e_fn"]),
            "e2e_tn": int(always_pos["e2e_tn"]),
            "unreachable_fn": int(always_pos["unreachable_fn"]),
            "cand_precision": float(always_pos["cand_precision"]),
            "cand_recall": float(always_pos["cand_recall"]),
            "cand_f1": float(always_pos["cand_f1"]),
            "cand_pr_auc_ap": float(always_pos["cand_pr_auc_ap"]),
            "mention_f1": float(always_pos["mention_f1"]),
            "mention_pr_auc_ap": float(always_pos["mention_pr_auc_ap"]),
        },
        _flatten_baseline_row("logreg_dist_ord_thr05", "LogReg Dist+Ord\n(thr=0.50)", "default_0.50", lr_eval_def),
        _flatten_baseline_row("logreg_dist_ord_dev_thr", f"LogReg Dist+Ord\n(thr={lr_eval_tuned['threshold']:.2f})", "dev_tuned", lr_eval_tuned),
        _flatten_baseline_row(
            "m0_frozen_thr05",
            "Frozen M0\n(thr=0.50)",
            "default_0.50",
            frozen_best["best_eval_default"],
            frozen_best["best_dev_mention_eval_default"],
        ),
        _flatten_baseline_row(
            "m0_frozen_dev_thr",
            f"Frozen M0\n(thr={frozen_best['best_threshold']:.2f})",
            "dev_tuned",
            frozen_best["best_eval_tuned"],
            frozen_best["best_dev_mention_eval_tuned"],
        ),
        _flatten_baseline_row(
            "m0_finetuned_thr05",
            "Fine-tuned M0\n(thr=0.50)",
            "default_0.50",
            e2e_res["best_eval_default"],
            e2e_res["best_dev_mention_eval_default"],
        ),
        _flatten_baseline_row(
            "m0_finetuned_dev_thr",
            f"Fine-tuned M0\n(thr={e2e_res['best_threshold']:.2f})",
            "dev_tuned",
            e2e_res["best_eval_tuned"],
            e2e_res["best_dev_mention_eval_tuned"],
        ),
    ]
    pd.DataFrame(baseline_table).to_csv(report_dir / "baseline_results.csv", index=False)

    # Save stratified_results.csv
    strat_rows = []
    for m_name, ev_r, de_r in [
        ("logreg_dist_ord_dev_thr", lr_eval_tuned, lr_dir_err),
        ("m0_frozen_dev_thr", frozen_best["best_eval_tuned"], frozen_dir_err),
        ("m0_finetuned_dev_thr", e2e_res["best_eval_tuned"], e2e_dir_err),
    ]:
        for k, v in ev_r["stratified_recall"].items():
            strat_rows.append({"model": m_name, "stratum": k, **v})
        for k, v in de_r["direction_stratified_recall"].items():
            strat_rows.append({"model": m_name, "stratum": k, **v})
    pd.DataFrame(strat_rows).to_csv(report_dir / "stratified_results.csv", index=False)

    # Save error_analysis.json
    error_payload = {
        "model": "m0_finetuned_seed42",
        "split": "internal_dev",
        "threshold": e2e_res["best_threshold"],
        "aggregation": "mean_logit",
        **e2e_dir_err,
    }
    (report_dir / "error_analysis.json").write_text(
        json.dumps(error_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Step 6: Generate all 6 Stage 4 figures (PNG + PDF)
    print(f"[stage4_m0] Step 5: Generating Stage 4 figures in {figures_dir}...")
    prof_summary_path = report_dir / "gpu_profiling_summary.json"
    prof_summary = json.loads(prof_summary_path.read_text(encoding="utf-8")) if prof_summary_path.exists() else None
    figures: Dict[str, Dict[str, str]] = {}
    if prof_summary is not None:
        figures["fig1_gpu_profiling"] = plot_stage4_fig1_gpu_profiling(
            prof_summary["profiling_rows"], prof_summary["vram_total_mb"], figures_dir
        )
    figures["fig2_learning_curves"] = plot_stage4_fig2_learning_curves(
        frozen_best["history"], e2e_res["history"], figures_dir
    )
    fig3_rows = [
        r
        for r in baseline_table
        if r["model_id"]
        in {
            "always_positive",
            "logreg_dist_ord_dev_thr",
            "m0_frozen_thr05",
            "m0_frozen_dev_thr",
            "m0_finetuned_thr05",
            "m0_finetuned_dev_thr",
        }
    ]
    figures["fig3_baseline_comparison"] = plot_stage4_fig3_baseline_comparison(fig3_rows, figures_dir)
    figures["fig4_pr_curves"] = plot_stage4_fig4_pr_curves(
        [
            ("LogReg Dist+Ord (Stage 3)", lr_preds, lr_eval_tuned["end_to_end"]["pr_auc_ap"], PALETTE["gray"]),
            ("Frozen M0 (MLP Probe)", frozen_best["best_dev_predictions"], frozen_best["best_eval_tuned"]["end_to_end"]["pr_auc_ap"], PALETTE["teal"]),
            ("Fine-Tuned M0 (End-to-End)", e2e_res["best_dev_predictions"], e2e_res["best_eval_tuned"]["end_to_end"]["pr_auc_ap"], PALETTE["orange"]),
        ],
        gold_event_pairs=dev_gold,
        recall_ceiling=e2e_res["best_eval_tuned"]["end_to_end_recall_ceiling"],
        out_dir=figures_dir,
    )
    figures["fig5_stratified_recall"] = plot_stage4_fig5_stratified_recall(
        [
            ("LogReg Dist+Ord (dev thr)", _collect_stratified_recall_map(lr_eval_tuned, lr_dir_err), PALETTE["gray"]),
            ("Frozen M0 (dev thr)", _collect_stratified_recall_map(frozen_best["best_eval_tuned"], frozen_dir_err), PALETTE["teal"]),
            ("Fine-Tuned M0 (dev thr)", _collect_stratified_recall_map(e2e_res["best_eval_tuned"], e2e_dir_err), PALETTE["orange"]),
        ],
        out_dir=figures_dir,
    )
    figures["fig6_error_analysis"] = plot_stage4_fig6_error_analysis(e2e_dir_err, figures_dir)

    # Save summary.json & execution_log.json
    ds_manifest = json.loads((REPO_ROOT / cfg["inputs"]["manifest_path"]).read_text(encoding="utf-8"))
    total_elapsed = round(time.perf_counter() - t_all0, 3)

    # Actual wall-clock cost projections from measured full M0 runs (explicitly labeled as projections!)
    actual_frozen_sec = tr_cache_sec + dv_cache_sec + frozen_best["total_train_seconds"]
    actual_e2e_sec = e2e_res["total_train_seconds"]

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": 4,
        "encoder_checkpoint": enc_ckpt,
        "dataset_manifest_sha256": {
            sp: {fk: fv["sha256"] for fk, fv in ds_manifest["splits"][sp]["files"].items()}
            for sp in ("train", "internal_dev", "held_out_eval")
        },
        "gpu_profiling": prof_summary,
        "frozen_mention_cache_verification": {
            "train_cache_seconds": round(tr_cache_sec, 3),
            "dev_cache_seconds": round(dv_cache_sec, 3),
            "online_vs_cached_max_abs_logit_diff": float(max_cache_diff),
        },
        "pos_weight_screening_internal_dev": {
            "screened_weights": screen_results,
            "selected_pos_weight": selected_pw,
        },
        "frozen_m0": {
            "checkpoint_dir": str(frozen_ckpt_dir),
            "predictions_path": str(frozen_preds_path),
            "config": frozen_best["config"],
            "best_epoch": frozen_best["best_epoch"],
            "best_threshold": frozen_best["best_threshold"],
            "total_train_seconds": frozen_best["total_train_seconds"],
            "total_including_cache_seconds": round(actual_frozen_sec, 3),
            "eval_default_050": frozen_best["best_eval_default"],
            "eval_dev_tuned": frozen_best["best_eval_tuned"],
            "direction_stratified_recall": frozen_dir_err["direction_stratified_recall"],
            "history": frozen_best["history"],
        },
        "finetuned_m0": {
            "checkpoint_dir": str(finetuned_ckpt_dir),
            "predictions_path": str(finetuned_preds_path),
            "reload_verification_max_abs_logit_diff": float(max_reload_diff),
            "config": e2e_res["config"],
            "best_epoch": e2e_res["best_epoch"],
            "best_threshold": e2e_res["best_threshold"],
            "total_train_seconds": e2e_res["total_train_seconds"],
            "peak_allocated_mb": e2e_res["peak_allocated_mb"],
            "peak_reserved_mb": e2e_res["peak_reserved_mb"],
            "nonfinite_skips": e2e_res["nonfinite_skips"],
            "eval_default_050": e2e_res["best_eval_default"],
            "eval_dev_tuned": e2e_res["best_eval_tuned"],
            "direction_stratified_recall": e2e_dir_err["direction_stratified_recall"],
            "history": e2e_res["history"],
        },
        "error_analysis_summary": {
            "false_positive_category_counts": e2e_dir_err["false_positive_category_counts"],
            "false_negative_category_counts": e2e_dir_err["false_negative_category_counts"],
        },
        "measured_run_wallclock_projections": {
            "measured_1_frozen_m0_run_minutes": round(actual_frozen_sec / 60.0, 2),
            "measured_1_finetuned_m0_run_minutes": round(actual_e2e_sec / 60.0, 2),
            "projected_3_m0_e2e_seeds_minutes": round(3.0 * actual_e2e_sec / 60.0, 2),
            "projected_15_e2e_downstream_runs_minutes": round(15.0 * actual_e2e_sec / 60.0, 2),
            "projected_15_frozen_probes_minutes": round(15.0 * actual_frozen_sec / 60.0, 2),
        },
        "baseline_comparison_table": baseline_table,
        "figures": figures,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": importlib.metadata.version("transformers"),
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "total_elapsed_seconds": total_elapsed,
        "unresolved_errors": [],
        "outputs": {
            "summary_json": str(report_dir / "summary.json"),
            "gpu_profiling_csv": str(report_dir / "gpu_profiling.csv"),
            "training_history_csv": str(report_dir / "training_history.csv"),
            "baseline_results_csv": str(report_dir / "baseline_results.csv"),
            "stratified_results_csv": str(report_dir / "stratified_results.csv"),
            "error_analysis_json": str(report_dir / "error_analysis.json"),
            "frozen_checkpoint": str(frozen_ckpt_dir),
            "finetuned_checkpoint": str(finetuned_ckpt_dir),
            "frozen_predictions": str(frozen_preds_path),
            "finetuned_predictions": str(finetuned_preds_path),
            "figures": figures,
        },
    }
    (report_dir / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"[stage4_m0] Completed all Stage 4 M0 experiments & artifacts in {total_elapsed:.1f}s -> {report_dir}")


if __name__ == "__main__":
    main()
