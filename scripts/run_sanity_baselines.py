#!/usr/bin/env python3
"""Stage 3 Step C: Non-neural sanity-check baselines evaluated strictly on internal_dev.

Baselines:
  1. Always-negative (all logits = -10.0)
  2. Always-positive for all reachable candidate pairs (all logits = +10.0)
  3. L2-regularized class-balanced logistic regression trained ONLY on ``train`` using
     strictly inference-time positional/structural features (token distance, sentence
     distance, trigger order, relative window positions, trigger subword lengths — ZERO
     causal participation labels, relation types, or gold-derived features!).

Evaluated exclusively on ``internal_dev`` (NEVER ``held_out_eval``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.downstream_dataset import load_gold_event_pairs
from src.evaluation import (
    MentionPairPrediction,
    evaluate_event_level_predictions,
    evaluate_mention_level_predictions,
    paired_bootstrap_event_f1,
    select_best_threshold_on_dev,
)
from src.stage3_plotting import plot_stage3_fig5_sanity_baselines

FEATURE_NAMES: Tuple[str, ...] = (
    "is_forward",
    "same_sentence",
    "log1p_abs_token_dist",
    "log1p_abs_sent_dist",
    "signed_sent_dist_clipped",
    "src_rel_pos",
    "tgt_rel_pos",
    "src_trigger_len",
    "tgt_trigger_len",
)


def _extract_inference_features_and_labels(
    windows_path: Path,
    labels_path: Path,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, str, str, str, int]]]:
    """Build purely inference-time positional feature matrix X and binary labels y.

    Features depend ONLY on input sequence length, mention spans, and sentence IDs.
    """
    with windows_path.open("r", encoding="utf-8") as fw:
        win_rows = [json.loads(line) for line in fw if line.strip()]
    with labels_path.open("r", encoding="utf-8") as fl:
        lbl_rows = {d["window_id"]: d for d in (json.loads(line) for line in fl if line.strip())}

    feats: List[List[float]] = []
    ys: List[int] = []
    meta: List[Tuple[str, str, str, str, int]] = []  # (doc_id, src_eid, tgt_eid, pair_id, label)

    for w in win_rows:
        wid = w["window_id"]
        did = w["doc_id"]
        seq_denom = max(1.0, float(len(w["input_ids"]) - 1))
        spans = w["mention_spans"]
        sent_ids = w["mention_sent_ids"]
        psrc = w["pair_src_idx"]
        ptgt = w["pair_tgt_idx"]
        pids = w["pair_ids"]
        src_eids = w["pair_src_event_ids"]
        tgt_eids = w["pair_tgt_event_ids"]
        plabels = lbl_rows[wid]["pair_labels"]

        for i in range(len(psrc)):
            si = psrc[i]
            ti = ptgt[i]
            s_a, e_a = spans[si]
            s_b, e_b = spans[ti]
            sent_a = sent_ids[si]
            sent_b = sent_ids[ti]

            is_fwd = 1.0 if s_a < s_b else 0.0
            sent_diff = sent_b - sent_a
            abs_sent = abs(sent_diff)
            same_sent = 1.0 if abs_sent == 0 else 0.0
            if e_a <= s_b:
                abs_tok = s_b - e_a
            elif e_b <= s_a:
                abs_tok = s_a - e_b
            else:
                abs_tok = 0

            feats.append(
                [
                    is_fwd,
                    same_sent,
                    math.log1p(abs_tok),
                    math.log1p(abs_sent),
                    float(max(-10, min(10, sent_diff))) / 10.0,
                    s_a / seq_denom,
                    s_b / seq_denom,
                    float(e_a - s_a),
                    float(e_b - s_b),
                ]
            )
            lbl = int(plabels[i])
            ys.append(lbl)
            meta.append((did, src_eids[i], tgt_eids[i], pids[i], lbl))

    return np.asarray(feats, dtype=np.float64), np.asarray(ys, dtype=np.float64), meta


def _fit_class_weighted_logreg(
    X: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 1.0,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit standardized class-weighted L2 logistic regression on train via L-BFGS-B."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    Xs = (X - mean) / std

    n_pos = float(np.sum(y == 1.0))
    n_neg = float(np.sum(y == 0.0))
    pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    sample_w = np.where(y == 1.0, pos_weight, 1.0)
    norm_denom = float(np.sum(sample_w))

    d = Xs.shape[1]

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:d]
        b = params[d]
        z = np.clip(Xs @ w + b, -30.0, 30.0)
        # Numerically stable weighted BCE: log(1 + exp(z)) - y*z
        loss_vec = np.logaddexp(0.0, z) - y * z
        loss = float(np.dot(sample_w, loss_vec) / norm_denom) + 0.5 * l2_reg * float(np.dot(w, w)) / len(y)
        p = 1.0 / (1.0 + np.exp(-z))
        diff = sample_w * (p - y) / norm_denom
        grad_w = (Xs.T @ diff) + (l2_reg / len(y)) * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    w_opt = res.x[:d]
    b_opt = float(res.x[d])
    return w_opt, b_opt, mean, std


def _predict_logits(X: np.ndarray, w: np.ndarray, b: float, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    Xs = (X - mean) / std
    return Xs @ w + b


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 3 sanity-check baselines on internal_dev.")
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

    print("[sanity_baselines] Loading train & internal_dev inference features (held_out_eval untouched)...")
    X_train, y_train, _ = _extract_inference_features_and_labels(
        downstream_dir / "train_windows.jsonl",
        downstream_dir / "train_labels.jsonl",
    )
    X_dev, y_dev, dev_meta = _extract_inference_features_and_labels(
        downstream_dir / "internal_dev_windows.jsonl",
        downstream_dir / "internal_dev_labels.jsonl",
    )
    dev_gold = load_gold_event_pairs(downstream_dir / "internal_dev_gold_event_pairs.jsonl")
    print(f"[sanity_baselines] train pairs={len(y_train):,}, internal_dev pairs={len(y_dev):,}, gold event pairs={len(dev_gold):,}")

    # Fit Baseline 3 (distance + order logistic regression) STRICTLY on train
    print("[sanity_baselines] Fitting class-weighted L2 logistic regression on train...")
    w_opt, b_opt, f_mean, f_std = _fit_class_weighted_logreg(X_train, y_train, l2_reg=1.0)
    dev_lr_logits = _predict_logits(X_dev, w_opt, b_opt, f_mean, f_std)

    def _to_preds(logits_arr: np.ndarray) -> List[MentionPairPrediction]:
        return [
            MentionPairPrediction(
                doc_id=m[0],
                src_event_id=m[1],
                tgt_event_id=m[2],
                logit=float(lg),
                pair_id=m[3],
                gold_label=m[4],
            )
            for m, lg in zip(dev_meta, logits_arr)
        ]

    preds_neg = _to_preds(np.full(len(dev_meta), -10.0))
    preds_pos = _to_preds(np.full(len(dev_meta), +10.0))
    preds_lr = _to_preds(dev_lr_logits)

    # Select optimal threshold on internal_dev for LR baseline (demonstrating threshold utility!)
    thr_info = select_best_threshold_on_dev(
        preds_lr, dev_gold, split_name="internal_dev", aggregation="mean_logit"
    )
    best_thr = thr_info["best_threshold"]
    print(
        f"[sanity_baselines] LR internal_dev best threshold={best_thr:.4f} "
        f"(end-to-end F1={thr_info['best_end_to_end_f1']*100:.2f}%)"
    )

    configs_to_eval = [
        ("always_negative", "Always\nNegative", preds_neg, 0.50, "mean_logit"),
        ("always_positive_reachable", "Always\nPositive", preds_pos, 0.50, "mean_logit"),
        ("logreg_distance_order_thr05", "LogReg Dist+Ord\n(thr=0.50)", preds_lr, 0.50, "mean_logit"),
        (
            "logreg_distance_order_dev_thr",
            f"LogReg Dist+Ord\n(dev thr={best_thr:.2f})",
            preds_lr,
            best_thr,
            "mean_logit",
        ),
        (
            "logreg_distance_order_max_logit_diag",
            "LogReg Dist+Ord\n(max_logit, 0.50)",
            preds_lr,
            0.50,
            "max_logit",
        ),
    ]

    detailed_results: List[Dict] = []
    csv_rows: List[Dict] = []

    for bid, disp, preds, thr, agg in configs_to_eval:
        ev_res = evaluate_event_level_predictions(preds, dev_gold, threshold=thr, aggregation=agg)
        mp_res = evaluate_mention_level_predictions(preds, threshold=thr)
        e2e = ev_res["end_to_end"]
        cr = ev_res["candidate_restricted"]
        st_rec = ev_res["stratified_recall"]

        row = {
            "baseline_id": bid,
            "display_label": disp,
            "split": "internal_dev",
            "aggregation": agg,
            "threshold": thr,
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
            "mention_precision": mp_res["precision"],
            "mention_recall": mp_res["recall"],
            "mention_f1": mp_res["f1"],
            "mention_pr_auc_ap": mp_res["pr_auc_ap"],
            "e2e_recall_cause": st_rec["relation_CAUSE"]["end_to_end_recall"],
            "e2e_recall_precondition": st_rec["relation_PRECONDITION"]["end_to_end_recall"],
            "e2e_recall_within_sent": st_rec["within_sentence"]["end_to_end_recall"],
            "e2e_recall_cross_sent": st_rec["cross_sentence"]["end_to_end_recall"],
            "e2e_recall_single_mention": st_rec["single_mention_pair"]["end_to_end_recall"],
            "e2e_recall_multi_mention": st_rec["multi_mention_pair"]["end_to_end_recall"],
        }
        csv_rows.append(row)
        detailed_results.append({**row, "stratified_recall": st_rec})
        print(
            f"  [{bid}] ({agg}, thr={thr:.2f}): "
            f"E2E P={e2e['precision']*100:.2f}% R={e2e['recall']*100:.2f}% F1={e2e['f1']*100:.2f}% AP={e2e['pr_auc_ap']*100:.2f}% "
            f"(TP={e2e['tp']}, FP={e2e['fp']}, FN={e2e['fn']} [unreach={e2e['unreachable_gold_positives_fn']}], TN={e2e['tn']}) | "
            f"Cand F1={cr['f1']*100:.2f}% | Mention F1={mp_res['f1']*100:.2f}%"
        )

    baseline_csv = report_dir / "baseline_results.csv"
    pd.DataFrame(csv_rows).to_csv(baseline_csv, index=False)

    # Dry-run paired bootstrap utility on non-neural baselines (sanity check only, NOT neural model CIs)
    boot_cfg = cfg["downstream"]["bootstrap"]
    boot_demo = paired_bootstrap_event_f1(
        preds_model_a=preds_pos,
        preds_model_b=preds_lr,
        gold_event_pairs=dev_gold,
        threshold_a=0.50,
        threshold_b=best_thr,
        aggregation="mean_logit",
        num_resamples=int(boot_cfg["num_resamples"]),
        confidence_level=float(boot_cfg["confidence_level"]),
        seed=int(boot_cfg["seed"]),
    )

    # Plot Figure 5 (primary 4 mean_logit baselines)
    fig5_rows = [r for r in detailed_results if r["aggregation"] == "mean_logit"]
    fig5_paths = plot_stage3_fig5_sanity_baselines(fig5_rows, figures_dir)

    # Merge baseline outputs into reports/stage3/summary.json
    summary_path = report_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["sanity_baselines_internal_dev"] = {
        "evaluated_split": "internal_dev",
        "trained_split_for_logreg": "train",
        "logreg_features": list(FEATURE_NAMES),
        "logreg_standardized_weights": {
            name: round(float(val), 4) for name, val in zip(FEATURE_NAMES, w_opt)
        },
        "logreg_intercept": round(float(b_opt), 4),
        "dev_threshold_selection": thr_info,
        "results": detailed_results,
        "bootstrap_sanity_demo_lr_vs_always_pos": boot_demo,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    summary.setdefault("figures", {})["fig5_sanity_baselines"] = fig5_paths
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Update execution_log.json
    exec_log_path = report_dir / "execution_log.json"
    exec_log = json.loads(exec_log_path.read_text(encoding="utf-8")) if exec_log_path.exists() else {}
    exec_log["sanity_baselines_command"] = " ".join(sys.argv)
    exec_log["sanity_baselines_elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    exec_log.setdefault("outputs", {})["baseline_results_csv"] = str(baseline_csv)
    exec_log["outputs"].setdefault("figures", {})["fig5_sanity_baselines"] = fig5_paths
    exec_log_path.write_text(json.dumps(exec_log, indent=2), encoding="utf-8")

    print(f"[sanity_baselines] Saved baseline results & Fig 5 in {round(time.perf_counter() - t0, 3)}s.")


if __name__ == "__main__":
    main()
