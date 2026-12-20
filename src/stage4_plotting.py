"""Publication-ready Stage 4 figures (GPU profiling, M0 learning curves, PR curves, error analysis)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.downstream_dataset import GoldEventPair
from src.evaluation import MentionPairPrediction, aggregate_mention_predictions_to_event_pairs

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.6,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

PALETTE = {
    "navy": "#1b365d",
    "blue": "#1f77b4",
    "light_blue": "#7fb3d5",
    "teal": "#2a9d8f",
    "orange": "#e76f51",
    "amber": "#e9c46a",
    "crimson": "#c1121f",
    "gray": "#6c757d",
    "purple": "#6d597a",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def plot_stage4_fig1_gpu_profiling(prof_rows: Sequence[Dict], vram_total_mb: float, out_dir: Path) -> Dict[str, str]:
    """Figure 1: Peak CUDA memory and throughput vs microbatch size (dynamic vs length-grouped)."""
    dyn = sorted([r for r in prof_rows if r["batching_mode"] == "dynamic_shuffle"], key=lambda r: r["microbatch_size"])
    lg = sorted([r for r in prof_rows if r["batching_mode"] == "length_grouped"], key=lambda r: r["microbatch_size"])
    stress = sorted([r for r in prof_rows if r["batching_mode"] == "dense_stress"], key=lambda r: r["microbatch_size"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel A: Peak VRAM allocated & reserved vs microbatch size
    ax = axes[0]
    bs_d = [r["microbatch_size"] for r in dyn]
    bs_l = [r["microbatch_size"] for r in lg]
    ax.plot(bs_d, [r["peak_allocated_mb"] for r in dyn], "-o", color=PALETTE["blue"], linewidth=2.0, label="Dynamic Shuffle (Allocated)")
    ax.plot(bs_d, [r["peak_reserved_mb"] for r in dyn], "--o", color=PALETTE["light_blue"], linewidth=1.6, label="Dynamic Shuffle (Reserved)")
    ax.plot(bs_l, [r["peak_allocated_mb"] for r in lg], "-s", color=PALETTE["teal"], linewidth=2.0, label="Length-Grouped (Allocated)")
    if stress:
        ax.scatter(
            [r["microbatch_size"] for r in stress],
            [r["peak_allocated_mb"] for r in stress],
            color=PALETTE["crimson"],
            marker="D",
            s=70,
            zorder=6,
            label="Dense-Window Stress (Alloc)",
        )
    ax.axhline(vram_total_mb, color=PALETTE["crimson"], linestyle=":", linewidth=1.6, label=f"Usable VRAM Limit ({vram_total_mb:.0f} MB)")
    ax.set_xticks(bs_d)
    ax.set_xlabel("Microbatch Size (windows)")
    ax.set_ylabel("Peak CUDA Memory (MB)")
    ax.set_ylim(0, vram_total_mb * 1.08)
    ax.set_title("(a) Peak GPU Memory vs. Microbatch Size (FP16)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # Panel B: Training throughput (windows/s) & padding overhead
    ax = axes[1]
    x = np.arange(len(bs_d))
    w = 0.35
    b1 = ax.bar(x - w / 2, [r["windows_per_second"] for r in dyn], width=w, color=PALETTE["light_blue"], label="Dynamic Shuffle (win/s)")
    b2 = ax.bar(x + w / 2, [r["windows_per_second"] for r in lg], width=w, color=PALETTE["teal"], label="Length-Grouped (win/s)")
    for bars, sub in ((b1, dyn), (b2, lg)):
        for bar, r in zip(bars, sub):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.1f}\n({r['padding_overhead_pct']:.0f}% pad)",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"bs={b}" for b in bs_d])
    ax.set_xlabel("Microbatch Size (windows)")
    ax.set_ylabel("Training Throughput (windows / sec)")
    max_w = max([r["windows_per_second"] for r in dyn + lg] + [10.0])
    ax.set_ylim(0, max_w * 1.28)
    ax.set_title("(b) Training Throughput & Padding Overhead (RTX 3060)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_gpu_profiling")


def plot_stage4_fig2_learning_curves(
    frozen_hist: Sequence[Dict],
    finetune_hist: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Figure 2: Training loss and internal_dev F1/AP learning curves for Frozen M0 & Fine-tuned M0."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel A: Training BCE loss
    ax = axes[0]
    ep_f = [h["epoch"] for h in frozen_hist]
    ep_e = [h["epoch"] for h in finetune_hist]
    ax.plot(ep_f, [h["train_loss"] for h in frozen_hist], "--o", color=PALETTE["teal"], linewidth=2.0, label="Frozen M0 (MLP Probe)")
    ax.plot(ep_e, [h["train_loss"] for h in finetune_hist], "-s", color=PALETTE["orange"], linewidth=2.2, label="Fine-tuned M0 (End-to-End)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Per-Pair Weighted BCE Loss")
    ax.set_title("(a) Training Loss Trajectory (Seed 42)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92)

    # Panel B: Internal-Dev End-to-End F1 (tuned & 0.5) + PR-AUC (AP)
    ax = axes[1]
    ax.plot(ep_f, [100.0 * h["dev_e2e_f1_tuned"] for h in frozen_hist], "--o", color=PALETTE["teal"], linewidth=2.0, label="Frozen M0 — E2E F1 (dev thr)")
    ax.plot(ep_f, [100.0 * h["dev_e2e_ap"] for h in frozen_hist], ":o", color=PALETTE["light_blue"], linewidth=1.8, label="Frozen M0 — PR-AUC (AP)")
    ax.plot(ep_e, [100.0 * h["dev_e2e_f1_tuned"] for h in finetune_hist], "-s", color=PALETTE["orange"], linewidth=2.3, label="Fine-tuned M0 — E2E F1 (dev thr)")
    ax.plot(ep_e, [100.0 * h["dev_e2e_ap"] for h in finetune_hist], "-^", color=PALETTE["navy"], linewidth=2.0, label="Fine-tuned M0 — PR-AUC (AP)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Internal-Dev Event-Level Score (%)")
    ax.set_ylim(0, max(65, max([100.0 * h["dev_e2e_f1_tuned"] for h in finetune_hist] + [50]) * 1.18))
    ax.set_title("(b) Internal-Dev Convergence (End-to-End Event-Level)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_learning_curves")


def plot_stage4_fig3_baseline_comparison(baseline_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 3: Non-neural Stage 3 baselines vs Frozen M0 vs Fine-tuned M0 on internal_dev."""
    fig, ax = plt.subplots(figsize=(11.6, 4.3))
    labels = [r["display_label"] for r in baseline_rows]
    x = np.arange(len(labels))
    w = 0.20

    prec = [100.0 * r["e2e_precision"] for r in baseline_rows]
    rec = [100.0 * r["e2e_recall"] for r in baseline_rows]
    f1 = [100.0 * r["e2e_f1"] for r in baseline_rows]
    ap = [100.0 * r["e2e_pr_auc_ap"] for r in baseline_rows]

    for off, vals, col, lbl in [
        (-1.5 * w, prec, PALETTE["light_blue"], "Precision"),
        (-0.5 * w, rec, PALETTE["teal"], "Recall"),
        (0.5 * w, f1, PALETTE["orange"], "Positive F1 (Primary)"),
        (1.5 * w, ap, PALETTE["navy"], "PR-AUC (AP)"),
    ]:
        bars = ax.bar(x + off, vals, width=w, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Score (%) — Internal Dev (End-to-End Event-Level)")
    ax.set_ylim(0, 114)
    ax.set_title("Stage 3 Non-Neural Baselines vs. Frozen M0 vs. Fine-Tuned M0 (Internal Dev)")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.94, fontsize=8.3)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_baseline_comparison")


def _compute_pr_curve_points(
    mention_preds: Sequence[MentionPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    aggregation: str = "mean_logit",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact end-to-end event-level PR curve points (recall, precision)."""
    agg = aggregate_mention_predictions_to_event_pairs(mention_preds, aggregation=aggregation)
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}
    total_gold = len(gold_keys)
    if total_gold == 0 or not agg:
        return np.array([0.0]), np.array([1.0])

    by_score: Dict[float, List[int]] = defaultdict(list)
    for k, ep in agg.items():
        by_score[round(ep.probability, 6)].append(1 if k in gold_keys else 0)

    recalls = [0.0]
    precisions = [1.0]
    cum_tp = 0
    cum_pred = 0
    for sc in sorted(by_score.keys(), reverse=True):
        ys = by_score[sc]
        cum_tp += sum(ys)
        cum_pred += len(ys)
        recalls.append(cum_tp / total_gold)
        precisions.append(cum_tp / cum_pred)
    return np.asarray(recalls), np.asarray(precisions)


def plot_stage4_fig4_pr_curves(
    curves_spec: Sequence[Tuple[str, Sequence[MentionPairPrediction], float, str]],
    gold_event_pairs: Sequence[GoldEventPair],
    recall_ceiling: float,
    out_dir: Path,
) -> Dict[str, str]:
    """Figure 4: End-to-end event-level Precision-Recall curves on internal_dev."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    for label, preds, ap_val, color in curves_spec:
        rec, prec = _compute_pr_curve_points(preds, gold_event_pairs, aggregation="mean_logit")
        ax.plot(rec * 100.0, prec * 100.0, linewidth=2.2, color=color, label=f"{label} (AP={ap_val*100:.2f}%)")

    ax.axvline(recall_ceiling * 100.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.4, label=f"End-to-End Recall Ceiling ({recall_ceiling*100:.2f}%)")
    ax.set_xlabel("End-to-End Event-Level Recall (%)")
    ax.set_ylabel("Event-Level Precision (%)")
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 102)
    ax.set_title("Precision-Recall Curves on Internal Dev (End-to-End Event-Level)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.5)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_pr_curves")


def plot_stage4_fig5_stratified_recall(
    strat_series: Sequence[Tuple[str, Dict[str, float], str]],
    out_dir: Path,
) -> Dict[str, str]:
    """Figure 5: Stratified positive-relation recall (Positional LogReg vs Frozen M0 vs Fine-tuned M0)."""
    strata_order = [
        ("relation_CAUSE", "CAUSE"),
        ("relation_PRECONDITION", "PRECOND"),
        ("within_sentence", "Within-\nSentence"),
        ("cross_sentence", "Cross-\nSentence"),
        ("forward_order", "Forward\nOrder"),
        ("backward_order", "Backward\nOrder"),
        ("single_mention_pair", "Single-\nMention"),
        ("multi_mention_pair", "Multi-\nMention"),
    ]
    fig, ax = plt.subplots(figsize=(12.2, 4.3))
    x = np.arange(len(strata_order))
    n_s = len(strat_series)
    w = 0.75 / max(1, n_s)

    for idx, (lbl, rec_map, color) in enumerate(strat_series):
        offset = (idx - (n_s - 1) / 2.0) * w
        vals = [100.0 * rec_map.get(k, 0.0) for k, _ in strata_order]
        bars = ax.bar(x + offset, vals, width=w, color=color, label=lbl)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([disp for _, disp in strata_order], fontsize=8.6)
    ax.set_ylabel("End-to-End Positive Recall (%) — Internal Dev")
    ax.set_ylim(0, 108)
    ax.set_title("Stratified Positive-Relation Recall: Positional Baseline vs. Frozen M0 vs. Fine-Tuned M0")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.4)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_stratified_recall")


def plot_stage4_fig6_error_analysis(error_analysis: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 6: Categorized False Positive & False Negative distributions for Fine-tuned M0."""
    fp_counts = error_analysis["false_positive_category_counts"]
    fn_counts = error_analysis["false_negative_category_counts"]

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.1))

    # Panel A: False Positives
    ax = axes[0]
    fp_map = [
        ("both_causal_participants_no_direct_edge_fp", "Both Causal Part.\n(No Direct Edge)"),
        ("one_causal_participant_fp", "One Causal\nParticipant"),
        ("neither_causal_participant_fp", "Neither Causal\nParticipant"),
        ("reversed_direction_fp", "Reversed Gold\nDirection"),
    ]
    fp_lbls = [lbl for _, lbl in fp_map]
    fp_vals = [fp_counts.get(k, 0) for k, _ in fp_map]
    fp_tot = max(1, sum(fp_vals))
    bars = ax.bar(fp_lbls, [100.0 * v / fp_tot for v in fp_vals], width=0.52,
                  color=[PALETTE["orange"], PALETTE["amber"], PALETTE["gray"], PALETTE["crimson"]])
    for bar, v in zip(bars, fp_vals):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%\n({v:,})", ha="center", va="bottom", fontsize=8.2)
    ax.set_ylabel("Share of False Positives (%)")
    ax.set_ylim(0, max([100.0 * v / fp_tot for v in fp_vals] + [10]) + 14)
    ax.set_title(f"(a) Fine-Tuned M0 False Positives (N={sum(fp_vals):,})")

    # Panel B: False Negatives
    ax = axes[1]
    fn_map = [
        ("long_distance_cross_sentence_fn", "Long Cross\n(>=3 sents)"),
        ("short_cross_sentence_fn", "Short Cross\n(1-2 sents)"),
        ("within_sentence_fn", "Within-\nSentence"),
        ("backward_order_fn", "Backward\nOrder"),
        ("multi_mention_coref_fn", "Multi-Mention\nCoref"),
        ("unreachable_cross_window", "Unreachable\nCross-Win"),
    ]
    fn_lbls = [lbl for _, lbl in fn_map]
    fn_vals = [fn_counts.get(k, 0) for k, _ in fn_map]
    fn_tot = max(1, sum(fn_vals))
    bars = ax.bar(fn_lbls, [100.0 * v / fn_tot for v in fn_vals], width=0.56,
                  color=[PALETTE["navy"], PALETTE["blue"], PALETTE["teal"], PALETTE["orange"], PALETTE["purple"], PALETTE["crimson"]])
    for bar, v in zip(bars, fn_vals):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%\n({v:,})", ha="center", va="bottom", fontsize=7.8)
    ax.set_ylabel("Share of False Negatives (%)")
    ax.set_ylim(0, max([100.0 * v / fn_tot for v in fn_vals] + [10]) + 14)
    ax.set_title(f"(b) Fine-Tuned M0 False Negatives (N={sum(fn_vals):,})")

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_error_analysis")
