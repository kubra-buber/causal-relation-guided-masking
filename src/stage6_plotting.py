"""Publication-ready matplotlib figures for Stage 6 single-seed M0-M4 downstream comparison."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.downstream_dataset import GoldEventPair
from src.evaluation import EventPairPrediction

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

COLORS = {
    "M0": "#264653",
    "M1": "#6c757d",
    "M2": "#1f77b4",
    "M3": "#e76f51",
    "M4": "#2a9d8f",
    "navy": "#1b365d",
    "amber": "#e9c46a",
    "crimson": "#c1121f",
    "purple": "#6d597a",
}

COND_ORDER = ["M0", "M1", "M2", "M3", "M4"]
COND_SHORT = {
    "M0": "M0\n(Pretrained)",
    "M1": "M1\n(Random)",
    "M2": "M2\n(Event)",
    "M3": "M3\n(Causal)",
    "M4": "M4\n(Shuffled)",
}
MARKERS = {"M0": "o", "M1": "v", "M2": "s", "M3": "^", "M4": "D"}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def plot_fig1_main_f1_comparison(
    frozen_f1: Dict[str, float],
    finetuned_f1: Dict[str, float],
    logreg_f1: float,
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 1: Main downstream comparison — M0-M4 Frozen Probe vs End-to-End Fine-Tuned Positive F1."""
    x = np.arange(len(COND_ORDER))
    w = 0.35
    fr_vals = [frozen_f1[c] * 100.0 for c in COND_ORDER]
    ft_vals = [finetuned_f1[c] * 100.0 for c in COND_ORDER]

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    b1 = ax.bar(x - w / 2, fr_vals, w, color="#457b9d", label="Frozen Encoder Probe (MLP)")
    b2 = ax.bar(x + w / 2, ft_vals, w, color=COLORS["M3"], label="End-to-End Fine-Tuned (Primary)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.axhline(
        logreg_f1 * 100.0,
        color=COLORS["M1"],
        linestyle="--",
        linewidth=1.5,
        label=f"Stage 3 Positional LogReg ({logreg_f1*100:.2f}%)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([COND_SHORT[c] for c in COND_ORDER])
    ax.set_ylabel("End-to-End Positive F1 (%) — Internal Dev")
    ax.set_title("Downstream Event Causality Identification: Frozen vs. End-to-End Fine-Tuned (Seed 42)")
    ax.set_ylim(0, max(max(fr_vals), max(ft_vals)) + 10.5)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)
    fig.tight_layout()
    return _save(fig, out_dir, "fig1_main_f1_comparison")


def plot_fig2_ap_comparison(
    frozen_ap: Dict[str, float],
    finetuned_ap: Dict[str, float],
    logreg_ap: float,
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 2: Threshold-free Average Precision (PR-AUC) across M0-M4 in both training modes."""
    x = np.arange(len(COND_ORDER))
    w = 0.35
    fr_vals = [frozen_ap[c] * 100.0 for c in COND_ORDER]
    ft_vals = [finetuned_ap[c] * 100.0 for c in COND_ORDER]

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    b1 = ax.bar(x - w / 2, fr_vals, w, color=COLORS["M4"], label="Frozen Encoder Probe (MLP)")
    b2 = ax.bar(x + w / 2, ft_vals, w, color=COLORS["navy"], label="End-to-End Fine-Tuned")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
            )

    ax.axhline(
        logreg_ap * 100.0,
        color=COLORS["M1"],
        linestyle="--",
        linewidth=1.5,
        label=f"Stage 3 Positional LogReg ({logreg_ap*100:.2f}%)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([COND_SHORT[c] for c in COND_ORDER])
    ax.set_ylabel("End-to-End Average Precision / PR-AUC (%) — Internal Dev")
    ax.set_title("Threshold-Free Ranking Performance (AP) Across M0–M4 (Seed 42)")
    ax.set_ylim(0, max(max(fr_vals), max(ft_vals)) + 9.0)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)
    fig.tight_layout()
    return _save(fig, out_dir, "fig2_ap_comparison")


def plot_fig3_paired_effect_sizes(
    bootstrap_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 3: Paired effect sizes (pp) with 95% exploratory document-level bootstrap CIs."""
    modes = [("finetuned", "(a) End-to-End Fine-Tuned"), ("frozen", "(b) Frozen Encoder Probe")]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), sharey=True)

    comp_order = ["M3 - M2", "M3 - M4", "M2 - M1", "M1 - M0", "M4 - M2"]
    y_base = np.arange(len(comp_order))[::-1]

    for ax, (mode, title) in zip(axes, modes):
        m_rows = {r["comparison"]: r for r in bootstrap_rows if r["mode"] == mode}
        ax.axvline(0.0, color=COLORS["crimson"], linestyle="--", linewidth=1.3, zorder=1)

        for idx, comp in enumerate(comp_order):
            row = m_rows[comp]
            y = y_base[idx]
            # F1 dot + CI (upper offset)
            f1_d = row["f1_diff_pp"]
            f1_lo = f1_d - row["f1_ci_low_pp"]
            f1_hi = row["f1_ci_high_pp"] - f1_d
            ax.errorbar(
                f1_d, y + 0.14, xerr=[[f1_lo], [f1_hi]],
                fmt="o", color=COLORS["M3"], ecolor=COLORS["M3"], elinewidth=2.0, capsize=4, markersize=6,
                label="Δ Positive F1 (pp)" if idx == 0 else None,
            )
            ax.annotate(
                f"{f1_d:+.2f} [{row['f1_ci_low_pp']:+.2f}, {row['f1_ci_high_pp']:+.2f}]",
                xy=(row["f1_ci_high_pp"], y + 0.14),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.6,
                color=COLORS["M3"],
            )

            # AP dot + CI (lower offset)
            ap_d = row["ap_diff_pp"]
            ap_lo = ap_d - row["ap_ci_low_pp"]
            ap_hi = row["ap_ci_high_pp"] - ap_d
            ax.errorbar(
                ap_d, y - 0.14, xerr=[[ap_lo], [ap_hi]],
                fmt="s", color=COLORS["navy"], ecolor=COLORS["navy"], elinewidth=2.0, capsize=4, markersize=5.5,
                label="Δ Average Precision (pp)" if idx == 0 else None,
            )
            ax.annotate(
                f"{ap_d:+.2f} [{row['ap_ci_low_pp']:+.2f}, {row['ap_ci_high_pp']:+.2f}]",
                xy=(row["ap_ci_high_pp"], y - 0.14),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=7.6,
                color=COLORS["navy"],
            )

        ax.set_yticks(y_base)
        ax.set_yticklabels(comp_order, fontweight="bold")
        ax.set_xlabel("Paired Difference (Percentage Points; 95% Doc Bootstrap CI)")
        ax.set_title(title)
        # Expand x-axis right margin for numeric labels
        xmin, xmax = ax.get_xlim()
        span = max(2.0, xmax - xmin)
        ax.set_xlim(xmin - 0.08 * span, xmax + 0.56 * span)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, frameon=True, facecolor="white", framealpha=0.95)
    fig.suptitle(
        "Exploratory Paired Effect Sizes (Seed 42, Internal Dev, 2,000 Document Bootstrap Resamples)",
        fontsize=11.5,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return _save(fig, out_dir, "fig3_paired_effect_sizes")


def plot_fig4_pr_curves_finetuned(
    agg_by_cond: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]],
    ap_by_cond: Dict[str, float],
    gold_event_pairs: Sequence[GoldEventPair],
    recall_ceiling: float,
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 4: End-to-end Precision-Recall curves for all five fine-tuned models M0-M4."""
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}
    total_pos = len(gold_keys)

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    for cond in COND_ORDER:
        agg = agg_by_cond[cond]
        items = sorted(agg.items(), key=lambda kv: -kv[1].probability)
        ys = np.array([1 if k in gold_keys else 0 for k, _ in items], dtype=np.int64)
        cum_tp = np.cumsum(ys)
        cum_pred = np.arange(1, len(ys) + 1, dtype=np.float64)
        rec = cum_tp / float(total_pos)
        prec = cum_tp / cum_pred

        # Sample densely near low recall (top-300 ranks) and evenly across the rest for smooth curves
        step = max(1, len(rec) // 600)
        head = np.arange(min(20, len(rec)), min(300, len(rec)), 5)
        tail = np.arange(0, len(rec), step)
        idx = np.unique(np.concatenate([head, tail[tail >= 20], [len(rec) - 1]]))
        lw = 2.4 if cond == "M3" else 1.8
        ls = "-" if cond in ("M0", "M2", "M3") else "--"
        ax.plot(
            rec[idx] * 100.0,
            prec[idx] * 100.0,
            color=COLORS[cond],
            linewidth=lw,
            linestyle=ls,
            label=f"{cond} (AP={ap_by_cond[cond]*100:.2f}%)",
        )

    ax.axvline(
        recall_ceiling * 100.0,
        color=COLORS["crimson"],
        linestyle=":",
        linewidth=1.5,
        label=f"End-to-End Recall Ceiling ({recall_ceiling*100:.2f}%)",
    )
    ax.set_xlabel("End-to-End Event-Level Recall (%)")
    ax.set_ylabel("Event-Level Precision (%)")
    ax.set_title("Precision-Recall Curves on Internal Dev — Fine-Tuned M0–M4 (Seed 42)")
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 102)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)
    fig.tight_layout()
    return _save(fig, out_dir, "fig4_pr_curves_finetuned")


def plot_fig5_training_convergence(
    finetuned_history_by_cond: Dict[str, List[Dict]],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 5: End-to-end training loss and internal-dev F1 convergence across epochs 1-8."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5))

    for cond in COND_ORDER:
        hist = finetuned_history_by_cond.get(cond, [])
        if not hist:
            continue
        eps = [h["epoch"] for h in hist]
        losses = [h["train_loss"] for h in hist]
        f1s = [h["dev_e2e_f1_tuned"] * 100.0 for h in hist]
        lw = 2.4 if cond == "M3" else 1.8
        axes[0].plot(eps, losses, marker=MARKERS[cond], color=COLORS[cond], linewidth=lw, markersize=5.5, label=cond)
        axes[1].plot(eps, f1s, marker=MARKERS[cond], color=COLORS[cond], linewidth=lw, markersize=5.5, label=f"{cond} (best {max(f1s):.2f}%)")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training Pair-Weighted BCE Loss")
    axes[0].set_title("(a) End-to-End Training Loss Across Epochs")
    axes[0].set_xticks(range(1, 9))
    axes[0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Internal-Dev End-to-End Positive F1 (%)")
    axes[1].set_title("(b) Internal-Dev F1 Trajectory (Dev-Tuned Threshold)")
    axes[1].set_xticks(range(1, 9))
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94)

    fig.tight_layout()
    return _save(fig, out_dir, "fig5_training_convergence")


def plot_fig6_stratified_recall(
    stratified_by_cond: Dict[str, Dict[str, float]],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 6: Stratified positive-relation recall across key diagnostic strata (fine-tuned M0-M4)."""
    strata = [
        ("relation_CAUSE", "CAUSE\n(n=600)"),
        ("relation_PRECONDITION", "PRECOND\n(n=2,905)"),
        ("within_sentence", "Within-Sent\n(n=1,262)"),
        ("cross_sentence", "Cross-Sent\n(n=2,243)"),
        ("forward_order", "Forward\n(n=3,165)"),
        ("backward_order", "Backward\n(n=340)"),
    ]
    x = np.arange(len(strata))
    w = 0.155

    fig, ax = plt.subplots(figsize=(12.4, 4.8))
    for i, cond in enumerate(COND_ORDER):
        offset = (i - 2) * w
        vals = [stratified_by_cond[cond][s_key] * 100.0 for s_key, _ in strata]
        bars = ax.bar(x + offset, vals, w, color=COLORS[cond], label=cond)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in strata])
    ax.set_ylabel("End-to-End Positive-Relation Recall (%) — Internal Dev")
    ax.set_title("Stratified Positive-Relation Recall — End-to-End Fine-Tuned M0–M4 (Dev-Tuned Thresholds)")
    ax.set_ylim(0, 86)
    ax.legend(loc="upper right", ncol=5, frameon=True, facecolor="white", framealpha=0.94)
    fig.tight_layout()
    return _save(fig, out_dir, "fig6_stratified_recall")


def plot_fig7_participant_group_fpr(
    participant_diag_by_cond: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 7: Normalized group-specific FPR (Groups 0, 1, 2) + Participant-Matched Edge AP."""
    groups = [
        ("group_0_neither_causal", "Group 0:\nNeither Causal"),
        ("group_1_one_causal", "Group 1:\nOne Causal"),
        ("group_2_both_causal", "Group 2:\nBoth Causal"),
    ]
    x = np.arange(len(groups))
    w = 0.155

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel (a): Group-specific FPR
    ax = axes[0]
    ref_g = participant_diag_by_cond["M0"]["groups"]
    for i, cond in enumerate(COND_ORDER):
        offset = (i - 2) * w
        vals = [participant_diag_by_cond[cond]["groups"][g_key]["fpr_dev_thr"] * 100.0 for g_key, _ in groups]
        bars = ax.bar(x + offset, vals, w, color=COLORS[cond], label=cond)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.9,
                rotation=90,
            )
    xlabels = [
        f"{lbl}\n(N_neg={ref_g[g_key]['n_eligible_negatives']:,})" for g_key, lbl in groups
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels)
    ax.set_ylabel("Group-Specific False Positive Rate (%)")
    ax.set_title("(a) Normalized FPR by Causal-Participant Group (Fine-Tuned)")
    max_fpr = max(
        participant_diag_by_cond[c]["groups"][g_key]["fpr_dev_thr"] * 100.0
        for c in COND_ORDER
        for g_key, _ in groups
    )
    ax.set_ylim(0, max_fpr * 1.28)
    ax.legend(loc="upper left", ncol=5, frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    # Panel (b): Participant-matched edge discrimination (AP & F1 strictly within Both-Causal pairs)
    ax2 = axes[1]
    xc = np.arange(len(COND_ORDER))
    w2 = 0.35
    pm_ap = [participant_diag_by_cond[c]["participant_matched_subset"]["pr_auc_ap"] * 100.0 for c in COND_ORDER]
    pm_f1 = [participant_diag_by_cond[c]["participant_matched_subset"]["f1"] * 100.0 for c in COND_ORDER]
    b1 = ax2.bar(xc - w2 / 2, pm_ap, w2, color=COLORS["navy"], label="Participant-Matched AP (%)")
    b2 = ax2.bar(xc + w2 / 2, pm_f1, w2, color=COLORS["M3"], label="Participant-Matched F1 (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(COND_ORDER)
    ax2.set_ylabel("Score (%) Within Both-Causal Pairs")
    ax2.set_title("(b) Edge Discrimination Among Causal Participants")
    ax2.set_ylim(0, max(max(pm_ap), max(pm_f1)) + 12.0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0)

    fig.tight_layout()
    return _save(fig, out_dir, "fig7_participant_group_fpr")


def plot_fig8_directional_discrimination(
    dir_diag_by_cond: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 8: Correct-direction ranking rate (%) and Reverse-Direction FPR (%) across M0-M4."""
    x = np.arange(len(COND_ORDER))
    rank_rates = [dir_diag_by_cond[c]["correct_direction_rank_rate"] * 100.0 for c in COND_ORDER]
    rev_fprs = [dir_diag_by_cond[c]["reverse_fpr_dev_thr"] * 100.0 for c in COND_ORDER]
    margins = [dir_diag_by_cond[c]["mean_prob_margin"] for c in COND_ORDER]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    ax = axes[0]
    bars = ax.bar(x, rank_rates, 0.52, color=[COLORS[c] for c in COND_ORDER])
    for bar, m in zip(bars, margins):
        h = bar.get_height()
        ax.annotate(
            f"{h:.2f}%\n(Δp={m:+.2f})",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(COND_ORDER)
    ax.set_ylabel("P(A→B) > P(B→A) Ranking Rate (%)")
    ax.set_title("(a) Correct Causal-Direction Ranking Rate")
    ax.set_ylim(0, 108)

    ax2 = axes[1]
    bars2 = ax2.bar(x, rev_fprs, 0.52, color=[COLORS[c] for c in COND_ORDER])
    for bar, cond in zip(bars2, COND_ORDER):
        h = bar.get_height()
        cnt = dir_diag_by_cond[cond]["reverse_fp_dev_thr"]
        ax2.annotate(
            f"{h:.2f}%\n({cnt} FPs)",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(COND_ORDER)
    ax2.set_ylabel("Reverse-Direction False Positive Rate (%)")
    ax2.set_title("(b) Reverse-Direction FPR (Dev-Tuned Threshold)")
    ax2.set_ylim(0, max(rev_fprs + [1.0]) * 1.38)

    fig.tight_layout()
    return _save(fig, out_dir, "fig8_directional_discrimination")
