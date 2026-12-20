"""Publication-quality PNG + PDF figures for Stage 8A (Supervision & Relational Readout Ablations)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COND_COLORS = {
    "M0": "#555555",
    "M1": "#1f77b4",
    "M2": "#2ca02c",
    "M3": "#d62728",
    "M4": "#ff7f0e",
}
COND_MARKERS = {"M0": "o", "M1": "s", "M2": "^", "M3": "D", "M4": "v"}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def _plot_metric_vs_supervision(
    sup_rows: Sequence[Dict],
    metric_key: str,
    ylabel: str,
    suptitle: str,
    stem: str,
    out_dir: Path,
) -> Dict[str, str]:
    fracs = [10, 25, 100]
    x_pos = np.array([0.0, 1.0, 2.0])
    conds = ["M0", "M1", "M2", "M3", "M4"]
    offsets = np.linspace(-0.08, 0.08, len(conds))

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=False)
    for ax, mode, title in [
        (axes[0], "frozen", "A. Frozen Encoder Probes"),
        (axes[1], "finetuned", "B. End-to-End Fine-Tuning"),
    ]:
        for ci, c in enumerate(conds):
            means = []
            stds = []
            for fi, fr in enumerate(fracs):
                vals = [
                    float(r[metric_key]) * 100.0
                    for r in sup_rows
                    if r["mode"] == mode and r["condition"] == c and int(r["fraction_pct"]) == fr and r["protocol"] == "primary"
                ]
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                # Plot individual subset draws cleanly
                if len(vals) > 1:
                    ax.scatter(
                        [x_pos[fi] + offsets[ci]] * len(vals),
                        vals,
                        color=COND_COLORS[c],
                        alpha=0.38,
                        s=22,
                        zorder=2,
                    )
            ax.errorbar(
                x_pos + offsets[ci] * 0.35,
                means,
                yerr=stds,
                marker=COND_MARKERS[c],
                lw=2.0,
                capsize=3,
                color=COND_COLORS[c],
                label=c,
                zorder=4,
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["10%\n(262 docs)", "25%\n(656 docs)", "100%\n(2,622 docs)"])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8.5, ncol=3, frameon=True, loc="lower right")

    fig.suptitle(suptitle, fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, stem)


def plot_fig1_f1_vs_supervision(sup_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    return _plot_metric_vs_supervision(
        sup_rows,
        metric_key="e2e_f1",
        ylabel="End-to-End Event-Level F1 (%)",
        suptitle="Downstream F1 vs. Labeled Supervision Fraction (Mean ± Draw SD; Dots = Individual Draws)",
        stem="fig1_f1_vs_supervision",
        out_dir=out_dir,
    )


def plot_fig2_ap_vs_supervision(sup_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    return _plot_metric_vs_supervision(
        sup_rows,
        metric_key="e2e_ap",
        ylabel="End-to-End Average Precision (%)",
        suptitle="Downstream Average Precision vs. Labeled Supervision Fraction (Mean ± Draw SD; Dots = Draws)",
        stem="fig2_ap_vs_supervision",
        out_dir=out_dir,
    )


def plot_fig3_paired_effects_supervision(sup_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 3: M3 - M2 and M3 - M4 paired differences across 10%, 25%, 100% (individual draws + mean ± SD)."""
    fracs = [10, 25, 100]
    x = np.arange(len(fracs))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), sharex=True)

    specs = [
        (axes[0, 0], "frozen", "e2e_f1", "A. Frozen: ΔF1 (pp)"),
        (axes[0, 1], "frozen", "e2e_ap", "B. Frozen: ΔAP (pp)"),
        (axes[1, 0], "finetuned", "e2e_f1", "C. Fine-Tuned: ΔF1 (pp)"),
        (axes[1, 1], "finetuned", "e2e_ap", "D. Fine-Tuned: ΔAP (pp)"),
    ]
    comp_styles = [
        ("M3", "M2", "M3 − M2", "#d62728", -0.14),
        ("M3", "M4", "M3 − M4", "#ff7f0e", +0.14),
    ]

    for ax, mode, mkey, title in specs:
        ax.axhline(0.0, color="black", lw=1.0, ls="--", alpha=0.7)
        for mb, ma, lbl, col, dx in comp_styles:
            means, stds = [], []
            for fi, fr in enumerate(fracs):
                by_d = defaultdict(dict)
                for r in sup_rows:
                    if r["mode"] == mode and int(r["fraction_pct"]) == fr and r["protocol"] == "primary":
                        by_d[int(r["draw_id"])][r["condition"]] = float(r[mkey]) * 100.0
                diffs = [by_d[d][mb] - by_d[d][ma] for d in sorted(by_d.keys()) if mb in by_d[d] and ma in by_d[d]]
                means.append(float(np.mean(diffs)))
                stds.append(float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0)
                ax.scatter([x[fi] + dx] * len(diffs), diffs, color=col, alpha=0.45, s=28, zorder=3)
            ax.errorbar(
                x + dx, means, yerr=stds, fmt="o-", lw=2.0, capsize=4, color=col, label=lbl, zorder=5
            )
        ax.set_title(title)
        ax.set_ylabel("Paired Difference (pp)")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8.5, frameon=True)
    for ax in axes[1, :]:
        ax.set_xticks(x)
        ax.set_xticklabels(["10% (3 draws)", "25% (3 draws)", "100% (Stage 6)"])

    fig.suptitle("Paired Causal-Guidance Effect Sizes (M3 − M2, M3 − M4) Across Downstream Supervision Fractions", fontsize=11, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_paired_effects_supervision")


def plot_fig4_relational_readout_comparison(rel_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 4: Original concat (H=256) vs Relational param-matched (H=128) & H=256 capacity diagnostic."""
    conds = ["M0", "M1", "M2", "M3", "M4"]
    x = np.arange(len(conds))
    w = 0.25

    lookup = {(r["mode"], r["readout_tag"], r["condition"]): r for r in rel_rows}
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.0), sharex=True)

    panels = [
        (axes[0, 0], "frozen", "e2e_f1", "A. Frozen: E2E F1 (%)"),
        (axes[0, 1], "frozen", "e2e_ap", "B. Frozen: E2E AP (%)"),
        (axes[1, 0], "finetuned", "e2e_f1", "C. Fine-Tuned: E2E F1 (%)"),
        (axes[1, 1], "finetuned", "e2e_ap", "D. Fine-Tuned: E2E AP (%)"),
    ]
    tags = [
        ("concat_h256", "Original concat (H=256, 394k)", "#4c72b0"),
        ("relational_h128", "Relational (H=128, 393k)", "#dd8452"),
        ("relational_h256", "Relational Cap. Diag (H=256, 787k)", "#55a868"),
    ]

    for ax, mode, mkey, title in panels:
        all_vals = []
        for ti, (tag, lbl, col) in enumerate(tags):
            vals = []
            xs = []
            for ci, c in enumerate(conds):
                if (mode, tag, c) in lookup:
                    v = float(lookup[(mode, tag, c)][mkey]) * 100.0
                    vals.append(v)
                    xs.append(x[ci] + (ti - 1) * w)
                    all_vals.append(v)
            if vals:
                bars = ax.bar(xs, vals, width=w, color=col, label=lbl, alpha=0.92)
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
        if all_vals:
            lo = max(0.0, min(all_vals) - 2.5)
            hi = max(all_vals) + 2.8
            ax.set_ylim(lo, hi)
        ax.set_title(title)
        ax.set_ylabel("Score (%)")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=7.5, frameon=True, loc="upper left")
    for ax in axes[1, :]:
        ax.set_xticks(x)
        ax.set_xticklabels(conds)

    fig.suptitle("Experiment B: Original Concatenation vs. Explicit Relational Pair Readout (100% Data, Seed 42)", fontsize=11, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_relational_readout_comparison")


def plot_fig5_readout_gain_vs_interaction(
    interaction_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 5: General readout_gain(Mi) across M0-M4 vs M3-specific interaction_M2 & interaction_M4."""
    conds = ["M0", "M1", "M2", "M3", "M4"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))

    per_cond = [r for r in interaction_rows if r["row_type"] == "per_condition" and r["readout_tag"] == "relational_h128"]
    inter_only = [r for r in interaction_rows if r["row_type"] == "interaction" and r["readout_tag"] == "relational_h128"]

    # Panel A: Per-encoder readout gain (Relational H=128 - Original H=256)
    ax = axes[0]
    x = np.arange(len(conds))
    w = 0.19
    series = [
        ("frozen", "delta_f1_pp", "Frozen ΔF1", "#1f77b4"),
        ("frozen", "delta_ap_pp", "Frozen ΔAP", "#aec7e8"),
        ("finetuned", "delta_f1_pp", "Fine-Tuned ΔF1", "#d62728"),
        ("finetuned", "delta_ap_pp", "Fine-Tuned ΔAP", "#ff9896"),
    ]
    pc_map = {(r["mode"], r["condition"]): r for r in per_cond}
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    for si, (mode, key, lbl, col) in enumerate(series):
        vals = [float(pc_map[(mode, c)][key]) for c in conds]
        ax.bar(x + (si - 1.5) * w, vals, width=w, color=col, label=lbl, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("Readout Gain: Relational − Original (pp)")
    ax.set_title("A. General Readout Gain by Encoder (Param-Matched)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=2, frameon=True)

    # Panel B: M3-specific interaction effects (gain(M3) - gain(M2), gain(M3) - gain(M4))
    ax = axes[1]
    in_map = {(r["mode"], r["comparison"]): r for r in inter_only}
    cats = [
        ("frozen", "interaction_M2", "Frozen\nM3−M2"),
        ("frozen", "interaction_M4", "Frozen\nM3−M4"),
        ("finetuned", "interaction_M2", "FT\nM3−M2"),
        ("finetuned", "interaction_M4", "FT\nM3−M4"),
    ]
    xi = np.arange(len(cats))
    wi = 0.32
    f1_vals = [float(in_map[(m, comp)]["delta_f1_pp"]) for m, comp, _ in cats]
    ap_vals = [float(in_map[(m, comp)]["delta_ap_pp"]) for m, comp, _ in cats]
    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    b1 = ax.bar(xi - wi / 2, f1_vals, width=wi, color="#d62728", label="Interaction ΔF1 (pp)", alpha=0.9)
    b2 = ax.bar(xi + wi / 2, ap_vals, width=wi, color="#ff7f0e", label="Interaction ΔAP (pp)", alpha=0.9)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.04 if v >= 0 else -0.04
            ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.2f}", ha="center", va=va, fontsize=8)
    ax.set_xticks(xi)
    ax.set_xticklabels([lbl for _, _, lbl in cats])
    ax.set_ylim(min(f1_vals + ap_vals) - 0.14, max(f1_vals + ap_vals) + 0.14)
    ax.set_ylabel("M3-Specific Interaction Effect (pp)")
    ax.set_title("B. Causal-Guidance-Specific Readout Interaction")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True, loc="lower right")

    fig.suptitle("Disentangling General Classifier Improvement from M3-Specific Interaction Effects", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_readout_gain_vs_interaction")


def plot_fig6_participant_matched_edge_stage8a(
    sup_rows: Sequence[Dict],
    rel_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 6: Participant-matched causal edge AP & reverse-direction rank acc across key settings."""
    conds = ["M0", "M1", "M2", "M3", "M4"]
    settings = [
        ("10% FT\n(Concat)", "sup", "finetuned", 10),
        ("25% FT\n(Concat)", "sup", "finetuned", 25),
        ("100% FT\n(Concat)", "rel", "finetuned", "concat_h256"),
        ("100% FT\n(Rel H=128)", "rel", "finetuned", "relational_h128"),
        ("100% Frz\n(Rel H=128)", "rel", "frozen", "relational_h128"),
    ]
    x = np.arange(len(settings))
    w = 0.16

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    for ax, metric, ylabel, title in [
        (axes[0], "participant_matched_ap", "Participant-Matched Edge AP (%)", "A. Participant-Matched Edge AP (3,452 Pos vs 38,826 G2 Neg)"),
        (axes[1], "dir_rank_acc", "Correct Direction Rank Accuracy (%)", "B. Reverse-Direction Discrimination (3,452 Fwd vs Rev)"),
    ]:
        all_v = []
        for ci, c in enumerate(conds):
            vals = []
            for _, src, mode, key in settings:
                if src == "sup":
                    vs = [
                        float(r[metric]) * 100.0
                        for r in sup_rows
                        if r["mode"] == mode and r["condition"] == c and int(r["fraction_pct"]) == int(key) and r["protocol"] == "primary"
                    ]
                    v = float(np.mean(vs))
                else:
                    r = next(
                        r for r in rel_rows
                        if r["mode"] == mode and r["readout_tag"] == key and r["condition"] == c
                    )
                    v = float(r[metric]) * 100.0
                vals.append(v)
                all_v.append(v)
            ax.bar(x + (ci - 2) * w, vals, width=w, color=COND_COLORS[c], label=c, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in settings], fontsize=8.5)
        ax.set_ylim(max(0.0, min(all_v) - 3.5), min(100.0, max(all_v) + 3.0))
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, ncol=5, frameon=True, loc="upper center")

    fig.suptitle("Causal-Edge & Directional Diagnostics Across Stage 8A Supervision and Readout Settings", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_participant_matched_edge_stage8a")


def plot_fig7_subset_draw_variability(sup_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 7: Individual subset-draw fine-tuned results (Draws 0, 1, 2) + 10% matched-update sensitivity."""
    conds = ["M0", "M1", "M2", "M3", "M4"]
    draws = [0, 1, 2]
    x = np.arange(len(draws))
    w = 0.16

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), sharey=True)
    for ax, fr, title in [
        (axes[0], 10, "A. 10% Supervision (Fine-Tuned E2E F1 by Draw)"),
        (axes[1], 25, "B. 25% Supervision (Fine-Tuned E2E F1 by Draw)"),
    ]:
        all_v = []
        for ci, c in enumerate(conds):
            vals = []
            for d in draws:
                r = next(
                    r for r in sup_rows
                    if r["mode"] == "finetuned" and r["condition"] == c and int(r["fraction_pct"]) == fr and int(r["draw_id"]) == d and r["protocol"] == "primary"
                )
                v = float(r["e2e_f1"]) * 100.0
                vals.append(v)
                all_v.append(v)
            ax.bar(x + (ci - 2) * w, vals, width=w, color=COND_COLORS[c], label=c, alpha=0.92)

        # Overlay matched-update sensitivity stars on 10% Draw 0 if present
        if fr == 10:
            sens_rows = [
                r for r in sup_rows
                if r["mode"] == "finetuned" and int(r["fraction_pct"]) == 10 and r["protocol"] == "matched_update_sensitivity"
            ]
            for sr in sens_rows:
                ci = conds.index(sr["condition"])
                v = float(sr["e2e_f1"]) * 100.0
                ax.scatter(
                    [0 + (ci - 2) * w], [v],
                    marker="*", s=110, color="black", zorder=6,
                    label="Matched-update sens. (40 ep)" if sr == sens_rows[0] else None,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"Draw {d}" for d in draws])
        ax.set_ylabel("End-to-End F1 (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, ncol=3, frameon=True, loc="upper right")
    axes[0].set_ylim(20.0, 31.5)

    fig.suptitle("Per-Draw Uncertainty Across Document Subsets (End-to-End Fine-Tuning, Seed 42)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_subset_draw_variability")
