"""Publication-ready PNG + PDF figures for Stage 9B multi-seed confirmation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COND_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
COND_COLORS = {
    "M0": "#555555",
    "M1": "#1f77b4",
    "M2": "#2ca02c",
    "M3": "#d62728",
    "M4": "#ff7f0e",
    "M5": "#7b2cbf",
    "M6": "#17becf",
}
SEED_MARKERS = {42: "o", 137: "s", 2026: "^"}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_fig1_downstream_f1_ap_multiseed(
    downstream_rows: Sequence[Dict[str, object]],
    aggregate_rows: Sequence[Dict[str, object]],
    out_dir: Path,
    readout_tag: str = "relational_h128",
    mode: str = "finetuned",
) -> Dict[str, str]:
    """Fig 1: Downstream F1 and AP across M0-M6 and 3 seeds (individual seeds + mean +/- seed SD)."""
    agg_map = {
        str(r["condition"]): r
        for r in aggregate_rows
        if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode
    }
    raw_by_cond: Dict[str, List[Dict[str, object]]] = {c: [] for c in COND_ORDER}
    for r in downstream_rows:
        if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode:
            raw_by_cond[str(r["condition"])].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    x = np.arange(len(COND_ORDER))
    offsets = {42: -0.14, 137: 0.0, 2026: 0.14}

    for ax, metric, title, ylabel in [
        (axes[0], "e2e_f1", "A. End-to-End F1 (Primary Endpoint)", "Event-Level E2E F1 (%)"),
        (axes[1], "e2e_ap", "B. End-to-End Average Precision", "Event-Level E2E AP (%)"),
    ]:
        means = [float(agg_map[c][f"{metric}_mean_pct"]) for c in COND_ORDER]
        stds = [float(agg_map[c][f"{metric}_std_pp"]) for c in COND_ORDER]
        colors = [COND_COLORS[c] for c in COND_ORDER]
        ax.bar(x, means, yerr=stds, capsize=4, width=0.58, color=colors, alpha=0.35, edgecolor=colors, linewidth=1.3, label="3-seed mean ± seed SD")

        for xi, c in enumerate(COND_ORDER):
            for r in raw_by_cond[c]:
                s = int(r["seed"])
                val = float(r[metric]) * 100.0
                lbl = f"Seed {s}" if xi == 0 else None
                ax.scatter(
                    xi + offsets.get(s, 0.0),
                    val,
                    marker=SEED_MARKERS.get(s, "o"),
                    color=COND_COLORS[c],
                    edgecolor="black",
                    linewidth=0.6,
                    s=46,
                    zorder=5,
                    label=lbl,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(COND_ORDER)
        ylo = min(means) - max(stds) - 1.5
        yhi = max(means) + max(stds) + 1.5
        ax.set_ylim(max(0.0, ylo), yhi)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if ax is axes[0]:
            ax.legend(fontsize=8, frameon=True, loc="lower right")

    fig.suptitle(
        f"Stage 9B Multi-Seed Downstream Results ({mode.capitalize()}, {readout_tag}; error bars = 3-seed SD)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_downstream_f1_ap_multiseed")


def plot_fig2_paired_effects_multiseed(
    paired_seed_rows: Sequence[Dict[str, object]],
    bootstrap_rows: Sequence[Dict[str, object]],
    out_dir: Path,
    readout_tag: str = "relational_h128",
    mode: str = "finetuned",
) -> Dict[str, str]:
    """Fig 2: Paired M3 vs M2/M4 & M5 vs M2/M6/M3 effects across seeds + seed-avg doc-bootstrap 95% CI."""
    order = ["M3 - M2", "M3 - M4", "M5 - M6", "M5 - M2", "M5 - M3", "M1 - M0", "M2 - M1", "M6 - M3"]
    p_map = {
        str(r["comparison"]): r
        for r in paired_seed_rows
        if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode
    }
    b_map = {
        str(r["comparison"]): r
        for r in bootstrap_rows
        if str(r["readout_tag"]) == readout_tag
        and str(r["mode"]) == mode
        and str(r["seed"]) == "seed_avg"
    }
    comps = [c for c in order if c in p_map and c in b_map]
    y = np.arange(len(comps))

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), sharey=True)
    seed_offsets = {42: -0.18, 137: 0.0, 2026: 0.18}

    for ax, metric_key, boot_prefix, title, xlabel in [
        (axes[0], "f1", "f1", "A. Paired ΔE2E F1 (pp)", "ΔF1 (pp) — 3-seed mean & seed-avg 95% doc-bootstrap CI"),
        (axes[1], "ap", "ap", "B. Paired ΔE2E AP (pp)", "ΔAP (pp) — 3-seed mean & seed-avg 95% doc-bootstrap CI"),
    ]:
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        for yi, comp in enumerate(comps):
            pr = p_map[comp]
            br = b_map[comp]
            mean_v = float(br[f"obs_{boot_prefix}_diff_pp"])
            lo = float(br[f"{boot_prefix}_ci_low_pp"])
            hi = float(br[f"{boot_prefix}_ci_high_pp"])
            is_causal = comp in ("M3 - M2", "M3 - M4", "M5 - M6", "M5 - M2", "M5 - M3")
            col = "#7b2cbf" if comp.startswith("M5") else ("#d62728" if comp.startswith("M3") else "#1f77b4")

            ax.errorbar(
                mean_v,
                yi,
                xerr=[[mean_v - lo], [hi - mean_v]],
                fmt="D",
                color=col,
                ecolor=col,
                elinewidth=2.0,
                capsize=4,
                markersize=6,
                label=("Seed-avg ± 95% doc CI" if yi == 0 else None),
                zorder=4,
            )
            for s in (42, 137, 2026):
                sk = f"{metric_key}_diff_seed{s}_pp"
                if sk in pr:
                    ax.scatter(
                        float(pr[sk]),
                        yi + seed_offsets[s],
                        marker=SEED_MARKERS[s],
                        color="white" if is_causal else "#eeeeee",
                        edgecolor=col,
                        linewidth=1.1,
                        s=34,
                        zorder=5,
                        label=(f"Seed {s}" if yi == 0 else None),
                    )
        ax.set_yticks(y)
        ax.set_yticklabels(comps, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3, linestyle="--")
        if ax is axes[0]:
            ax.legend(fontsize=7.8, frameon=True, loc="lower left")

    fig.suptitle(
        f"Stage 9B Paired Contrasts Across 3 Seeds ({mode.capitalize()}, {readout_tag})",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_paired_effects_multiseed")


def plot_fig3_frozen_vs_finetuned_multiseed(
    downstream_rows: Sequence[Dict[str, object]],
    aggregate_rows: Sequence[Dict[str, object]],
    out_dir: Path,
    readout_tag: str = "relational_h128",
) -> Dict[str, str]:
    """Fig 3: Frozen vs Fine-Tuned F1 and AP across M0-M6 (3-seed mean +/- seed SD)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    x = np.arange(len(COND_ORDER))
    w = 0.36

    for ax, metric, title, ylabel in [
        (axes[0], "e2e_f1", "A. Frozen vs Fine-Tuned E2E F1", "E2E F1 (%)"),
        (axes[1], "e2e_ap", "B. Frozen vs Fine-Tuned E2E AP", "E2E AP (%)"),
    ]:
        for idx_m, (mode, col, shift, lbl) in enumerate(
            [("frozen", "#4c72b0", -w / 2, "Frozen probe (mean ± SD)"), ("finetuned", "#dd8452", w / 2, "Fine-tuned (mean ± SD)")]
        ):
            agg_m = {
                str(r["condition"]): r
                for r in aggregate_rows
                if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode
            }
            means = [float(agg_m[c][f"{metric}_mean_pct"]) for c in COND_ORDER]
            stds = [float(agg_m[c][f"{metric}_std_pp"]) for c in COND_ORDER]
            ax.bar(x + shift, means, yerr=stds, width=w, capsize=3.5, color=col, alpha=0.80, label=lbl)
            for xi, c in enumerate(COND_ORDER):
                pts = [
                    float(r[metric]) * 100.0
                    for r in downstream_rows
                    if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode and str(r["condition"]) == c
                ]
                ax.scatter([xi + shift] * len(pts), pts, color="black", s=16, zorder=5, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if ax is axes[0]:
            ax.legend(fontsize=8.2, frameon=True, loc="lower right")

    fig.suptitle(
        f"Stage 9B Frozen vs Fine-Tuned ({readout_tag}; bars = 3-seed mean ± SD, dots = seeds)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_frozen_vs_finetuned_multiseed")


def plot_fig4_relational_vs_concat_multiseed(
    downstream_rows: Sequence[Dict[str, object]],
    aggregate_rows: Sequence[Dict[str, object]],
    out_dir: Path,
    mode: str = "finetuned",
) -> Dict[str, str]:
    """Fig 4: Original concat_h256 vs Relational relational_h128 across M0-M6 (3-seed mean +/- SD)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    x = np.arange(len(COND_ORDER))
    w = 0.36

    for ax, metric, title, ylabel in [
        (axes[0], "e2e_f1", "A. E2E F1 by Classifier Readout", "E2E F1 (%)"),
        (axes[1], "e2e_ap", "B. E2E AP by Classifier Readout", "E2E AP (%)"),
    ]:
        for rtag, col, shift, lbl in [
            ("concat_h256", "#8c8c8c", -w / 2, "concat_h256 (393.7k params)"),
            ("relational_h128", "#7b2cbf", w / 2, "relational_h128 (393.5k params)"),
        ]:
            agg_m = {
                str(r["condition"]): r
                for r in aggregate_rows
                if str(r["readout_tag"]) == rtag and str(r["mode"]) == mode
            }
            means = [float(agg_m[c][f"{metric}_mean_pct"]) for c in COND_ORDER]
            stds = [float(agg_m[c][f"{metric}_std_pp"]) for c in COND_ORDER]
            ax.bar(x + shift, means, yerr=stds, width=w, capsize=3.5, color=col, alpha=0.82, label=lbl)
            for xi, c in enumerate(COND_ORDER):
                pts = [
                    float(r[metric]) * 100.0
                    for r in downstream_rows
                    if str(r["readout_tag"]) == rtag and str(r["mode"]) == mode and str(r["condition"]) == c
                ]
                ax.scatter([xi + shift] * len(pts), pts, color="black", s=16, zorder=5, alpha=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if ax is axes[0]:
            ax.legend(fontsize=8.2, frameon=True, loc="lower right")

    fig.suptitle(
        f"Stage 9B Readout Architecture Comparison ({mode.capitalize()}; 3-seed mean ± SD)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_relational_vs_concat_multiseed")


def plot_fig5_mlm_accuracy_vs_downstream(
    mlm_rows: Sequence[Dict[str, object]],
    downstream_rows: Sequence[Dict[str, object]],
    out_dir: Path,
    readout_tag: str = "relational_h128",
    mode: str = "finetuned",
) -> Dict[str, str]:
    """Fig 5: Fixed-dev causal-trigger MLM accuracy vs downstream E2E AP and PM-Edge AP across seeds."""
    mlm_lookup = {(str(r["condition"]), int(r["seed"])): r for r in mlm_rows}
    ds_lookup = {
        (str(r["condition"]), int(r["seed"])): r
        for r in downstream_rows
        if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for ax, ds_metric, title, ylabel in [
        (axes[0], "e2e_ap", "A. Causal MLM Acc vs Downstream E2E AP", "Fine-Tuned E2E AP (%)"),
        (axes[1], "participant_matched_ap", "B. Causal MLM Acc vs PM-Edge AP", "Fine-Tuned Participant-Matched AP (%)"),
    ]:
        for cond in COND_ORDER:
            seeds_here = [0] if cond == "M0" else [42, 137, 2026]
            xs, ys = [], []
            for s in seeds_here:
                mr = mlm_lookup.get((cond, s))
                ds_seed = 42 if cond == "M0" else s
                dr = ds_lookup.get((cond, ds_seed))
                if mr is None or dr is None:
                    continue
                x_v = float(mr["true_causal_acc"]) * 100.0
                y_v = float(dr[ds_metric]) * 100.0
                xs.append(x_v)
                ys.append(y_v)
                ax.scatter(
                    x_v,
                    y_v,
                    marker=SEED_MARKERS.get(s, "D"),
                    color=COND_COLORS[cond],
                    edgecolor="black",
                    linewidth=0.6,
                    s=55,
                    alpha=0.9,
                    label=(cond if s == seeds_here[0] else None),
                )
            if len(xs) > 1:
                ax.scatter(np.mean(xs), np.mean(ys), marker="X", color=COND_COLORS[cond], s=95, edgecolor="black", linewidth=0.8, zorder=6)
        ax.set_xlabel("Fixed-Dev True Causal Trigger MLM Accuracy (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, linestyle="--")
        if ax is axes[0]:
            ax.legend(fontsize=8, ncol=2, frameon=True, loc="lower right")

    fig.suptitle(
        "Stage 9B Intrinsic Causal MLM Accuracy vs Downstream Relation Identification (X = 3-seed mean)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_mlm_accuracy_vs_downstream")


def plot_fig6_pm_edge_and_directionality(
    downstream_rows: Sequence[Dict[str, object]],
    aggregate_rows: Sequence[Dict[str, object]],
    out_dir: Path,
    readout_tag: str = "relational_h128",
    mode: str = "finetuned",
) -> Dict[str, str]:
    """Fig 6: Participant-matched causal edge AP and reverse-direction rank accuracy across M0-M6 & 3 seeds."""
    agg_map = {
        str(r["condition"]): r
        for r in aggregate_rows
        if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode
    }
    raw_by_cond: Dict[str, List[Dict[str, object]]] = {c: [] for c in COND_ORDER}
    for r in downstream_rows:
        if str(r["readout_tag"]) == readout_tag and str(r["mode"]) == mode:
            raw_by_cond[str(r["condition"])].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    x = np.arange(len(COND_ORDER))
    offsets = {42: -0.13, 137: 0.0, 2026: 0.13}

    for ax, metric, title, ylabel in [
        (axes[0], "participant_matched_ap", "A. Participant-Matched Causal Edge AP", "PM-Edge AP (%)"),
        (axes[1], "dir_rank_acc", "B. Reverse-Direction Discrimination", "Directional Rank Accuracy (%)"),
    ]:
        means = [float(agg_map[c][f"{metric}_mean_pct"]) for c in COND_ORDER]
        stds = [float(agg_map[c][f"{metric}_std_pp"]) for c in COND_ORDER]
        cols = [COND_COLORS[c] for c in COND_ORDER]
        ax.bar(x, means, yerr=stds, capsize=4, width=0.58, color=cols, alpha=0.35, edgecolor=cols, linewidth=1.3)
        for xi, c in enumerate(COND_ORDER):
            for r in raw_by_cond[c]:
                s = int(r["seed"])
                ax.scatter(
                    xi + offsets.get(s, 0.0),
                    float(r[metric]) * 100.0,
                    marker=SEED_MARKERS.get(s, "o"),
                    color=COND_COLORS[c],
                    edgecolor="black",
                    linewidth=0.6,
                    s=45,
                    zorder=5,
                    label=(f"Seed {s}" if xi == 0 else None),
                )
        ax.set_xticks(x)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylim(min(means) - max(stds) - 1.5, max(means) + max(stds) + 1.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        if ax is axes[0]:
            ax.legend(fontsize=8, frameon=True, loc="lower right")

    fig.suptitle(
        f"Stage 9B Relational Disentanglement & Directionality ({mode.capitalize()}, {readout_tag}; error bars = 3-seed SD)",
        fontsize=11,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_pm_edge_and_directionality")


def plot_fig7_partner_visibility_multiseed(
    pv_results: Sequence[Dict[str, object]],
    pv_contrasts: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 7: Proximity-controlled partner-visibility MLM sensitivity across M5/M6 and all 3 seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: M5 vs M6 partner sensitivity CE across strata & seeds
    ax = axes[0]
    strata = ["all_paired", "proximity_matched_common_support"]
    stratum_lbls = ["All Paired\n(n=1,123)", "Proximity-Matched\n(n=375)"]
    x = np.arange(len(strata))
    w = 0.34
    for cond, col, shift in [("M5", "#7b2cbf", -w / 2), ("M6", "#17becf", w / 2)]:
        means, stds = [], []
        pts_list = []
        for st in strata:
            vals = [
                float(r["partner_sensitivity_ce"])
                for r in pv_results
                if str(r["condition"]) == cond and str(r["stratum"]) == st
            ]
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            pts_list.append(vals)
        ax.bar(x + shift, means, yerr=stds, width=w, capsize=4, color=col, alpha=0.72, label=f"{cond} (3-seed mean ± SD)")
        for xi, vals in enumerate(pts_list):
            ax.scatter([xi + shift] * len(vals), vals, color="black", s=24, zorder=5)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(stratum_lbls)
    ax.set_ylabel("Partner Sensitivity CE (Ctrl-Vis − True-Vis)")
    ax.set_title("A. Partner-Visibility MLM Sensitivity (M5 vs M6)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.2, frameon=True, loc="upper right")

    # Panel B: M5 - M6 ΔCE with 95% doc bootstrap CIs per seed and seed_avg
    ax = axes[1]
    seed_order = ["42", "137", "2026", "seed_avg"]
    y = np.arange(len(seed_order))
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for st, col, dy, lbl in [
        ("all_paired", "#4c72b0", -0.14, "All paired (95% doc CI)"),
        ("proximity_matched_common_support", "#d62728", 0.14, "Proximity-matched (95% doc CI)"),
    ]:
        for yi, s_lbl in enumerate(seed_order):
            c = next((r for r in pv_contrasts if str(r["stratum"]) == st and str(r["seed"]) == s_lbl), None)
            if c is None:
                continue
            v = float(c["m5_minus_m6_sensitivity_ce"])
            lo = float(c["ci_low"])
            hi = float(c["ci_high"])
            ax.errorbar(
                v,
                yi + dy,
                xerr=[[v - lo], [hi - v]],
                fmt="o" if s_lbl != "seed_avg" else "D",
                color=col,
                ecolor=col,
                capsize=3.5,
                markersize=6 if s_lbl != "seed_avg" else 7,
                label=(lbl if yi == 0 else None),
            )
    ax.set_yticks(y)
    ax.set_yticklabels(["Seed 42", "Seed 137", "Seed 2026", "3-Seed Avg"])
    ax.invert_yaxis()
    ax.set_xlabel("M5 − M6 Partner-Sensitivity ΔCE (95% doc-bootstrap CI)")
    ax.set_title("B. Proximity-Controlled M5 − M6 Contrast")
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.0, frameon=True, loc="lower right")

    fig.suptitle("Stage 9B Multi-Seed Partner-Visibility MLM Diagnostic", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_partner_visibility_multiseed")
