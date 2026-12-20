"""Stage 10 publication-quality figures (PNG + PDF) for locked held-out evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COND_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
COND_COLORS = {
    "M0": "#6c757d",
    "M1": "#4c72b0",
    "M2": "#2ca02c",
    "M3": "#d62728",
    "M4": "#ff9896",
    "M5": "#9467bd",
    "M6": "#c5b0d5",
}
SEED_MARKERS = {42: "o", 137: "s", 2026: "^"}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_fig1_heldout_f1_ap(
    downstream_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 1: Final held-out E2E F1 and AP across M0-M6 (finetuned relational_h128) with seed variability."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    ft_rel_agg = {
        str(r["condition"]): r
        for r in agg_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }
    ft_rel_runs = [
        r for r in downstream_rows if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    ]

    xs = np.arange(len(COND_ORDER))
    specs = [
        ("e2e_f1", "End-to-End Positive-Class F1 (%)", "Primary Endpoint: Held-Out E2E F1"),
        ("e2e_ap", "End-to-End Average Precision (%)", "Complementary Metric: Held-Out E2E AP"),
    ]
    for ax, (metric, ylabel, title) in zip(axes, specs):
        means = [float(ft_rel_agg[c][f"{metric}_mean_pct"]) for c in COND_ORDER]
        stds = [float(ft_rel_agg[c][f"{metric}_std_pp"]) for c in COND_ORDER]
        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=4,
            color=[COND_COLORS[c] for c in COND_ORDER],
            alpha=0.82,
            edgecolor="#222222",
            linewidth=0.7,
            zorder=2,
            error_kw={"elinewidth": 1.2, "ecolor": "#111111", "zorder": 3},
        )
        # Overlay individual seeds with horizontal jitter
        jitter = {42: -0.16, 137: 0.0, 2026: 0.16}
        for s in (42, 137, 2026):
            sx, sy = [], []
            for i, c in enumerate(COND_ORDER):
                match = [r for r in ft_rel_runs if r["condition"] == c and int(r["seed"]) == s]
                if match:
                    sx.append(i + jitter[s])
                    sy.append(float(match[0][metric]) * 100.0)
            ax.scatter(
                sx,
                sy,
                marker=SEED_MARKERS[s],
                s=34,
                facecolor="white",
                edgecolor="#111111",
                linewidth=0.9,
                label=f"Seed {s}",
                zorder=4,
            )

        # Sensible non-misleading y-axis showing clear context
        lo = max(0.0, min(means) - 3.5)
        hi = min(100.0, max(means) + 3.0)
        ax.set_ylim(lo, hi)
        for rect, m, sd in zip(bars, means, stds):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                m + sd + 0.25,
                f"{m:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, title="Individual seeds (bars = mean ± seed SD)")

    fig.suptitle(
        "Stage 10 Held-Out Evaluation (710 docs): Fine-Tuned relational_h128 across M0–M6 (3 Seeds)",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_heldout_f1_ap_multiseed")


def plot_fig2_paired_effects(
    bootstrap_rows: Sequence[Dict[str, object]],
    paired_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 2: Paired masking effects with 95% seed-averaged document-bootstrap CIs and individual seeds."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)

    comp_order = [
        ("M3 - M2", "primary"),
        ("M3 - M4", "primary"),
        ("M5 - M2", "primary"),
        ("M5 - M6", "primary"),
        ("M5 - M3", "secondary"),
        ("M1 - M0", "secondary"),
        ("M2 - M1", "secondary"),
        ("M2 - M0", "secondary"),
    ]
    b_map = {
        str(r["comparison"]): r
        for r in bootstrap_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128" and str(r["seed"]) == "seed_avg"
    }
    p_map = {
        str(r["comparison"]): r
        for r in paired_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }

    ys = np.arange(len(comp_order))[::-1]
    specs = [
        ("f1", "E2E F1 Difference (pp, 95% doc-bootstrap CI)", "Paired Effects: Held-Out E2E F1"),
        ("ap", "E2E AP Difference (pp, 95% doc-bootstrap CI)", "Paired Effects: Held-Out E2E AP"),
    ]

    for ax, (m, xlabel, title) in zip(axes, specs):
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
        ax.axhline(3.5, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
        for y, (comp, fam) in zip(ys, comp_order):
            br = b_map[comp]
            pr = p_map[comp]
            diff = float(br[f"{m}_diff_pp"])
            lo = float(br[f"{m}_ci_low_pp"])
            hi = float(br[f"{m}_ci_high_pp"])
            col = "#c0392b" if fam == "primary" else "#2c5f8a"
            ax.errorbar(
                diff,
                y,
                xerr=[[diff - lo], [hi - diff]],
                fmt="D",
                color=col,
                ecolor=col,
                elinewidth=2.0,
                capsize=4,
                markersize=6,
                zorder=3,
            )
            # Overlay individual seed paired differences
            for s in (42, 137, 2026):
                sv = float(pr[f"{m}_diff_seed{s}_pp"])
                ax.scatter(
                    sv,
                    y + (0.18 if s == 42 else (0.0 if s == 137 else -0.18)),
                    marker=SEED_MARKERS[s],
                    s=26,
                    facecolor="white",
                    edgecolor="#222222",
                    linewidth=0.8,
                    zorder=4,
                )
            p_raw = float(br[f"{m}_p_value"])
            p_holm = br.get(f"{m}_p_holm")
            ann = f"{diff:+.2f} pp (p={p_raw:.3f}" + (f", p_H={float(p_holm):.3f})" if p_holm not in (None, "") else ")")
            ax.text(hi + 0.08, y, ann, va="center", ha="left", fontsize=7.6)

        ax.set_xlabel(xlabel)
        ax.set_title(title)
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin, -1.2), max(xmax + 1.5, 2.2))

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(
        [f"{c}  [Primary]" if f == "primary" else f"{c}  [Sec.]" for c, f in comp_order]
    )
    # Legend for seed markers
    handles = [
        plt.Line2D([0], [0], marker=SEED_MARKERS[s], color="w", markerfacecolor="white", markeredgecolor="#222", markersize=6, label=f"Seed {s}")
        for s in (42, 137, 2026)
    ] + [
        plt.Line2D([0], [0], marker="D", color="#c0392b", markersize=6, label="Primary mean ± 95% doc-boot CI"),
        plt.Line2D([0], [0], marker="D", color="#2c5f8a", markersize=6, label="Secondary mean ± 95% doc-boot CI"),
    ]
    axes[1].legend(handles=handles, loc="lower right", frameon=True, fontsize=7.8)
    fig.suptitle(
        "Stage 10 Paired Masking Effects on Held-Out Eval (Fine-Tuned relational_h128; 2,000 Doc Resamples)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_paired_effects_heldout")


def plot_fig3_dev_vs_heldout(
    dev_vs_ho_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 3: Development (Stage 9B) vs Held-Out (Stage 10) condition means and paired contrasts."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    cond_rows = {
        str(r["label"]): r
        for r in dev_vs_ho_rows
        if r["row_type"] == "condition" and r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }
    cont_rows = {
        str(r["label"]): r
        for r in dev_vs_ho_rows
        if r["row_type"] == "contrast" and r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }

    xs = np.arange(len(COND_ORDER))
    w = 0.36
    for ax, metric, title in [
        (axes[0], "f1", "Condition E2E F1: Dev vs. Held-Out"),
        (axes[1], "ap", "Condition E2E AP: Dev vs. Held-Out"),
    ]:
        d_m = [float(cond_rows[c][f"dev_{metric}_mean"]) for c in COND_ORDER]
        d_s = [float(cond_rows[c][f"dev_{metric}_std"]) for c in COND_ORDER]
        h_m = [float(cond_rows[c][f"heldout_{metric}_mean"]) for c in COND_ORDER]
        h_s = [float(cond_rows[c][f"heldout_{metric}_std"]) for c in COND_ORDER]
        ax.bar(xs - w / 2, d_m, w, yerr=d_s, capsize=3, color="#5b84b1", label="internal_dev (291 docs)", edgecolor="#222", lw=0.6)
        ax.bar(xs + w / 2, h_m, w, yerr=h_s, capsize=3, color="#fc766a", label="held_out_eval (710 docs)", edgecolor="#222", lw=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylabel(f"E2E {metric.upper()} (%) — Mean ± Seed SD")
        ax.set_title(title)
        lo = max(0.0, min(d_m + h_m) - 3.5)
        hi = min(100.0, max(d_m + h_m) + 3.0)
        ax.set_ylim(lo, hi)
        ax.legend(loc="lower right", frameon=True)

    # Panel 3: Primary + key secondary contrasts (dev vs heldout) for F1 and AP
    c_list = ["M3 - M2", "M3 - M4", "M5 - M2", "M5 - M6", "M1 - M0", "M2 - M1"]
    ax = axes[2]
    xc = np.arange(len(c_list))
    ax.axhline(0.0, color="#222", linestyle="--", linewidth=0.9)
    ax.plot(xc, [float(cont_rows[c]["dev_f1_mean"]) for c in c_list], "o-", color="#1f77b4", label="Dev ΔF1 (pp)", lw=1.6)
    ax.plot(xc, [float(cont_rows[c]["heldout_f1_mean"]) for c in c_list], "s-", color="#d62728", label="Held-out ΔF1 (pp)", lw=1.6)
    ax.plot(xc, [float(cont_rows[c]["dev_ap_mean"]) for c in c_list], "o--", color="#1f77b4", alpha=0.6, label="Dev ΔAP (pp)", lw=1.3)
    ax.plot(xc, [float(cont_rows[c]["heldout_ap_mean"]) for c in c_list], "s--", color="#d62728", alpha=0.6, label="Held-out ΔAP (pp)", lw=1.3)
    ax.set_xticks(xc)
    ax.set_xticklabels(c_list, rotation=28, ha="right")
    ax.set_ylabel("3-Seed Mean Paired Effect (pp)")
    ax.set_title("Contrast Replication: Dev vs. Held-Out")
    ax.legend(loc="best", frameon=True, fontsize=7.5)

    fig.suptitle(
        "Development (Stage 9B) vs. Locked Held-Out (Stage 10) Comparison — Fine-Tuned relational_h128",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_dev_vs_heldout")


def plot_fig4_frozen_vs_finetuned(
    downstream_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 4: Frozen vs. Fine-tuned held-out performance across M0-M6 (relational_h128 & concat_h256)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    agg_map = {(r["mode"], r["readout_tag"], r["condition"]): r for r in agg_rows}

    xs = np.arange(len(COND_ORDER))
    for ax, metric, ylabel in [
        (axes[0], "e2e_f1", "Held-Out E2E F1 (%) — Mean ± Seed SD"),
        (axes[1], "e2e_ap", "Held-Out E2E AP (%) — Mean ± Seed SD"),
    ]:
        for mode, rtag, col, ls, mk, label in [
            ("finetuned", "relational_h128", "#d62728", "-", "o", "Fine-tuned relational_h128 (Primary)"),
            ("finetuned", "concat_h256", "#ff7f0e", "--", "s", "Fine-tuned concat_h256"),
            ("frozen", "relational_h128", "#1f77b4", "-", "^", "Frozen relational_h128"),
            ("frozen", "concat_h256", "#2ca02c", "--", "v", "Frozen concat_h256"),
        ]:
            means = [float(agg_map[(mode, rtag, c)][f"{metric}_mean_pct"]) for c in COND_ORDER]
            stds = [float(agg_map[(mode, rtag, c)][f"{metric}_std_pp"]) for c in COND_ORDER]
            ax.errorbar(xs, means, yerr=stds, fmt=mk + ls, color=col, capsize=3, lw=1.8, markersize=5.5, label=label)
        ax.set_xticks(xs)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylabel(ylabel)
        ax.set_title(f"Frozen vs. Fine-Tuned: {metric.upper()}")
        ax.legend(loc="best", frameon=True, fontsize=8)

    fig.suptitle(
        "Stage 10 Held-Out Evaluation: Frozen Encoder Probes vs. End-to-End Fine-Tuning (3 Seeds)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_frozen_vs_finetuned_heldout")


def plot_fig5_relational_vs_concat(
    agg_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 5: Relational vs. Concatenation classifier comparison and per-condition readout gains."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    agg_map = {(r["mode"], r["readout_tag"], r["condition"]): r for r in agg_rows}

    xs = np.arange(len(COND_ORDER))
    w = 0.36
    for ax, mode, title in [
        (axes[0], "finetuned", "Fine-Tuned: Readout Gain (relational_h128 - concat_h256)"),
        (axes[1], "frozen", "Frozen Probe: Readout Gain (relational_h128 - concat_h256)"),
    ]:
        df1 = [
            float(agg_map[(mode, "relational_h128", c)]["e2e_f1_mean_pct"])
            - float(agg_map[(mode, "concat_h256", c)]["e2e_f1_mean_pct"])
            for c in COND_ORDER
        ]
        dap = [
            float(agg_map[(mode, "relational_h128", c)]["e2e_ap_mean_pct"])
            - float(agg_map[(mode, "concat_h256", c)]["e2e_ap_mean_pct"])
            for c in COND_ORDER
        ]
        ax.axhline(0.0, color="#222", lw=0.9, ls="--")
        b1 = ax.bar(xs - w / 2, df1, w, color="#3b7ea1", edgecolor="#222", lw=0.6, label="ΔE2E F1 (pp)")
        b2 = ax.bar(xs + w / 2, dap, w, color="#e69f00", edgecolor="#222", lw=0.6, label="ΔE2E AP (pp)")
        for bars in (b1, b2):
            for rect in bars:
                v = rect.get_height()
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    v + (0.06 if v >= 0 else -0.14),
                    f"{v:+.2f}",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=7.3,
                )
        ax.set_xticks(xs)
        ax.set_xticklabels(COND_ORDER)
        ax.set_ylabel("Relational − Concat Gain (pp)")
        ax.set_title(title)
        ax.legend(loc="best", frameon=True)

    fig.suptitle(
        "Stage 10 Held-Out Evaluation: Parameter-Matched Relational Readout vs. Original Concatenation",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_relational_vs_concat_heldout")


def plot_fig6_stratified_error_analysis(
    agg_rows: Sequence[Dict[str, object]],
    strat_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 6: Stratified error analysis (relation type, sentence/distance recall, Group FPR, PM-AP & DirAcc)."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    ft_rel = {
        str(r["condition"]): r
        for r in agg_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }
    strat_ft = {
        (str(r["condition"]), str(r["stratum"])): r
        for r in strat_rows
        if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }

    # Panel A: Recall strata for M0, M2, M3, M5 (3-seed mean)
    strata_a = [
        ("cause_recall", "CAUSE"),
        ("precond_recall", "PRECOND"),
        ("within_sent_recall", "Intra-sent"),
        ("cross_sent_recall", "Cross-sent"),
        ("dist_near_0_15_recall", "0–15w"),
        ("dist_mid_16_60_recall", "16–60w"),
        ("dist_far_61_plus_recall", "61+w"),
    ]
    sel_conds = ["M0", "M2", "M3", "M5"]
    xa = np.arange(len(strata_a))
    bw = 0.19
    for idx, c in enumerate(sel_conds):
        vals = [float(strat_ft[(c, sk)]["mean_pct"]) for sk, _ in strata_a]
        axes[0].bar(
            xa + (idx - 1.5) * bw,
            vals,
            bw,
            color=COND_COLORS[c],
            edgecolor="#222",
            lw=0.5,
            label=c,
        )
    axes[0].set_xticks(xa)
    axes[0].set_xticklabels([lbl for _, lbl in strata_a], rotation=28, ha="right")
    axes[0].set_ylabel("End-to-End Recall (%)")
    axes[0].set_title("A. Recall by Type, Scope & Distance")
    axes[0].legend(loc="upper right", frameon=True, ncol=2)

    # Panel B: Normalized Negative FPR by causal-participant group across M0-M6
    xb = np.arange(len(COND_ORDER))
    for gkey, glbl, col, mk in [
        ("group0_fpr", "Group 0 (Neither causal)", "#4c72b0", "o"),
        ("group1_fpr", "Group 1 (One causal)", "#dd8452", "s"),
        ("group2_fpr", "Group 2 (Both causal)", "#c44e52", "^"),
        ("reverse_fpr", "Reverse-direction neg.", "#8172b3", "D"),
    ]:
        ys_g = [float(strat_ft[(c, gkey)]["mean_pct"]) for c in COND_ORDER]
        sd_g = [float(strat_ft[(c, gkey)]["std_pp"]) for c in COND_ORDER]
        axes[1].errorbar(xb, ys_g, yerr=sd_g, fmt=mk + "-", color=col, capsize=3, lw=1.6, label=glbl)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(COND_ORDER)
    axes[1].set_ylabel("False Positive Rate (%)")
    axes[1].set_title("B. Normalized Negative FPR by Group")
    axes[1].legend(loc="best", frameon=True, fontsize=7.8)

    # Panel C: Participant-matched Edge AP & Directional Ranking Accuracy
    xc = np.arange(len(COND_ORDER))
    pm_m = [float(ft_rel[c]["participant_matched_ap_mean_pct"]) for c in COND_ORDER]
    pm_s = [float(ft_rel[c]["participant_matched_ap_std_pp"]) for c in COND_ORDER]
    dr_m = [float(ft_rel[c]["dir_rank_acc_mean_pct"]) for c in COND_ORDER]
    dr_s = [float(ft_rel[c]["dir_rank_acc_std_pp"]) for c in COND_ORDER]
    ax_c = axes[2]
    ax_c2 = ax_c.twinx()
    l1 = ax_c.errorbar(xc - 0.08, pm_m, yerr=pm_s, fmt="o-", color="#2c5f8a", capsize=3, lw=1.8, label="Participant-Matched AP (%)")
    l2 = ax_c2.errorbar(xc + 0.08, dr_m, yerr=dr_s, fmt="s--", color="#c0392b", capsize=3, lw=1.8, label="Directional Rank Acc (%)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(COND_ORDER)
    ax_c.set_ylabel("Participant-Matched AP (%)", color="#2c5f8a")
    ax_c2.set_ylabel("Directional Ranking Accuracy (%)", color="#c0392b")
    ax_c.set_ylim(max(0.0, min(pm_m) - 3.0), min(100.0, max(pm_m) + 3.0))
    ax_c2.set_ylim(max(0.0, min(dr_m) - 3.0), min(100.0, max(dr_m) + 2.0))
    ax_c.set_title("C. Edge Discrimination & Directionality")
    ax_c.legend([l1, l2], ["Participant-Matched AP (%)", "Directional Rank Acc (%)"], loc="lower right", frameon=True, fontsize=7.8)
    ax_c2.spines["top"].set_visible(False)

    fig.suptitle(
        "Stage 10 Held-Out Stratified Error Analysis (Fine-Tuned relational_h128; 3-Seed Mean ± Seed SD)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_stratified_error_analysis")


def plot_fig7_mlm_vs_downstream(
    mlm_rows: Sequence[Dict[str, object]],
    downstream_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 7: MLM causal-trigger reconstruction improvement vs held-out downstream improvement."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    m0_mlm = [r for r in mlm_rows if r["condition"] == "M0"][0]
    m0_causal_acc = float(m0_mlm["true_causal_acc"]) * 100.0
    mlm_map = {(str(r["condition"]), int(r["seed"])): float(r["true_causal_acc"]) * 100.0 - m0_causal_acc for r in mlm_rows if r["condition"] != "M0"}

    # Downstream M0 baseline per (mode, seed)
    ds_map = {
        (str(r["mode"]), str(r["readout_tag"]), str(r["condition"]), int(r["seed"])): r
        for r in downstream_rows
    }

    panels = [
        (axes[0], "finetuned", "e2e_f1", "Δ Held-Out Fine-Tuned E2E F1 vs. M0 (pp)", "Fine-Tuned relational_h128: ΔCausal MLM Acc vs. ΔE2E F1"),
        (axes[1], "frozen", "e2e_ap", "Δ Held-Out Frozen E2E AP vs. M0 (pp)", "Frozen relational_h128: ΔCausal MLM Acc vs. ΔE2E AP"),
    ]

    for ax, mode, metric, ylabel, title in panels:
        ax.axhline(0.0, color="#666", ls=":", lw=0.9)
        xs_all, ys_all = [], []
        for cond in ["M1", "M2", "M3", "M4", "M5", "M6"]:
            cx, cy = [], []
            for s in (42, 137, 2026):
                dx = mlm_map[(cond, s)]
                m0_val = float(ds_map[(mode, "relational_h128", "M0", s)][metric]) * 100.0
                c_val = float(ds_map[(mode, "relational_h128", cond, s)][metric]) * 100.0
                dy = c_val - m0_val
                cx.append(dx)
                cy.append(dy)
                xs_all.append(dx)
                ys_all.append(dy)
                ax.scatter(
                    dx,
                    dy,
                    marker=SEED_MARKERS[s],
                    s=45,
                    color=COND_COLORS[cond],
                    alpha=0.55,
                    edgecolor="#222",
                    linewidth=0.6,
                    zorder=3,
                )
            mx, my = float(np.mean(cx)), float(np.mean(cy))
            ax.scatter(mx, my, marker="D", s=90, color=COND_COLORS[cond], edgecolor="#111", linewidth=1.2, label=cond, zorder=5)
            ax.annotate(cond, (mx, my), textcoords="offset points", xytext=(6, 4), fontsize=8.5, fontweight="bold")

        # Correlation across M2-M6 (event-budget-matched) and across M1-M6
        r_all = float(np.corrcoef(xs_all, ys_all)[0, 1]) if len(xs_all) > 2 else 0.0
        # M2-M6 subset
        m26_x, m26_y = [], []
        for cond in ["M2", "M3", "M4", "M5", "M6"]:
            for s in (42, 137, 2026):
                m26_x.append(mlm_map[(cond, s)])
                m26_y.append(
                    (float(ds_map[(mode, "relational_h128", cond, s)][metric]) - float(ds_map[(mode, "relational_h128", "M0", s)][metric])) * 100.0
                )
        r_m26 = float(np.corrcoef(m26_x, m26_y)[0, 1]) if len(m26_x) > 2 else 0.0
        ax.text(
            0.03,
            0.96,
            f"Pearson r (M1–M6): {r_all:+.2f}\nPearson r (M2–M6): {r_m26:+.2f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85, "edgecolor": "#ccc"},
        )
        ax.set_xlabel("Δ Causal-Trigger MLM Accuracy vs. M0 (pp, Stage 9B Fixed Dev Masks)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, ncol=3, title="Condition (diamonds = 3-seed mean)")

    fig.suptitle(
        "MLM Causal-Trigger Reconstruction Gain vs. Held-Out Downstream Causality Gain (3 Seeds)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_mlm_vs_downstream_heldout")


def generate_all_stage10_figures(
    downstream_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    paired_rows: Sequence[Dict[str, object]],
    bootstrap_rows: Sequence[Dict[str, object]],
    strat_rows: Sequence[Dict[str, object]],
    dev_vs_ho_rows: Sequence[Dict[str, object]],
    mlm_rows: Sequence[Dict[str, object]],
    figures_dir: Path,
) -> Dict[str, Dict[str, str]]:
    """Generate all 7 required Stage 10 publication figures (PNG + PDF)."""
    generators = [
        ("fig1_heldout_f1_ap_multiseed", lambda: plot_fig1_heldout_f1_ap(downstream_rows, agg_rows, figures_dir)),
        ("fig2_paired_effects_heldout", lambda: plot_fig2_paired_effects(bootstrap_rows, paired_rows, figures_dir)),
        ("fig3_dev_vs_heldout", lambda: plot_fig3_dev_vs_heldout(dev_vs_ho_rows, figures_dir)),
        ("fig4_frozen_vs_finetuned_heldout", lambda: plot_fig4_frozen_vs_finetuned(downstream_rows, agg_rows, figures_dir)),
        ("fig5_relational_vs_concat_heldout", lambda: plot_fig5_relational_vs_concat(agg_rows, figures_dir)),
        ("fig6_stratified_error_analysis", lambda: plot_fig6_stratified_error_analysis(agg_rows, strat_rows, figures_dir)),
        ("fig7_mlm_vs_downstream_heldout", lambda: plot_fig7_mlm_vs_downstream(mlm_rows, downstream_rows, figures_dir)),
    ]
    manifest: Dict[str, Dict[str, str]] = {}
    for name, fn in generators:
        png_p, pdf_p = fn()
        manifest[name] = {"png": str(png_p), "pdf": str(pdf_p)}
    return manifest
