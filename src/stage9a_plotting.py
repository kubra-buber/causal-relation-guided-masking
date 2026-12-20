"""Publication-quality PNG + PDF plots for Stage 9A (8 figures, Section 17)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COND_ORDER = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
MLM_ORDER = ["M1", "M2", "M3", "M4", "M5", "M6"]
COND_COLORS = {
    "M0": "#555555",
    "M1": "#1f77b4",
    "M2": "#2ca02c",
    "M3": "#d62728",
    "M4": "#ff7f0e",
    "M5": "#7b2cbf",
    "M6": "#17becf",
}
COND_MARKERS = {
    "M0": "s",
    "M1": "o",
    "M2": "^",
    "M3": "D",
    "M4": "v",
    "M5": "P",
    "M6": "X",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_fig1_mlm_loss_vs_updates(
    train_step_rows: Sequence[Dict],
    val_history_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 1: Training loss (smoothed) & fixed-dev MLM CE vs updates 0..3,000 across M1-M6."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Panel A: Smoothed training loss (rolling 50 updates)
    ax = axes[0]
    by_m_tr: Dict[str, List[tuple]] = defaultdict(list)
    for r in train_step_rows:
        by_m_tr[str(r["method"])].append((int(r["update"]), float(r["train_loss"])))
    for m in MLM_ORDER:
        pts = sorted(by_m_tr.get(m, []))
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], dtype=np.float64)
        ys = np.array([p[1] for p in pts], dtype=np.float64)
        win = min(50, max(1, len(ys) // 20))
        if win > 1:
            kernel = np.ones(win) / win
            ys_s = np.convolve(ys, kernel, mode="valid")
            xs_s = xs[win - 1 :]
        else:
            xs_s, ys_s = xs, ys
        ax.plot(xs_s, ys_s, label=m, color=COND_COLORS[m], lw=1.7)
    for ms in (500, 1500, 3000):
        ax.axvline(ms, color="#888888", ls=":", lw=1.0, alpha=0.75)
    ax.set_xlabel("Successful Optimizer Updates")
    ax.set_ylabel("Training MLM Cross-Entropy (50-step rolling mean)")
    ax.set_title("A. Training MLM Loss Trajectory (M1–M6)")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(ncol=3, fontsize=8.5, frameon=True, loc="upper right")

    # Panel B: Fixed internal_dev MLM CE
    ax = axes[1]
    by_m_val: Dict[str, List[tuple]] = defaultdict(list)
    m0_ce = None
    for r in val_history_rows:
        u = int(r["update"])
        ce = float(r["mean_ce"])
        by_m_val[str(r["method"])].append((u, ce))
        if u == 0 and m0_ce is None:
            m0_ce = ce
    for m in MLM_ORDER:
        pts = sorted(by_m_val.get(m, []))
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, label=m, color=COND_COLORS[m], marker=COND_MARKERS[m], ms=4.2, lw=1.6)
    if m0_ce is not None:
        ax.axhline(m0_ce, color=COND_COLORS["M0"], ls="--", lw=1.2, label=f"M0 base ({m0_ce:.3f})")
    for ms in (500, 1500, 3000):
        ax.axvline(ms, color="#888888", ls=":", lw=1.0, alpha=0.75)
    ax.set_xlabel("Successful Optimizer Updates")
    ax.set_ylabel("Fixed internal_dev MLM Cross-Entropy (↓ better)")
    ax.set_title("B. Fixed-Dev Validation MLM Loss (0–3,000 Updates)")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(ncol=2, fontsize=8.0, frameon=True, loc="upper right")

    fig.suptitle("Stage 9A Intermediate MLM Optimization Trajectories (Common 3,000-Update Schedule, Seed 42)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_mlm_loss_vs_updates")


def plot_fig2_mlm_accuracy_vs_updates(
    val_history_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 2: Fixed-dev overall, true-causal-trigger, and other-event-trigger MLM accuracy vs updates."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.3), sharex=True)
    panels = [
        ("accuracy", "A. Overall Masked-Token Accuracy (%)", "dev_acc"),
        ("true_causal_acc", "B. True Causal Trigger Accuracy (%)", "causal_acc"),
        ("other_event_acc", "C. Other Event Trigger Accuracy (%)", "other_acc"),
    ]
    by_m: Dict[str, List[Dict]] = defaultdict(list)
    for r in val_history_rows:
        by_m[str(r["method"])].append(r)

    for ax, (col, title, _) in zip(axes, panels):
        m0_val = None
        for m in MLM_ORDER:
            pts = sorted(by_m.get(m, []), key=lambda x: int(x["update"]))
            if not pts:
                continue
            xs = [int(p["update"]) for p in pts]
            ys = [float(p[col]) * 100.0 for p in pts]
            if m0_val is None and xs and xs[0] == 0:
                m0_val = ys[0]
            ax.plot(xs, ys, label=m, color=COND_COLORS[m], marker=COND_MARKERS[m], ms=4.0, lw=1.6)
        if m0_val is not None:
            ax.axhline(m0_val, color=COND_COLORS["M0"], ls="--", lw=1.1, alpha=0.85, label=f"M0 ({m0_val:.1f}%)")
        for ms in (500, 1500, 3000):
            ax.axvline(ms, color="#888888", ls=":", lw=0.9, alpha=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Successful Optimizer Updates")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.3, ls="--")
    axes[0].legend(ncol=2, fontsize=8.0, frameon=True, loc="lower right")
    fig.suptitle("Stage 9A Fixed-Dev Stratified MLM Accuracy Trajectories (0–3,000 Updates)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_mlm_accuracy_vs_updates")


def plot_fig3_exposure_coverage_saturation(
    exposure_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 3: Unique causal coverage, 100% saturation, and degree/frequency concentration across 500/1500/3000."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.5))
    by_m: Dict[str, List[Dict]] = defaultdict(list)
    for r in exposure_rows:
        by_m[str(r["method"])].append(r)

    # Panel A: Unique causal coverage & 100% saturation rate vs updates
    ax = axes[0]
    for m in MLM_ORDER:
        pts = sorted(by_m.get(m, []), key=lambda x: int(x["milestone_update"]))
        if not pts:
            continue
        xs = [int(p["milestone_update"]) for p in pts]
        cov = [float(p["unique_causal_coverage_pct"]) for p in pts]
        sat = [float(p["saturated_100pct_rate_pct"]) for p in pts]
        ax.plot(xs, cov, color=COND_COLORS[m], marker=COND_MARKERS[m], lw=1.8, ms=6, label=f"{m} cov")
        ax.plot(xs, sat, color=COND_COLORS[m], marker=COND_MARKERS[m], lw=1.3, ls="--", ms=4.5, alpha=0.8)
    ax.set_xticks([500, 1500, 3000])
    ax.set_ylim(-2, 106)
    ax.set_xlabel("Milestone Update")
    ax.set_ylabel("Percentage of Unique Causal Trigger Positions (%)")
    ax.set_title("A. Unique Causal Coverage (solid) & 100%-Saturation (dashed)")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(ncol=3, fontsize=8.0, frameon=True, loc="center right")

    # Panel B: Cumulative exposure at 3,000 updates — mean sel count, high-deg share, freq-word share
    ax = axes[1]
    at_3k = {str(r["method"]): r for r in exposure_rows if int(r["milestone_update"]) == 3000}
    methods_p = [m for m in MLM_ORDER if m in at_3k]
    x = np.arange(len(methods_p))
    w = 0.26
    hd_s = [float(at_3k[m]["high_deg_ge3_exposure_share_pct"]) for m in methods_p]
    fw_s = [float(at_3k[m]["freq_word_ge20_exposure_share_pct"]) for m in methods_p]
    rep_s = [float(at_3k[m]["repeated_ge50pct_rate_pct"]) for m in methods_p]
    hd_base = float(at_3k[methods_p[0]]["high_deg_ge3_base_share_pct"]) if methods_p else 0.0
    fw_base = float(at_3k[methods_p[0]]["freq_word_ge20_base_share_pct"]) if methods_p else 0.0

    b1 = ax.bar(x - w, hd_s, width=w, color="#4c72b0", label=f"High-deg (≥3) share (base={hd_base:.1f}%)")
    b2 = ax.bar(x, fw_s, width=w, color="#dd8452", label=f"Freq trigger (≥20) share (base={fw_base:.1f}%)")
    b3 = ax.bar(x + w, rep_s, width=w, color="#7b2cbf", label="Pos. selected ≥50% of exposures (%)")
    ax.axhline(hd_base, color="#4c72b0", ls=":", lw=1.1, alpha=0.8)
    ax.axhline(fw_base, color="#dd8452", ls=":", lw=1.1, alpha=0.8)
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(methods_p)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Exposure Concentration & Repetition at 3,000 Updates")
    ax.grid(axis="y", alpha=0.3, ls="--")
    ax.legend(fontsize=7.6, frameon=True, loc="upper left")

    fig.suptitle("Stage 9A Training-Stream Causal Exposure Coverage, Saturation, and Concentration", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_exposure_coverage_saturation")


def plot_fig4_partner_visibility_vs_updates(
    pv_rows: Sequence[Dict],
    pv_contrasts: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 4: Partner-visibility MLM sensitivity across M0-M6 & M5-M6 contrast (full vs proximity-matched)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Panel A: partner_sensitivity_ce trajectories on all_paired (solid) and proximity_matched (dashed for M5/M6)
    ax = axes[0]
    by_cm: Dict[tuple, List[tuple]] = defaultdict(list)
    m0_all = m0_pm = None
    for r in pv_rows:
        cond = str(r["condition"])
        ms = int(r["milestone_update"])
        st = str(r["stratum"])
        val = float(r["partner_sensitivity_ce"])
        if cond == "M0":
            if st == "all_paired":
                m0_all = val
            elif st == "proximity_matched_common_support":
                m0_pm = val
        elif st == "all_paired":
            by_cm[(cond, "all")].append((ms, val))
        elif st == "proximity_matched_common_support" and cond in ("M5", "M6"):
            by_cm[(cond, "pm")].append((ms, val))

    for m in MLM_ORDER:
        pts = sorted(by_cm.get((m, "all"), []))
        if not pts:
            continue
        xs = ([0] if m0_all is not None else []) + [p[0] for p in pts]
        ys = ([m0_all] if m0_all is not None else []) + [p[1] for p in pts]
        ax.plot(xs, ys, label=m, color=COND_COLORS[m], marker=COND_MARKERS[m], lw=1.7, ms=5.5)
    for m in ("M5", "M6"):
        pts = sorted(by_cm.get((m, "pm"), []))
        if pts:
            xs = ([0] if m0_pm is not None else []) + [p[0] for p in pts]
            ys = ([m0_pm] if m0_pm is not None else []) + [p[1] for p in pts]
            ax.plot(xs, ys, label=f"{m} (prox-matched)", color=COND_COLORS[m], ls="--", marker="o", lw=1.3, ms=4.0, alpha=0.8)
    ax.axhline(0.0, color="#666666", lw=0.9, ls=":")
    ax.set_xticks([0, 500, 1500, 3000])
    ax.set_xlabel("MLM Updates")
    ax.set_ylabel("Partner-Visibility CE Sensitivity (ctrl_CE − true_CE, ↑ better)")
    ax.set_title("A. Partner-Visibility MLM Sensitivity Across Updates")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(ncol=2, fontsize=7.6, frameon=True, loc="center right", bbox_to_anchor=(0.99, 0.44))

    # Panel B: M5 - M6 contrast with 95% doc bootstrap CI (all_paired vs proximity-matched)
    ax = axes[1]
    milestones = sorted({int(c["milestone_update"]) for c in pv_contrasts})
    x = np.arange(len(milestones))
    offsets = {"all_paired": -0.14, "proximity_matched_common_support": 0.14}
    styles = {
        "all_paired": ("#7b2cbf", "o", "All paired items (n=1,123)"),
        "proximity_matched_common_support": ("#17becf", "s", "Proximity-matched common support"),
    }
    for st in ("all_paired", "proximity_matched_common_support"):
        col, mk, lbl = styles[st]
        sub = {int(c["milestone_update"]): c for c in pv_contrasts if str(c["stratum"]) == st}
        if not sub:
            continue
        xs = [i + offsets[st] for i, ms in enumerate(milestones) if ms in sub]
        ys = [float(sub[ms]["m5_minus_m6_sensitivity_ce"]) for ms in milestones if ms in sub]
        yerr_lo = [y - float(sub[ms]["ci_low"]) for y, ms in zip(ys, [m for m in milestones if m in sub])]
        yerr_hi = [float(sub[ms]["ci_high"]) - y for y, ms in zip(ys, [m for m in milestones if m in sub])]
        n_item = next(iter(sub.values()))["num_items"]
        lbl_u = lbl if st == "all_paired" else f"Proximity-matched (n={n_item})"
        ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], fmt=mk, color=col, capsize=4, lw=1.6, ms=6.5, label=lbl_u)
        for xi, yi in zip(xs, ys):
            ax.annotate(f"{yi:+.4f}", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=7.5, color=col)
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{ms:,}" for ms in milestones])
    ax.set_xlabel("MLM Updates")
    ax.set_ylabel("M5 − M6 Partner-Visibility Sensitivity (ΔCE)")
    ax.set_title("B. M5 − M6 Paired Contrast (95% Doc Bootstrap CI)")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(fontsize=8.0, frameon=True, loc="best")

    fig.suptitle("Stage 9A Paired Partner-Visibility MLM Diagnostic (All Items vs. Proximity-Matched Subset)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_partner_visibility_vs_updates")


def plot_fig5_repr_and_probes_vs_updates(
    repr_rows: Sequence[Dict],
    probe_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 5: Layer-6 representation divergence & Layer-6 Probes A/B/C across 0/500/1500/3000."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))

    # Panel A: Layer-6 true_causal_trigger rel_L2 divergence (vs M0 and key pairwise)
    ax = axes[0, 0]
    by_pair: Dict[tuple, List[tuple]] = defaultdict(list)
    for r in repr_rows:
        if int(r["layer"]) == 6 and str(r["group"]) == "true_causal_trigger":
            by_pair[(str(r["model_a"]), str(r["model_b"]))].append((int(r["milestone_update"]), float(r["rel_l2_mean"]) * 100.0))

    pair_styles = [
        (("M5", "M0"), "M5 vs M0", COND_COLORS["M5"], "-", "P"),
        (("M3", "M0"), "M3 vs M0", COND_COLORS["M3"], "-", "D"),
        (("M1", "M0"), "M1 vs M0", COND_COLORS["M1"], "-", "o"),
        (("M5", "M6"), "M5 vs M6", "#7b2cbf", "--", "X"),
        (("M3", "M2"), "M3 vs M2", "#d62728", "--", "^"),
        (("M3", "M4"), "M3 vs M4", "#ff7f0e", ":", "v"),
        (("M5", "M3"), "M5 vs M3", "#2ca02c", ":", "s"),
    ]
    for key, lbl, col, ls, mk in pair_styles:
        pts = sorted(by_pair.get(key, []))
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], label=lbl, color=col, ls=ls, marker=mk, lw=1.7, ms=5.5)
    ax.set_xticks([500, 1500, 3000])
    ax.set_xlabel("MLM Updates")
    ax.set_ylabel("Layer-6 Relative L2 Distance (%)")
    ax.set_title("A. Layer-6 Representation Divergence (Causal Triggers)")
    ax.grid(alpha=0.3, ls="--")
    ax.legend(ncol=2, fontsize=7.8, frameon=True, loc="upper left")

    # Panels B, C, D: Probe A (AP), Probe B (AP), Probe C (dir_rank_acc)
    probe_specs = [
        (axes[0, 1], "probe_A_participation_event_mean", "ap", "B. Probe A: Causal Participation AP (%)"),
        (axes[1, 0], "probe_B_edge_linear_participant_matched", "ap", "C. Probe B: Participant-Matched Edge AP (%)"),
        (axes[1, 1], "probe_C_direction_linear", "dir_rank_acc", "D. Probe C: Reverse-Direction Rank Acc (%)"),
    ]
    for ax, pfam, metric, title in probe_specs:
        by_c: Dict[str, List[tuple]] = defaultdict(list)
        m0_v = None
        for r in probe_rows:
            if str(r["probe_family"]) != pfam:
                continue
            cond = str(r["condition"])
            ms = int(r["milestone_update"])
            val = float(r[metric]) * 100.0
            if cond == "M0":
                m0_v = val
            else:
                by_c[cond].append((ms, val))
        for m in MLM_ORDER:
            pts = sorted(by_c.get(m, []))
            if not pts:
                continue
            xs = ([0] if m0_v is not None else []) + [p[0] for p in pts]
            ys = ([m0_v] if m0_v is not None else []) + [p[1] for p in pts]
            ax.plot(xs, ys, label=m, color=COND_COLORS[m], marker=COND_MARKERS[m], lw=1.7, ms=5.5)
        if m0_v is not None:
            ax.axhline(m0_v, color=COND_COLORS["M0"], ls="--", lw=1.1, alpha=0.8, label=f"M0 ({m0_v:.2f}%)")
        ax.set_xticks([0, 500, 1500, 3000])
        ax.set_xlabel("MLM Updates")
        ax.set_ylabel("Score (%)")
        ax.set_title(title)
        ax.grid(alpha=0.3, ls="--")
        ax.legend(ncol=2, fontsize=7.6, frameon=True, loc="best")

    fig.suptitle("Stage 9A Representation Evolution & Layer-6 Diagnostic Probes Across Training Budget", fontsize=11.5, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_repr_and_probes_vs_updates")


def plot_fig6_downstream_vs_budget(
    ds_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 6: Downstream E2E F1 & AP vs MLM budget (0/500/1500/3000) across primary & reference readouts."""
    fig, axes = plt.subplots(3, 2, figsize=(12.6, 11.4), sharex=True)
    row_specs = [
        ("finetuned", "relational_h128", "Primary relational_h128 — Fine-Tuned"),
        ("frozen", "relational_h128", "Primary relational_h128 — Frozen"),
        ("finetuned", "concat_h256", "Reference concat_h256 — Fine-Tuned"),
    ]
    col_specs = [("e2e_f1", "End-to-End F1 (%)"), ("e2e_ap", "End-to-End PR-AUC / AP (%)")]

    for r_i, (mode, rtag, rlabel) in enumerate(row_specs):
        sub = [r for r in ds_rows if str(r["mode"]) == mode and str(r["readout_tag"]) == rtag]
        m0_row = next((r for r in sub if str(r["condition"]) == "M0"), None)
        for c_i, (metric, ylabel) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            m0_v = float(m0_row[metric]) * 100.0 if m0_row is not None else None
            if m0_v is not None:
                ax.axhline(m0_v, color=COND_COLORS["M0"], ls="--", lw=1.2, alpha=0.85, label=f"M0 ({m0_v:.2f}%)")
            for m in MLM_ORDER:
                pts = sorted(
                    [
                        (int(r["milestone_update"]), float(r[metric]) * 100.0)
                        for r in sub
                        if str(r["condition"]) == m and str(r["trajectory"]) == "stage9a_common_3000"
                    ]
                )
                if pts:
                    xs = ([0] if m0_v is not None else []) + [p[0] for p in pts]
                    ys = ([m0_v] if m0_v is not None else []) + [p[1] for p in pts]
                    ax.plot(xs, ys, label=m, color=COND_COLORS[m], marker=COND_MARKERS[m], lw=1.7, ms=5.8)
                # Historical dedicated-500 marker (hollow diamond at x=500, explicitly separated!)
                hist = [
                    float(r[metric]) * 100.0
                    for r in sub
                    if str(r["condition"]) == m and str(r["trajectory"]) == "historical_dedicated_500"
                ]
                if hist:
                    ax.scatter(
                        [500],
                        [hist[0]],
                        facecolors="none",
                        edgecolors=COND_COLORS[m],
                        marker="d",
                        s=55,
                        linewidths=1.4,
                        zorder=5,
                    )
            ax.scatter([], [], facecolors="none", edgecolors="#333333", marker="d", s=48, linewidths=1.3, label="Hist. ded-500")
            ax.set_xticks([0, 500, 1500, 3000])
            ax.set_ylabel(ylabel)
            ax.set_title(f"{rlabel}: {ylabel.split('(')[0].strip()}", fontsize=9.8)
            ax.grid(alpha=0.3, ls="--")
            if r_i == 2:
                ax.set_xlabel("Intermediate MLM Updates (Common 3,000-Update Schedule)")
            if r_i == 0 and c_i == 0:
                ax.legend(ncol=4, fontsize=7.4, frameon=True, loc="best")

    fig.suptitle("Stage 9A Downstream ECI Performance vs. Intermediate MLM Training Budget (Seed 42)", fontsize=11.5, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_downstream_vs_budget")


def plot_fig7_paired_effects_vs_budget(
    paired_rows: Sequence[Dict],
    budget_inter_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 7: Paired effect sizes (95% doc bootstrap CIs) across 500/1500/3000 + budget interaction callouts."""
    comps = ["M5 - M6", "M5 - M2", "M5 - M3", "M3 - M2", "M3 - M4"]
    milestones = [500, 1500, 3000]
    ms_colors = {500: "#4c72b0", 1500: "#dd8452", 3000: "#7b2cbf"}
    ms_offsets = {500: -0.22, 1500: 0.0, 3000: 0.22}

    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.9), sharey=True)
    panels = [
        ("finetuned", "relational_h128", "f1", "A. Primary FT relational_h128 — ΔF1 (pp)"),
        ("finetuned", "relational_h128", "ap", "B. Primary FT relational_h128 — ΔAP (pp)"),
        ("frozen", "relational_h128", "ap", "C. Primary Frozen relational_h128 — ΔAP (pp)"),
    ]

    lookup = {
        (str(r["mode"]), str(r["readout_tag"]), int(r["milestone_update"]), str(r["comparison"])): r
        for r in paired_rows
    }
    inter_lk = {
        (str(r["mode"]), str(r["readout_tag"]), int(r["target_milestone"]), str(r["comparison"])): r
        for r in budget_inter_rows
    }

    y_base = np.arange(len(comps))
    for ax, (mode, rtag, mprefix, title) in zip(axes, panels):
        ax.axvline(0.0, color="#333333", ls="--", lw=1.0)
        for ms in milestones:
            ys, xs, lo_e, hi_e = [], [], [], []
            for idx, comp in enumerate(comps):
                r = lookup.get((mode, rtag, ms, comp))
                if r is None:
                    continue
                d = float(r[f"{mprefix}_diff_pp"])
                lo = float(r[f"{mprefix}_ci_low_pp"])
                hi = float(r[f"{mprefix}_ci_high_pp"])
                ys.append(idx + ms_offsets[ms])
                xs.append(d)
                lo_e.append(max(0.0, d - lo))
                hi_e.append(max(0.0, hi - d))
            ax.errorbar(
                xs,
                ys,
                xerr=[lo_e, hi_e],
                fmt="o",
                color=ms_colors[ms],
                capsize=3.2,
                lw=1.4,
                ms=5.2,
                label=f"{ms:,} updates",
            )
        # Annotate Δ3000 − Δ500 interaction on the right edge
        xmin, xmax = ax.get_xlim()
        span = max(1.0, xmax - xmin)
        ax.set_xlim(xmin - 0.08 * span, xmax + 0.34 * span)
        for idx, comp in enumerate(comps):
            ir = inter_lk.get((mode, rtag, 3000, comp))
            if ir is not None:
                ival = float(ir[f"interaction_{mprefix}_pp"])
                ax.text(
                    xmax + 0.04 * span,
                    idx,
                    f"Int3k:{ival:+.2f}",
                    va="center",
                    ha="left",
                    fontsize=7.3,
                    color="#444444",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#f7f7f7", ec="#cccccc", lw=0.6),
                )
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("Paired Difference (pp, 95% Doc Bootstrap CI)")
        ax.grid(axis="x", alpha=0.3, ls="--")

    axes[0].set_yticks(y_base)
    axes[0].set_yticklabels(comps, fontsize=9.2)
    axes[0].invert_yaxis()
    axes[0].legend(fontsize=8.2, frameon=True, loc="lower left")

    fig.suptitle("Stage 9A Paired Downstream Effect Sizes & 3,000-vs-500 Budget Interactions (Primary relational_h128)", fontsize=11.2, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_paired_effects_vs_budget")


def plot_fig8_participant_matched_edge_vs_budget(
    ds_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 8: Participant-matched edge AP & Reverse-direction rank accuracy vs training budget (relational_h128)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)
    grid = [
        (0, 0, "finetuned", "participant_matched_ap", "A. Fine-Tuned relational_h128: Participant-Matched Edge AP (%)"),
        (0, 1, "finetuned", "dir_rank_acc", "B. Fine-Tuned relational_h128: Reverse-Direction Rank Acc (%)"),
        (1, 0, "frozen", "participant_matched_ap", "C. Frozen relational_h128: Participant-Matched Edge AP (%)"),
        (1, 1, "frozen", "dir_rank_acc", "D. Frozen relational_h128: Reverse-Direction Rank Acc (%)"),
    ]
    for r_i, c_i, mode, metric, title in grid:
        ax = axes[r_i, c_i]
        sub = [r for r in ds_rows if str(r["mode"]) == mode and str(r["readout_tag"]) == "relational_h128"]
        m0_r = next((r for r in sub if str(r["condition"]) == "M0"), None)
        m0_v = float(m0_r[metric]) * 100.0 if m0_r is not None else None
        if m0_v is not None:
            ax.axhline(m0_v, color=COND_COLORS["M0"], ls="--", lw=1.2, alpha=0.85, label=f"M0 ({m0_v:.2f}%)")
        for m in MLM_ORDER:
            pts = sorted(
                [
                    (int(r["milestone_update"]), float(r[metric]) * 100.0)
                    for r in sub
                    if str(r["condition"]) == m and str(r["trajectory"]) == "stage9a_common_3000"
                ]
            )
            if pts:
                xs = ([0] if m0_v is not None else []) + [p[0] for p in pts]
                ys = ([m0_v] if m0_v is not None else []) + [p[1] for p in pts]
                ax.plot(xs, ys, label=m, color=COND_COLORS[m], marker=COND_MARKERS[m], lw=1.7, ms=5.8)
            hist = [
                float(r[metric]) * 100.0
                for r in sub
                if str(r["condition"]) == m and str(r["trajectory"]) == "historical_dedicated_500"
            ]
            if hist:
                ax.scatter([500], [hist[0]], facecolors="none", edgecolors=COND_COLORS[m], marker="d", s=52, linewidths=1.3, zorder=5)
        ax.set_xticks([0, 500, 1500, 3000])
        ax.set_ylabel("Score (%)")
        ax.set_title(title, fontsize=9.6)
        ax.grid(alpha=0.3, ls="--")
        if r_i == 1:
            ax.set_xlabel("Intermediate MLM Updates")
        if r_i == 0 and c_i == 0:
            ax.legend(ncol=3, fontsize=7.8, frameon=True, loc="best")

    fig.suptitle("Stage 9A Relational Disentanglement: Participant-Matched Edge AP & Directionality vs. MLM Budget", fontsize=11.2, y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig8_participant_matched_edge_vs_budget")
