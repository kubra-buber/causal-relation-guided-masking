#!/usr/bin/env python3
"""Generate presentation-revised final report PDF figures from locked experimental outputs.

Strictly preserves all plotted data, uncertainty intervals, p-values, and experimental
results from the authoritative Stage 2, 8B, 9A, 10, 11, and 12 JSON/CSV files.
Exports separate publication-ready PDFs to ``reports/final_report_figures/`` without
modifying any original experimental artifacts.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

# Consistent color palette across all final report figures
COND_COLORS = {
    "M0": "#6c757d",
    "M1": "#4c72b0",
    "M2a": "#2ca02c",
    "M2b": "#2ca02c",
    "M3": "#d62728",
    "M4": "#ff7f0e",
    "M5": "#7b2cbf",
    "M6": "#17becf",
    "M7": "#1f77b4",
    "M8": "#ff7f0e",
    "M7_25pct": "#17becf",
    "M8_25pct": "#e377c2",
}
COND_MARKERS = {
    "M1": "o",
    "M2a": "s",
    "M3": "^",
    "M4": "v",
    "M5": "D",
    "M6": "P",
}
SEED_MARKERS = {42: "o", 137: "s", 2026: "^"}


def _apply_pub_style() -> None:
    """Apply clean publication typography sized for legibility at NeurIPS 5.5 in text width."""
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.0,
            "legend.title_fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _save_pdf(fig: plt.Figure, out_dir: Path, filename: str, preview_dir: Path | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / filename
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        png_path = preview_dir / filename.replace(".pdf", ".png")
        fig.savefig(png_path, dpi=200, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return pdf_path


# ---------------------------------------------------------------------------
# 1. fig1_target_composition.pdf  (Stage 2 masking composition + legacy uncapped)
# ---------------------------------------------------------------------------
def make_fig1_target_composition(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    audit = json.loads((REPO_ROOT / "reports/stage2/summary.json").read_text(encoding="utf-8"))
    ms = audit["method_summary"]
    unc = audit.get("uncapped_diagnostic")

    methods = ["M1", "M2", "M3", "M4"]
    labels = [
        "M1\nRandom",
        "M2a\nGeneric Event\n(25% cap)",
        "M3\nCausal-Guided\n(25% cap)",
        "M4\nShuffled Control\n(25% cap)",
    ]
    c_vals = [100.0 * ms[m]["selected_true_causal_frac_mean"] for m in methods]
    o_vals = [100.0 * ms[m]["selected_other_event_frac_mean"] for m in methods]
    ne_vals = [100.0 * ms[m]["selected_non_event_frac_mean"] for m in methods]

    if unc is not None:
        labels.extend(["Uncapped\nM2a\n(Legacy 50%)", "Uncapped\nM3\n(Legacy 50%)"])
        m2_c = 100.0 * unc["m2_uncapped_true_causal_frac"]
        m2_o = 100.0 * (unc["m2_uncapped_event_frac"] - unc["m2_uncapped_true_causal_frac"])
        m2_ne = 100.0 * (1.0 - unc["m2_uncapped_event_frac"])
        m3_c = 100.0 * unc["m3_uncapped_true_causal_frac"]
        m3_o = 100.0 * (unc["m3_uncapped_event_frac"] - unc["m3_uncapped_true_causal_frac"])
        m3_ne = 100.0 * (1.0 - unc["m3_uncapped_event_frac"])
        c_vals.extend([m2_c, m3_c])
        o_vals.extend([m2_o, m3_o])
        ne_vals.extend([m2_ne, m3_ne])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    ax.grid(axis="x", visible=False)

    ax.bar(x, c_vals, width=0.58, color="#d62728", edgecolor="#222", lw=0.6, label="True Causal Trigger Targets")
    ax.bar(
        x, o_vals, width=0.58, bottom=c_vals, color="#7fb3d5", edgecolor="#222", lw=0.6, label="Other Event Trigger Targets"
    )
    ax.bar(
        x,
        ne_vals,
        width=0.58,
        bottom=np.array(c_vals) + np.array(o_vals),
        color="#d9dde2",
        edgecolor="#222",
        lw=0.6,
        label="Non-Event Targets",
    )

    if unc is not None:
        ax.axvline(3.5, color="#1b263b", linestyle="--", linewidth=1.3, alpha=0.85)
        ax.text(
            1.5,
            104.5,
            "Controlled Shared-Budget Conditions (L = 512, 15% MLM)",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#1b263b",
        )
        ax.text(
            4.5,
            104.5,
            "Legacy Uncapped\nDiagnostic",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#b22222",
        )

    for i, (cv, ov, nv) in enumerate(zip(c_vals, o_vals, ne_vals)):
        if cv >= 3.5:
            ax.text(i, cv / 2, f"{cv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.0)
        if ov >= 3.5:
            ax.text(i, cv + ov / 2, f"{ov:.1f}%", ha="center", va="center", color="#1b263b", fontweight="bold", fontsize=9.0)
        ax.text(i, cv + ov + nv / 2, f"{nv:.1f}%", ha="center", va="center", color="#333333", fontsize=9.0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("Share of MLM Prediction Targets (%)")
    ax.set_ylim(0, 117)
    ax.set_title("MLM Target Selection Composition Across Masking Policies (Pre-Corruption, MAVEN-ERE Train)", pad=10)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", bbox_to_anchor=(0.5, -0.20))
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "fig1_target_composition.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 2. fig2_heldout_f1_ap.pdf  (Held-out MAVEN-ERE F1 & AP across M0-M6)
# ---------------------------------------------------------------------------
def make_fig2_heldout_f1_ap(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    ds_rows = _read_csv(REPO_ROOT / "reports/stage10/downstream_results.csv")
    agg_rows = _read_csv(REPO_ROOT / "reports/stage10/aggregate_results.csv")

    cond_order = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
    disp_names = ["M0", "M1", "M2a", "M3", "M4", "M5", "M6"]
    bar_colors = ["#6c757d", "#4c72b0", "#2ca02c", "#d62728", "#ff9896", "#7b2cbf", "#c5b0d5"]

    ft_agg = {
        r["condition"]: r for r in agg_rows if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"
    }
    ft_runs = [r for r in ds_rows if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128"]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    xs = np.arange(len(cond_order))
    specs = [
        ("e2e_f1", "End-to-End Positive-Class F1 (%)", "A. Held-Out End-to-End F1"),
        ("e2e_ap", "End-to-End Average Precision (%)", "B. Held-Out End-to-End AP"),
    ]

    for ax, (metric, ylabel, title) in zip(axes, specs):
        means = [float(ft_agg[c][f"{metric}_mean_pct"]) for c in cond_order]
        stds = [float(ft_agg[c][f"{metric}_std_pp"]) for c in cond_order]
        bars = ax.bar(
            xs,
            means,
            yerr=stds,
            capsize=4,
            color=bar_colors,
            alpha=0.84,
            edgecolor="#222222",
            lw=0.7,
            zorder=2,
            error_kw={"elinewidth": 1.2, "ecolor": "#111111", "zorder": 3},
        )
        jitter = {42: -0.16, 137: 0.0, 2026: 0.16}
        for s in (42, 137, 2026):
            sx, sy = [], []
            for i, c in enumerate(cond_order):
                match = [r for r in ft_runs if r["condition"] == c and int(r["seed"]) == s]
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
                lw=0.9,
                label=f"Seed {s}",
                zorder=4,
            )

        lo = max(0.0, min(means) - 3.5)
        hi = min(100.0, max(means) + 2.8)
        ax.set_ylim(lo, hi)
        for rect, m, sd in zip(bars, means, stds):
            ax.text(
                rect.get_x() + rect.get_width() / 2.0,
                m + sd + 0.22,
                f"{m:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels(disp_names)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, facecolor="white", ncol=3, title="Seeds (bars = mean ± SD)")

    fig.suptitle(
        "Held-Out Evaluation on MAVEN-ERE (710 Docs): Fine-Tuned Relational Classifier Across M0–M6",
        fontsize=12.0,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "fig2_heldout_f1_ap.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 3. fig3_joint_architecture.pdf  (Joint MLM + Directional Relational Auxiliary)
# ---------------------------------------------------------------------------
def make_fig3_joint_architecture(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    s11 = json.loads((REPO_ROOT / "reports/stage11/summary.json").read_text(encoding="utf-8"))
    lam = float(s11.get("frozen_lambda", 1.0))

    fig, ax = plt.subplots(figsize=(10.6, 4.6))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.1, 5.5)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#222", lw=1.3, fs=8.8, bold=False):
        r = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(r)
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fs,
            fontweight=("bold" if bold else "normal"),
            linespacing=1.25,
        )

    def arrow(x1, y1, x2, y2, color="#222", ls="-"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6, "linestyle": ls},
        )

    box(
        0.15,
        2.05,
        2.30,
        1.55,
        "M2b Masked Window\n($L=512$, 15% MLM,\n25% Event Cap,\nIdentical M2b / M7 / M8)",
        "#eef5fc",
        bold=True,
        fs=8.5,
    )
    box(
        2.85,
        2.05,
        2.15,
        1.55,
        "Shared Encoder\nDistilRoBERTa-base\n(Single Forward Pass,\nHidden States $H$)",
        "#d9ead3",
        bold=True,
        fs=8.5,
    )
    arrow(2.52, 2.82, 2.78, 2.82)

    box(
        5.62,
        3.62,
        2.80,
        1.32,
        "MLM Head (lm_head)\nPredict 15% Masked Tokens\n$\\rightarrow\\; \\mathcal{L}_{\\mathrm{MLM}}$ (token-mean CE)",
        "#fff2cc",
        fs=8.7,
    )
    arrow(5.08, 3.22, 5.55, 4.20)
    ax.text(5.36, 3.92, "masked\npositions", ha="right", va="bottom", fontsize=8.2, color="#222")

    box(
        5.62,
        1.15,
        2.80,
        1.82,
        "Visible Trigger Pooling\n$h_A, h_B$ (non-MLM spans)\n$z_{AB} = [h_A; h_B; h_A-h_B; h_A \\odot h_B]$\nAux MLP (3072 $\\rightarrow$ 128 $\\rightarrow$ 1)\nM7: True Edges | M8: Rewired",
        "#fce5cd",
        fs=8.4,
    )
    arrow(5.08, 2.42, 5.55, 2.02)
    ax.text(5.48, 1.72, "visible\ntriggers", ha="right", va="top", fontsize=8.2, color="#222")

    box(
        8.88,
        2.08,
        1.58,
        1.52,
        f"Joint Loss\n$\\mathcal{{L}}_{{\\mathrm{{MLM}}}} + \\lambda\\,\\mathcal{{L}}_{{\\mathrm{{rel}}}}$\n($\\lambda={lam:.1f}$,\n$w_{{\\mathrm{{pos}}}}=4.0$)",
        "#f4cccc",
        bold=True,
        fs=8.7,
    )
    arrow(8.48, 4.20, 8.82, 3.26)
    arrow(8.48, 2.02, 8.82, 2.58)

    # Orthogonal U-shaped gradient feedback arrow routed cleanly beneath the orange box
    ax.plot([9.67, 9.67, 3.92], [1.96, 0.62, 0.62], color="#b22222", lw=1.6, ls="--")
    ax.annotate(
        "",
        xy=(3.92, 1.94),
        xytext=(3.92, 0.62),
        arrowprops={"arrowstyle": "->", "color": "#b22222", "lw": 1.6, "linestyle": "--"},
    )
    ax.text(
        6.80,
        0.16,
        "Both objectives update the shared DistilRoBERTa encoder (objective gradients logged separately)",
        ha="center",
        fontsize=9.0,
        color="#b22222",
        fontweight="bold",
    )

    box(
        10.85,
        2.08,
        1.55,
        1.52,
        "Export ONLY\nEncoder\n(Aux Head\nDiscarded)\n$\\rightarrow$ Fresh\nDownstream",
        "#e6e0f8",
        ec="#4b2e83",
        lw=1.6,
        bold=True,
        fs=8.5,
    )
    arrow(10.52, 2.84, 10.78, 2.84, color="#4b2e83")

    ax.set_title(
        "Joint MLM and Explicit Directional Causal-Relation Intermediate Pre-training Architecture",
        fontsize=11.8,
        fontweight="bold",
        pad=8,
    )
    return _save_pdf(fig, out_dir, "fig3_joint_architecture.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 4. fig4_esl_intra_cross_probes.pdf  (ESL intra/cross F1 + ESL Layer-6 Probes A/B/C)
# ---------------------------------------------------------------------------
def make_fig4_esl_intra_cross_probes(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    agg_rows = _read_csv(REPO_ROOT / "reports/stage12/aggregate_results.csv")
    probe_rows = _read_csv(REPO_ROOT / "reports/stage12/esl_probe_results.csv")

    rename = {"M2-S11": "M2b", "M2-S9B": "M2a"}
    amap = {(r["mode"], r["condition"]): r for r in agg_rows}
    conds_raw = [c for c in ["M0", "M2-S11", "M8", "M7", "M2-S9B", "M3", "M5"] if ("frozen", c) in amap]
    conds_disp = [rename.get(c, c) for c in conds_raw]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.1))
    x = np.arange(len(conds_raw))
    w = 0.37

    # Panel A: Frozen Intra vs Cross E2E F1
    f_in = [float(amap[("frozen", c)]["intra_e2e_f1_mean_pct"]) for c in conds_raw]
    f_in_s = [float(amap[("frozen", c)]["intra_e2e_f1_std_pp"]) for c in conds_raw]
    f_cr = [float(amap[("frozen", c)]["cross_e2e_f1_mean_pct"]) for c in conds_raw]
    f_cr_s = [float(amap[("frozen", c)]["cross_e2e_f1_std_pp"]) for c in conds_raw]
    axes[0].bar(x - w / 2, f_in, w, yerr=f_in_s, capsize=3, color="#2c5f8a", edgecolor="#222", lw=0.6, label="Intra-Sentence F1")
    axes[0].bar(x + w / 2, f_cr, w, yerr=f_cr_s, capsize=3, color="#e67e22", edgecolor="#222", lw=0.6, label="Cross-Sentence F1")
    axes[0].axvline(3.5, color="#555", ls=":", lw=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds_disp, fontsize=9.4)
    axes[0].set_ylim(0, 56)
    axes[0].set_ylabel("Pooled OOF E2E F1 (%)")
    axes[0].set_title("A. Frozen Intra- vs. Cross-Sentence")
    axes[0].legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    # Panel B: Fine-Tuned Intra vs Cross E2E F1
    ft_in = [float(amap[("finetuned", c)]["intra_e2e_f1_mean_pct"]) for c in conds_raw]
    ft_in_s = [float(amap[("finetuned", c)]["intra_e2e_f1_std_pp"]) for c in conds_raw]
    ft_cr = [float(amap[("finetuned", c)]["cross_e2e_f1_mean_pct"]) for c in conds_raw]
    ft_cr_s = [float(amap[("finetuned", c)]["cross_e2e_f1_std_pp"]) for c in conds_raw]
    axes[1].bar(x - w / 2, ft_in, w, yerr=ft_in_s, capsize=3, color="#2c5f8a", edgecolor="#222", lw=0.6, label="Intra-Sentence F1")
    axes[1].bar(x + w / 2, ft_cr, w, yerr=ft_cr_s, capsize=3, color="#e67e22", edgecolor="#222", lw=0.6, label="Cross-Sentence F1")
    axes[1].axvline(3.5, color="#555", ls=":", lw=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conds_disp, fontsize=9.4)
    axes[1].set_ylim(0, 56)
    axes[1].set_ylabel("Pooled OOF E2E F1 (%)")
    axes[1].set_title("B. Fine-Tuned Intra- vs. Cross-Sentence")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)

    # Panel C: Independent 5-fold OOF ESL Layer-6 Linear Probes A/B/C
    # Verified against src/stage12_analysis.py & reports/stage12/esl_probe_results.csv:
    #   Probe A: ap_pct (Participation AP)
    #   Probe B: ap_pct (Participant-Matched Edge AP)
    #   Probe C: f1_or_acc_pct = dir_acc * 100.0 (Directional Ranking Accuracy)
    p_conds_raw = [c for c in ["M0", "M2-S11", "M8", "M7"] if any(r["condition"] == c for r in probe_rows)]
    probes = [
        ("esl_probe_A_participation", "ap_pct", "Probe A\n(Partic. AP)"),
        ("esl_probe_B_participant_matched_edge", "ap_pct", "Probe B\n(PM-Edge AP)"),
        ("esl_probe_C_directional_rank", "f1_or_acc_pct", "Probe C\n(Dir. Rank Acc.)"),
    ]
    xp = np.arange(len(probes))
    bw = 0.19
    for ci, c_raw in enumerate(p_conds_raw):
        c_disp = rename.get(c_raw, c_raw)
        ms, sds = [], []
        for pf, col, _ in probes:
            vs = [float(r[col]) for r in probe_rows if r["condition"] == c_raw and r["probe_family"] == pf]
            ms.append(float(np.mean(vs)) if vs else 0.0)
            sds.append(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0)
        axes[2].bar(
            xp + (ci - 1.5) * bw,
            ms,
            bw,
            yerr=sds,
            capsize=2.5,
            color=COND_COLORS[c_disp],
            edgecolor="#222",
            lw=0.6,
            label=c_disp,
        )
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels([p[2] for p in probes], fontsize=9.2)
    axes[2].set_ylim(0, 88)
    axes[2].set_ylabel("OOF Linear Probe Score (%)")
    axes[2].set_title("C. Independent ESL Layer-6 Probes")
    axes[2].legend(loc="upper right", frameon=True, facecolor="white", ncol=2, fontsize=8.6)

    fig.suptitle(
        "EventStoryLine v0.9: Intra- vs. Cross-Sentence Transfer and Independent Layer-6 Probes (Mean ± Seed SD)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "fig4_esl_intra_cross_probes.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 5. fig5_project_synthesis.pdf  (Within-protocol paired F1 effects across benchmarks)
# ---------------------------------------------------------------------------
def make_fig5_project_synthesis(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    s10_pmap: Dict[str, float] = {}
    for r in _read_csv(REPO_ROOT / "reports/stage10/paired_seed_differences.csv"):
        if r.get("readout_tag") == "relational_h128":
            s10_pmap[f"{r['mode']}_{r['comparison']}"] = float(r["f1_mean_diff_pp"])

    s11_pmap: Dict[str, float] = {}
    for r in _read_csv(REPO_ROOT / "reports/stage11/paired_seed_differences.csv"):
        if r.get("regime_tag") == "full_100pct":
            s11_pmap[f"{r['mode']}_{r['comparison']}"] = float(r["f1_mean_diff_pp"])

    s12_pmap = {
        f"{r['mode']}_{r['comparison']}": float(r["f1_mean_diff_pp"])
        for r in _read_csv(REPO_ROOT / "reports/stage12/paired_seed_differences.csv")
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), sharey=False)

    # Panel A: Pure Causal Masking Effects
    mask_keys = ["M3 - M2", "M3 - M4", "M5 - M2", "M5 - M6"]
    mask_labels = ["M3 − M2a", "M3 − M4", "M5 − M2a", "M5 − M6"]
    ym = np.arange(len(mask_keys))[::-1]
    h = 0.25
    v_s10_ft = [s10_pmap.get(f"finetuned_{k}", 0.0) for k in mask_keys]
    v_s12_frz = [s12_pmap.get(f"frozen_{k.replace('M2', 'M2-S9B')}", 0.0) for k in mask_keys]
    v_s12_ft = [s12_pmap.get(f"finetuned_{k.replace('M2', 'M2-S9B')}", 0.0) for k in mask_keys]

    axes[0].axvline(0.0, color="#222", ls="--", lw=1.0)
    b0 = axes[0].barh(ym + h, v_s10_ft, h, color="#6c757d", edgecolor="#222", lw=0.6, label="MAVEN-ERE Held-Out FT (Directed)")
    b1 = axes[0].barh(ym, v_s12_frz, h, color="#7b2cbf", edgecolor="#222", lw=0.6, label="ESL v0.9 Frozen (Undirected)")
    b2 = axes[0].barh(ym - h, v_s12_ft, h, color="#c5b0d5", edgecolor="#222", lw=0.6, label="ESL v0.9 FT (Undirected)")
    for bars in (b0, b1, b2):
        for bar in bars:
            wv = bar.get_width()
            ha = "left" if wv >= 0 else "right"
            dx = 0.05 if wv >= 0 else -0.05
            axes[0].text(wv + dx, bar.get_y() + bar.get_height() / 2.0, f"{wv:+.2f}", va="center", ha=ha, fontsize=8.4)
    axes[0].set_yticks(ym)
    axes[0].set_yticklabels(mask_labels, fontsize=10.0, fontweight="bold")
    axes[0].set_xlim(-1.15, 1.75)
    axes[0].set_xlabel("Paired E2E F1 Difference (pp)")
    axes[0].set_title("A. Pure Causal Masking (M3, M5)", pad=46)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=True, facecolor="white", ncol=2, fontsize=8.1)

    # Panel B: Explicit Relational Auxiliary Objective Effects
    aux_keys = ["M7 - M2", "M7 - M8", "M8 - M2"]
    aux_labels = ["M7 − M2b", "M7 − M8", "M8 − M2b"]
    ya = np.arange(len(aux_keys))[::-1]
    h2 = 0.19
    v11_frz = [s11_pmap.get(f"frozen_{k}", 0.0) for k in aux_keys]
    v11_ft = [s11_pmap.get(f"finetuned_{k}", 0.0) for k in aux_keys]
    v12_frz = [s12_pmap.get(f"frozen_{k.replace('M2', 'M2-S11')}", 0.0) for k in aux_keys]
    v12_ft = [s12_pmap.get(f"finetuned_{k.replace('M2', 'M2-S11')}", 0.0) for k in aux_keys]

    axes[1].axvline(0.0, color="#222", ls="--", lw=1.0)
    c0 = axes[1].barh(ya + 1.5 * h2, v11_frz, h2, color="#1f77b4", edgecolor="#222", lw=0.6, label="MAVEN-ERE Dev Frozen (Directed)")
    c1 = axes[1].barh(ya + 0.5 * h2, v11_ft, h2, color="#aec7e8", edgecolor="#222", lw=0.6, label="MAVEN-ERE Dev FT (Directed)")
    c2 = axes[1].barh(ya - 0.5 * h2, v12_frz, h2, color="#ff7f0e", edgecolor="#222", lw=0.6, label="ESL v0.9 Frozen (Undirected)")
    c3 = axes[1].barh(ya - 1.5 * h2, v12_ft, h2, color="#ffbb78", edgecolor="#222", lw=0.6, label="ESL v0.9 FT (Undirected)")
    for bars in (c0, c1, c2, c3):
        for bar in bars:
            wv = bar.get_width()
            ha = "left" if wv >= 0 else "right"
            dx = 0.06 if wv >= 0 else -0.06
            axes[1].text(wv + dx, bar.get_y() + bar.get_height() / 2.0, f"{wv:+.2f}", va="center", ha=ha, fontsize=8.4)
    axes[1].set_yticks(ya)
    axes[1].set_yticklabels(aux_labels, fontsize=10.0, fontweight="bold")
    axes[1].set_xlim(-1.65, 2.45)
    axes[1].set_xlabel("Paired E2E F1 Difference (pp)")
    axes[1].set_title("B. Explicit Relational Auxiliary Loss (M7, M8)", pad=46)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=True, facecolor="white", ncol=2, fontsize=8.1)

    fig.suptitle(
        "Cross-Benchmark Synthesis: Within-Protocol Paired E2E F1 Effects on MAVEN-ERE vs. EventStoryLine v0.9",
        fontsize=11.6,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "fig5_project_synthesis.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 6. figA1_m5_visibility.pdf  (Partner visibility & co-masking: Pre vs Post corruption)
# ---------------------------------------------------------------------------
def make_figA1_m5_visibility(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    s8b = json.loads((REPO_ROOT / "reports/stage8b/masking_audit_summary.json").read_text(encoding="utf-8"))
    ms = s8b["method_summary"]

    methods = ["M2", "M3", "M4", "M5", "M6"]
    disp = ["M2a", "M3", "M4", "M5", "M6"]
    x = np.arange(len(methods))
    w = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))

    # Panel A: Partner visibility (explicitly separating pre-corruption selection vs post-80/10/10 input)
    ax = axes[0]
    vis_any_pre = [float(ms[m]["vis_any_pre_pct_mean"]) for m in methods]
    vis_any_post = [float(ms[m]["vis_any_post_pct_mean"]) for m in methods]
    vis_all_post = [float(ms[m]["vis_all_post_pct_mean"]) for m in methods]
    b1 = ax.bar(x - w, vis_any_pre, width=w, color="#4c72b0", edgecolor="#222", lw=0.6, label="Target selection: any partner unselected (pre-corr.)")
    b2 = ax.bar(x, vis_any_post, width=w, color="#55a868", edgecolor="#222", lw=0.6, label="Observed input: any partner visible (post-80/10/10)")
    b3 = ax.bar(x + w, vis_all_post, width=w, color="#7b2cbf", edgecolor="#222", lw=0.6, label="Observed input: all partners visible (post-80/10/10)")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(disp)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Selected Causal Triggers with Partner (%)")
    ax.set_title("A. True Causal Partner Visibility")
    ax.legend(fontsize=8.1, frameon=True, facecolor="white", loc="upper left")

    # Panel B: Co-masked causal edges (pre-corruption selection vs post-80/10/10 corruption) & saturation
    ax = axes[1]
    both_pre = [float(ms[m]["edges_both_masked_pre_pct_mean"]) for m in methods]
    both_post = [float(ms[m]["edges_both_altered_post_pct_mean"]) for m in methods]
    sat_pct = [float(ms[m]["exposure_coverage"]["saturated_every_exposure_pct"]) for m in methods]
    b1 = ax.bar(x - w, both_pre, width=w, color="#c44e52", edgecolor="#222", lw=0.6, label="Target selection: both endpoints selected (pre-corr.)")
    b2 = ax.bar(x, both_post, width=w, color="#dd8452", edgecolor="#222", lw=0.6, label="Observed input: both altered (post-80/10/10)")
    b3 = ax.bar(x + w, sat_pct, width=w, color="#8172b3", edgecolor="#222", lw=0.6, label="Causal triggers selected in 100% of exposures")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(disp)
    ax.set_ylim(0, max(both_pre + sat_pct) + 23)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Co-Masked Causal Edges & Exposure Saturation")
    ax.legend(fontsize=8.1, frameon=True, facecolor="white", loc="upper right")

    fig.suptitle(
        "Causal-Pair Masking Audit: Target Selection (Pre-Corruption) vs. Observed Input (Post-80/10/10, 9 Realizations)",
        fontsize=11.4,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "figA1_m5_visibility.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 7. figA2_scaling_3000.pdf  (Downstream performance vs 500/1500/3000 MLM budget)
# ---------------------------------------------------------------------------
def make_figA2_scaling_3000(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    ds_rows = _read_csv(REPO_ROOT / "reports/stage9a/downstream_results.csv")
    mlm_order = ["M1", "M2", "M3", "M4", "M5", "M6"]
    disp_map = {"M1": "M1", "M2": "M2a", "M3": "M3", "M4": "M4", "M5": "M5", "M6": "M6"}

    fig, axes = plt.subplots(3, 2, figsize=(9.6, 8.9), sharex=True)
    row_specs = [
        ("finetuned", "relational_h128", "Relational Classifier — Fine-Tuned"),
        ("frozen", "relational_h128", "Relational Classifier — Frozen"),
        ("finetuned", "concat_h256", "Concatenation Classifier — Fine-Tuned"),
    ]
    col_specs = [("e2e_f1", "End-to-End F1 (%)"), ("e2e_ap", "End-to-End AP (%)")]

    legend_handles, legend_labels = [], []
    for r_i, (mode, rtag, rlabel) in enumerate(row_specs):
        sub = [r for r in ds_rows if r["mode"] == mode and r["readout_tag"] == rtag]
        m0_row = next((r for r in sub if r["condition"] == "M0"), None)
        for c_i, (metric, ylabel) in enumerate(col_specs):
            ax = axes[r_i, c_i]
            m0_v = float(m0_row[metric]) * 100.0 if m0_row is not None else None
            if m0_v is not None:
                h_m0 = ax.axhline(m0_v, color=COND_COLORS["M0"], ls="--", lw=1.3, alpha=0.85)
                if r_i == 0 and c_i == 0:
                    legend_handles.append(h_m0)
                    legend_labels.append("M0 (Base)")
            for m in mlm_order:
                dm = disp_map[m]
                pts = sorted(
                    [
                        (int(r["milestone_update"]), float(r[metric]) * 100.0)
                        for r in sub
                        if r["condition"] == m and r["trajectory"] == "stage9a_common_3000"
                    ]
                )
                if pts:
                    xs = ([0] if m0_v is not None else []) + [p[0] for p in pts]
                    ys = ([m0_v] if m0_v is not None else []) + [p[1] for p in pts]
                    (ln,) = ax.plot(xs, ys, color=COND_COLORS[dm], marker=COND_MARKERS[dm], lw=1.8, ms=5.8)
                    if r_i == 0 and c_i == 0:
                        legend_handles.append(ln)
                        legend_labels.append(dm)
                hist = [
                    float(r[metric]) * 100.0
                    for r in sub
                    if r["condition"] == m and r["trajectory"] == "historical_dedicated_500"
                ]
                if hist:
                    ax.scatter(
                        [500],
                        [hist[0]],
                        facecolors="none",
                        edgecolors=COND_COLORS[dm],
                        marker="d",
                        s=56,
                        linewidths=1.5,
                        zorder=5,
                    )
            if r_i == 0 and c_i == 0:
                h_ded = ax.scatter([], [], facecolors="none", edgecolors="#333333", marker="d", s=50, linewidths=1.4)
                legend_handles.append(h_ded)
                legend_labels.append("Dedicated 500-update")

            ax.set_xticks([0, 500, 1500, 3000])
            ax.set_ylabel(ylabel)
            ax.set_title(f"{rlabel}: {ylabel.split('(')[0].strip()}", fontsize=10.5)
            if r_i == 2:
                ax.set_xlabel("Intermediate MLM Updates (Common 3,000-Update Schedule)")

    fig.suptitle(
        "Downstream ECI Performance vs. Intermediate MLM Training Budget (MAVEN-ERE Dev, Seed 42)",
        fontsize=12.0,
        fontweight="bold",
        y=0.995,
    )
    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.962),
        ncol=4,
        frameon=True,
        facecolor="white",
        fontsize=9.3,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    return _save_pdf(fig, out_dir, "figA2_scaling_3000.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 8. figA3_stage11_supervision.pdf  (Downstream supervision scaling + budget-matched 25%)
# ---------------------------------------------------------------------------
def make_figA3_stage11_supervision(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    agg_rows = _read_csv(REPO_ROOT / "reports/stage11/aggregate_results.csv")
    amap = {(r["regime_tag"], r["mode"], r["condition"]): r for r in agg_rows}

    reg_x = [
        ("reduced_10pct_after_full", "10% DS\n(Full Aux)"),
        ("reduced_25pct_after_full", "25% DS\n(Full Aux)"),
        ("full_100pct", "100% DS\n(Full Aux)"),
    ]
    xs = np.array([0, 1, 2], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.2))
    leg_handles, leg_labels = [], []

    for row_i, mode in enumerate(["finetuned", "frozen"]):
        for col_i, (metric, mlbl) in enumerate([("e2e_f1", "End-to-End F1 (%)"), ("e2e_ap", "End-to-End AP (%)")]):
            ax = axes[row_i, col_i]
            for cond, col_key, lbl in [
                ("M2", "M2b", "M2b (MLM-only)"),
                ("M7", "M7", "M7 (100% True Aux)"),
                ("M8", "M8", "M8 (100% Rewired Aux)"),
            ]:
                ms = [float(amap[(rt, mode, cond)][f"{metric}_mean_pct"]) for rt, _ in reg_x]
                sds = [float(amap[(rt, mode, cond)][f"{metric}_std_pp"]) for rt, _ in reg_x]
                eb = ax.errorbar(xs, ms, yerr=sds, fmt="o-", color=COND_COLORS[col_key], capsize=4, lw=2.0, ms=6.2)
                if row_i == 0 and col_i == 0:
                    leg_handles.append(eb)
                    leg_labels.append(lbl)

            ax.axvline(2.55, color="#555", ls=":", lw=1.2)
            for offset, (cond, col_key, rtag, lbl) in [
                (-0.18, ("M2", "M2b", "reduced_25pct_after_full", None)),
                (0.0, ("M7_25pct", "M7_25pct", "budget_matched_25pct", "M7 (25% Budget-Matched Aux)")),
                (0.18, ("M8_25pct", "M8_25pct", "budget_matched_25pct", "M8 (25% Budget-Matched Aux)")),
            ]:
                r = amap.get((rtag, mode, cond))
                if r is not None:
                    eb2 = ax.errorbar(
                        3.2 + offset,
                        float(r[f"{metric}_mean_pct"]),
                        yerr=float(r[f"{metric}_std_pp"]),
                        fmt="D",
                        color=COND_COLORS[col_key],
                        capsize=4,
                        ms=7.0,
                    )
                    if row_i == 0 and col_i == 0 and lbl is not None:
                        leg_handles.append(eb2)
                        leg_labels.append(lbl)

            ax.set_xticks([0, 1, 2, 3.2])
            ax.set_xticklabels([x[1] for x in reg_x] + ["25% DS\n(25% Matched\nAux)"], fontsize=9.1)
            ax.set_ylabel(f"{mlbl} (Mean ± SD)")
            mode_title = "Fine-Tuned" if mode == "finetuned" else "Frozen Encoder"
            ax.set_title(f"{mode_title}: {mlbl.split('(')[0].strip()}")

    fig.suptitle(
        "Downstream Supervision Scaling: Full-Corpus Auxiliary vs. Budget-Matched 25% (MAVEN-ERE Dev, 3 Seeds)",
        fontsize=11.6,
        fontweight="bold",
        y=0.995,
    )
    fig.legend(
        leg_handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        facecolor="white",
        fontsize=9.1,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    return _save_pdf(fig, out_dir, "figA3_stage11_supervision.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 9. figA4_stage11_frozen_probes.pdf  (MAVEN-ERE Layer-6 Probes + Frozen Readouts)
# ---------------------------------------------------------------------------
def make_figA4_stage11_frozen_probes(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    agg_rows = _read_csv(REPO_ROOT / "reports/stage11/aggregate_results.csv")
    probe_rows = _read_csv(REPO_ROOT / "reports/stage11/diagnostic_probe_results.csv")

    frz = {r["condition"]: r for r in agg_rows if r["regime_tag"] == "full_100pct" and r["mode"] == "frozen"}
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.3))

    # Panel A: Independent Layer-6 Linear Probes A, B, C
    # VERIFIED against reports/stage11/diagnostic_probe_results.csv:
    #   Probe A: ap_pct (Participation AP)
    #   Probe B: ap_pct (Participant-Matched Edge AP)
    #   Probe C: f1_tuned_pct (Direction Probe F1 — NOT directional ranking accuracy!)
    p_conds = [
        ("M0", "M0", "M0"),
        ("M2", "M2b", "M2b"),
        ("M8", "M8", "M8"),
        ("M7", "M7", "M7"),
        ("M8_25pct", "M8_25pct", "M8 (25%)"),
        ("M7_25pct", "M7_25pct", "M7 (25%)"),
    ]
    probes = [
        ("probe_A_participation_event_mean", "ap_pct", "Probe A\n(Partic. AP)"),
        ("probe_B_participant_matched_edge", "ap_pct", "Probe B\n(PM-Edge AP)"),
        ("probe_C_reverse_direction", "f1_tuned_pct", "Probe C\n(Direction F1)"),
    ]
    xp = np.arange(len(probes))
    bw = 0.13
    for ci, (cond, col_key, lbl) in enumerate(p_conds):
        ms, sds = [], []
        for pf, col, _ in probes:
            vals = [float(r[col]) for r in probe_rows if r["condition"] == cond and r["probe_family"] == pf]
            ms.append(float(np.mean(vals)) if vals else 0.0)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        axes[0].bar(
            xp + (ci - 2.5) * bw,
            ms,
            bw,
            yerr=sds,
            capsize=2,
            color=COND_COLORS[col_key],
            edgecolor="#222",
            lw=0.5,
            label=lbl,
        )
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels([p[2] for p in probes], fontsize=9.2)
    axes[0].set_ylim(0, 118)
    axes[0].set_ylabel("Probe Score (%) — Mean ± SD")
    axes[0].set_title("A. Independent Layer-6 Linear Probes")
    axes[0].legend(loc="upper center", frameon=True, facecolor="white", ncol=3, fontsize=7.8, columnspacing=0.8, handletextpad=0.4)

    # Panel B: Frozen relational_h128 PM-Edge AP & Directional Ranking Accuracy
    c_list = [("M2", "M2b"), ("M8", "M8"), ("M7", "M7")]
    xb = np.arange(len(c_list))
    w = 0.35
    pm_m = [float(frz[c]["participant_matched_ap_mean_pct"]) for c, _ in c_list]
    pm_s = [float(frz[c]["participant_matched_ap_std_pp"]) for c, _ in c_list]
    dr_m = [float(frz[c]["dir_rank_acc_mean_pct"]) for c, _ in c_list]
    dr_s = [float(frz[c]["dir_rank_acc_std_pp"]) for c, _ in c_list]
    axes[1].bar(xb - w / 2, pm_m, w, yerr=pm_s, capsize=3, color="#2c5f8a", edgecolor="#222", lw=0.6, label="Frozen PM-Edge AP (%)")
    axes[1].bar(xb + w / 2, dr_m, w, yerr=dr_s, capsize=3, color="#c0392b", edgecolor="#222", lw=0.6, label="Frozen Dir. Rank Acc. (%)")
    for i in range(len(c_list)):
        axes[1].text(i - w / 2, pm_m[i] + pm_s[i] + 0.8, f"{pm_m[i]:.1f}", ha="center", fontsize=8.6, fontweight="bold")
        axes[1].text(i + w / 2, dr_m[i] + dr_s[i] + 0.8, f"{dr_m[i]:.1f}", ha="center", fontsize=8.6, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([lbl for _, lbl in c_list])
    axes[1].set_ylim(0, 110)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("B. Frozen Readout: Edge AP & Dir. Acc.")
    axes[1].legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.4)

    # Panel C: Negative FPR by Causal-Participant Group (Frozen 100%)
    groups = [
        ("group0_fpr", "Group 0\n(Neither)"),
        ("group1_fpr", "Group 1\n(One)"),
        ("group2_fpr", "Group 2\n(Both)"),
        ("reverse_fpr", "Reverse\nNeg."),
    ]
    xc = np.arange(len(groups))
    bw3 = 0.25
    for ci, (c, lbl) in enumerate(c_list):
        gm = [float(frz[c][f"{gk}_mean_pct"]) for gk, _ in groups]
        gs = [float(frz[c][f"{gk}_std_pp"]) for gk, _ in groups]
        axes[2].bar(xc + (ci - 1) * bw3, gm, bw3, yerr=gs, capsize=3, color=COND_COLORS[lbl], edgecolor="#222", lw=0.6, label=lbl)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([g[1] for g in groups], fontsize=9.0)
    axes[2].set_ylabel("False Positive Rate (%)")
    axes[2].set_title("C. Frozen Negative FPR by Group")
    axes[2].legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.6)

    fig.suptitle(
        "MAVEN-ERE Dev: Independent Layer-6 Probes and Frozen Encoder Readouts (3 Seeds)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "figA4_stage11_frozen_probes.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 10. figA5_esl_paired_ci.pdf  (ESL paired contrasts with 95% topic bootstrap CIs)
# ---------------------------------------------------------------------------
def make_figA5_esl_paired_ci(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    boot_rows = _read_csv(REPO_ROOT / "reports/stage12/bootstrap_results.csv")
    paired_rows = _read_csv(REPO_ROOT / "reports/stage12/paired_seed_differences.csv")

    b_map = {
        (r["mode"], r["comparison"]): r
        for r in boot_rows
        if r["seed"] == "seed_avg" and r["cluster_level"] == "topic_id"
    }
    p_map = {(r["mode"], r["comparison"]): r for r in paired_rows}

    candidate_specs = [
        ("frozen", "M7 - M2-S11", "Frz: M7 − M2b [Prim]"),
        ("frozen", "M7 - M8", "Frz: M7 − M8 [Prim]"),
        ("frozen", "M8 - M2-S11", "Frz: M8 − M2b [Sec]"),
        ("frozen", "M7 - M0", "Frz: M7 − M0 [Sec]"),
        ("frozen", "M3 - M2-S9B", "Frz: M3 − M2a [Mask]"),
        ("frozen", "M5 - M6", "Frz: M5 − M6 [Mask]"),
        ("finetuned", "M7 - M2-S11", "FT: M7 − M2b [Sec]"),
        ("finetuned", "M7 - M8", "FT: M7 − M8 [Sec]"),
        ("finetuned", "M8 - M2-S11", "FT: M8 − M2b [Sec]"),
        ("finetuned", "M3 - M2-S9B", "FT: M3 − M2a [Mask]"),
        ("finetuned", "M5 - M6", "FT: M5 − M6 [Mask]"),
    ]
    specs = [s for s in candidate_specs if (s[0], s[1]) in b_map]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.2), sharey=True)
    ys = np.arange(len(specs))[::-1]

    for ax_idx, (ax, m, xlabel, title, xlim) in enumerate([
        (axes[0], "f1", "Pooled OOF E2E F1 Difference (pp, 95% Topic-Boot CI)", "A. Paired ESL Effects: E2E F1", (-3.4, 11.8)),
        (axes[1], "ap", "Pooled OOF E2E AP Difference (pp, 95% Topic-Boot CI)", "B. Paired ESL Effects: E2E AP", (-2.9, 7.6)),
    ]):
        ax.axvline(0.0, color="#222", ls="--", lw=1.0)
        for y, (mode, comp, lbl) in zip(ys, specs):
            br = b_map[(mode, comp)]
            pr = p_map[(mode, comp)]
            diff = float(br[f"{m}_diff_pp"])
            lo = float(br[f"{m}_ci_low_pp"])
            hi = float(br[f"{m}_ci_high_pp"])
            col = "#1f77b4" if "[Prim]" in lbl else ("#7b2cbf" if "[Mask]" in lbl else "#666666")
            ax.errorbar(
                diff,
                y,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="D",
                color=col,
                ecolor=col,
                elinewidth=2.0,
                capsize=4,
                ms=5.5,
                zorder=3,
            )
            svals = []
            for s in (42, 137, 2026):
                sv = float(pr[f"{m}_diff_seed{s}_pp"])
                svals.append(sv)
                ax.scatter(
                    sv,
                    y + (0.17 if s == 42 else (0.0 if s == 137 else -0.17)),
                    marker=SEED_MARKERS[s],
                    s=24,
                    facecolor="white",
                    edgecolor="#222",
                    lw=0.8,
                    zorder=4,
                )
            p_raw = float(br[f"{m}_p_value"])
            p_h = br.get(f"{m}_p_holm")
            ann = f"{diff:+.2f} (p={p_raw:.3f}" + (f", pH={float(p_h):.3f})" if p_h not in (None, "") else ")")
            ax.text(max(hi, max(svals)) + 0.20, y, ann, va="center", ha="left", fontsize=8.2)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_xlim(*xlim)

    # Shared seed legend cleanly at top
    seed_handles = [
        axes[0].scatter([], [], marker=SEED_MARKERS[s], s=32, facecolor="white", edgecolor="#222", lw=0.9, label=f"Seed {s}")
        for s in (42, 137, 2026)
    ]
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([x[2] for x in specs], fontsize=9.2)
    fig.suptitle(
        "EventStoryLine v0.9: Paired Contrasts with 95% Topic-Level Bootstrap CIs (20 Topics, 2,000 Resamples)",
        fontsize=11.6,
        fontweight="bold",
        y=0.995,
    )
    fig.legend(
        handles=seed_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        facecolor="white",
        fontsize=8.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    return _save_pdf(fig, out_dir, "figA5_esl_paired_ci.pdf", preview_dir)


# ---------------------------------------------------------------------------
# 11. figA6_esl_fold_variability.pdf  (ESL fold-level vs seed-level variability)
# ---------------------------------------------------------------------------
def make_figA6_esl_fold_variability(out_dir: Path, preview_dir: Path | None) -> Path:
    _apply_pub_style()
    fold_rows = _read_csv(REPO_ROOT / "reports/stage12/fold_results.csv")

    prim = [("M0", "M0"), ("M2-S11", "M2b"), ("M8", "M8"), ("M7", "M7")]
    folds = [0, 1, 2, 3, 4]
    xs = np.arange(len(folds))
    offsets = {"M0": -0.22, "M2-S11": -0.07, "M8": 0.07, "M7": 0.22}

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.3), sharey=True)
    for ax, mode, title in [
        (axes[0], "frozen", "A. Frozen Encoder: Per-Fold E2E F1 (3 Seeds)"),
        (axes[1], "finetuned", "B. End-to-End Fine-Tuned: Per-Fold E2E F1 (3 Seeds)"),
    ]:
        for c_raw, c_disp in prim:
            f_means, f_sds = [], []
            for fid in folds:
                vs = [
                    float(r["test_e2e_f1"]) * 100.0
                    for r in fold_rows
                    if r["mode"] == mode and r["condition"] == c_raw and int(r["fold"]) == fid
                ]
                f_means.append(float(np.mean(vs)) if vs else 0.0)
                f_sds.append(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0)
                for r in fold_rows:
                    if r["mode"] == mode and r["condition"] == c_raw and int(r["fold"]) == fid:
                        ax.scatter(
                            fid + offsets[c_raw],
                            float(r["test_e2e_f1"]) * 100.0,
                            marker=SEED_MARKERS[int(r["seed"])],
                            s=26,
                            color=COND_COLORS[c_disp],
                            alpha=0.58,
                            zorder=2,
                        )
            ax.errorbar(
                xs + offsets[c_raw],
                f_means,
                yerr=f_sds,
                fmt="o-",
                color=COND_COLORS[c_disp],
                capsize=3.2,
                lw=1.8,
                ms=5.8,
                label=c_disp,
                zorder=3,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Fold {f}" for f in folds])
        ax.set_ylabel("Fold Test E2E F1 (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, facecolor="white", ncol=2, fontsize=9.0)

    fig.suptitle(
        "EventStoryLine v0.9: Fold-Level (Topic Shift) vs. Seed-Level Variability Across 5 Folds",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_pdf(fig, out_dir, "figA6_esl_fold_variability.pdf", preview_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export presentation-revised final report PDF figures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "reports/final_report_figures",
        help="Output directory for revised PDF figures (never overwrites reports/stage*/figures).",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Optional directory to also export PNG previews for visual verification.",
    )
    args = parser.parse_args()

    # Safety guard: refuse to write into any original stage figure directory
    resolved_out = args.out_dir.resolve()
    for stage_dir in (REPO_ROOT / "reports").glob("stage*"):
        if stage_dir.resolve() in resolved_out.parents or resolved_out == stage_dir.resolve():
            raise SystemExit(f"Refusing to overwrite original experimental artifacts under {stage_dir}")

    generators = [
        make_fig1_target_composition,
        make_fig2_heldout_f1_ap,
        make_fig3_joint_architecture,
        make_fig4_esl_intra_cross_probes,
        make_fig5_project_synthesis,
        make_figA1_m5_visibility,
        make_figA2_scaling_3000,
        make_figA3_stage11_supervision,
        make_figA4_stage11_frozen_probes,
        make_figA5_esl_paired_ci,
        make_figA6_esl_fold_variability,
    ]
    for fn in generators:
        p = fn(args.out_dir, args.preview_dir)
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
