"""Publication-quality PNG + PDF plots for Stage 8B."""

from __future__ import annotations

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
    "M5": "#7b2cbf",
    "M6": "#17becf",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pdf = out_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_fig1_masking_contrast_and_visibility(
    method_summary: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 1: True causal partner visibility (pre & post 80/10/10) and co-masked edges across M2-M6."""
    methods = ["M2", "M3", "M4", "M5", "M6"]
    x = np.arange(len(methods))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Partner visibility
    ax = axes[0]
    vis_any_pre = [float(method_summary[m]["vis_any_pre_pct_mean"]) for m in methods]
    vis_any_post = [float(method_summary[m]["vis_any_post_pct_mean"]) for m in methods]
    vis_all_post = [float(method_summary[m]["vis_all_post_pct_mean"]) for m in methods]
    b1 = ax.bar(x - w, vis_any_pre, width=w, color="#4c72b0", label="Any partner visible (pre-corr)")
    b2 = ax.bar(x, vis_any_post, width=w, color="#55a868", label="Any partner visible (post-80/10/10)")
    b3 = ax.bar(x + w, vis_all_post, width=w, color="#7b2cbf", label="ALL partners visible (post-80/10/10)")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Masked Causal Triggers with Visible Partner (%)")
    ax.set_title("A. True Causal Partner Visibility")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, frameon=True, loc="upper left")

    # Panel B: Both-endpoints-masked causal edges & causal target saturation
    ax = axes[1]
    both_pre = [float(method_summary[m]["edges_both_masked_pre_pct_mean"]) for m in methods]
    both_post = [float(method_summary[m]["edges_both_altered_post_pct_mean"]) for m in methods]
    sat_pct = [float(method_summary[m]["exposure_coverage"]["saturated_every_exposure_pct"]) for m in methods]
    b1 = ax.bar(x - w, both_pre, width=w, color="#c44e52", label="Edges: both endpoints selected (%)")
    b2 = ax.bar(x, both_post, width=w, color="#dd8452", label="Edges: both altered post-80/10/10 (%)")
    b3 = ax.bar(x + w, sat_pct, width=w, color="#8172b3", label="Causal pos. masked 100% of epochs (%)")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, max(both_pre + sat_pct) + 12)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Co-Masked Causal Edges & Exposure Saturation")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, frameon=True, loc="upper right")

    fig.suptitle("Stage 8B Masking Intervention Validation (9 Realizations: 3 Seeds × 3 Exposures)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_masking_contrast_and_visibility")


def plot_fig2_exposure_and_confounder_matching(
    method_summary: Dict[str, Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 2: Budget/exposure matching across M2-M6 and M5 vs M6 selected-pair confounder parity."""
    methods = ["M2", "M3", "M4", "M5", "M6"]
    x = np.arange(len(methods))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Event target share vs True causal target share
    ax = axes[0]
    ev_s = [float(method_summary[m]["event_target_share_pct_mean"]) for m in methods]
    tc_s = [float(method_summary[m]["true_causal_target_share_pct_mean"]) for m in methods]
    b1 = ax.bar(x - w / 2, ev_s, width=w, color="#4c72b0", label="Total event target share (%)")
    b2 = ax.bar(x + w / 2, tc_s, width=w, color="#d62728", label="True causal target share (%)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 33.5)
    ax.set_ylabel("Share of All MLM Targets (%)")
    ax.set_title("A. Matched Event Budget & Marginal Causal Exposure")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")

    # Panel B: M5 vs M6 normalized confounder comparison
    ax = axes[1]
    m5, m6 = method_summary["M5"], method_summary["M6"]
    metrics = [
        ("Coord. Pairs\n(×1k)", float(m5["coordinated_pairs_mean"]) / 1000.0, float(m6["coordinated_pairs_mean"]) / 1000.0),
        ("Prot. Tokens\n(×1k)", float(m5["protected_partner_tokens_mean"]) / 1000.0, float(m6["protected_partner_tokens_mean"]) / 1000.0),
        ("Target Len\n(subwords)", float(m5["sel_pair_mean_target_len_mean"]), float(m6["sel_pair_mean_target_len_mean"])),
        ("Target Deg.\n(in-graph)", float(m5["sel_pair_mean_target_gdeg_mean"]), float(m6["sel_pair_mean_target_gdeg_mean"])),
        ("Partner Deg.\n(in-graph)", float(m5["sel_pair_mean_partner_gdeg_mean"]), float(m6["sel_pair_mean_partner_gdeg_mean"])),
        ("Effect Masked\n(% / 10)", float(m5["sel_pair_effect_masked_pct_mean"]) / 10.0, float(m6["sel_pair_effect_masked_pct_mean"]) / 10.0),
    ]
    xm = np.arange(len(metrics))
    v5 = [m[1] for m in metrics]
    v6 = [m[2] for m in metrics]
    b1 = ax.bar(xm - w / 2, v5, width=w, color=COND_COLORS["M5"], label="M5 (True Causal Edges)")
    b2 = ax.bar(xm + w / 2, v6, width=w, color=COND_COLORS["M6"], label="M6 (Matched Shuffled Edges)")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xm)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8)
    ax.set_ylim(0, max(v5 + v6) + 3.0)
    ax.set_ylabel("Metric Value (Scaled)")
    ax.set_title("B. M5 vs M6 Structural & Confounder Parity")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")

    fig.suptitle("Stage 8B Budget Parity & M5/M6 Confounder Matching", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_exposure_and_confounder_matching")


def plot_fig3_mlm_validation_and_partner_diag(
    mlm_rows: Sequence[Dict],
    partner_diag_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 3: Fixed-dev MLM stratified accuracy (M0-M6) and paired partner-visibility MLM diagnostic."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Fixed-dev MLM overall, true causal, and other-event accuracy at step 500
    ax = axes[0]
    conds = [r["condition"] for r in mlm_rows]
    x = np.arange(len(conds))
    w = 0.26
    ov = [float(r["dev_accuracy"]) * 100.0 for r in mlm_rows]
    ca = [float(r["true_causal_acc"]) * 100.0 for r in mlm_rows]
    ot = [float(r["other_event_acc"]) * 100.0 for r in mlm_rows]
    ax.bar(x - w, ov, width=w, color="#4c72b0", label="Overall MLM Acc (%)")
    ax.bar(x, ca, width=w, color="#d62728", label="True Causal Trigger Acc (%)")
    ax.bar(x + w, ot, width=w, color="#2ca02c", label="Other Event Trigger Acc (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylim(45, 72)
    ax.set_ylabel("Fixed Internal-Dev Accuracy (%)")
    ax.set_title("A. Fixed Internal-Dev MLM Reconstruction (Step 500)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, frameon=True, loc="lower right")

    # Panel B: Paired partner-visibility diagnostic (CE drop when true partner vs matched partner visible)
    ax = axes[1]
    pconds = [r["condition"] for r in partner_diag_rows]
    xp = np.arange(len(pconds))
    ce_gain = [float(r["partner_ce_benefit"]) for r in partner_diag_rows]
    acc_gain = [float(r["partner_acc_benefit_pp"]) for r in partner_diag_rows]
    ax.axhline(0.0, color="black", lw=0.9, ls="--")
    bars = ax.bar(xp, ce_gain, width=0.52, color=[COND_COLORS[c] for c in pconds], alpha=0.9)
    for b, ag in zip(bars, acc_gain):
        v = b.get_height()
        va = "bottom" if v >= 0 else "top"
        off = 0.008 if v >= 0 else -0.008
        ax.text(b.get_x() + b.get_width() / 2, v + off, f"{v:+.3f}\n({ag:+.1f}pp)", ha="center", va=va, fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(pconds)
    ymin = min(0.0, min(ce_gain) - 0.05)
    ymax = max(ce_gain) + 0.09
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("ΔCE: Matched-Partner − True-Partner Visible")
    ax.set_title("B. Partner-Visibility MLM Sensitivity (Higher = More Partner Use)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    fig.suptitle("Intermediate MLM Evaluation Across M0–M6 (500 Matched Updates, Seed 42)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_mlm_validation_and_partner_diag")


def plot_fig4_downstream_all_conditions(
    ds_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 4: Downstream E2E F1 and AP across all 7 conditions (M0-M6) for relational_h128 & concat_h256."""
    conds = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
    settings = [
        ("Frozen\nConcat H=256", "frozen", "concat_h256"),
        ("Frozen\nRel H=128", "frozen", "relational_h128"),
        ("Fine-Tuned\nConcat H=256", "finetuned", "concat_h256"),
        ("Fine-Tuned\nRel H=128 (Primary)", "finetuned", "relational_h128"),
    ]
    x = np.arange(len(settings))
    w = 0.115

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, metric, ylabel, title in [
        (axes[0], "e2e_f1", "End-to-End Positive-Class F1 (%)", "A. End-to-End F1 Across All Conditions (M0–M6)"),
        (axes[1], "e2e_ap", "End-to-End Average Precision (%)", "B. End-to-End AP Across All Conditions (M0–M6)"),
    ]:
        all_v = []
        for ci, c in enumerate(conds):
            vals = []
            for _, mode, rtag in settings:
                r = next(r for r in ds_rows if r["mode"] == mode and r["readout_tag"] == rtag and r["condition"] == c)
                v = float(r[metric]) * 100.0
                vals.append(v)
                all_v.append(v)
            ax.bar(x + (ci - 3) * w, vals, width=w, color=COND_COLORS[c], label=c, alpha=0.93)
        ax.set_xticks(x)
        ax.set_xticklabels([s[0] for s in settings], fontsize=8.5)
        ax.set_ylim(max(0.0, min(all_v) - 1.5), max(all_v) + 1.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, ncol=7, frameon=True, loc="upper left")

    fig.suptitle("Downstream Event Causality Identification (100% Training Data, Seed 42, Internal Dev)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_downstream_all_conditions")


def plot_fig5_paired_effects_stage8b(
    paired_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 5: Forest plot of paired document-bootstrap 95% CIs for M5−M6, M5−M3, M5−M2, M6−M3."""
    comps = ["M5 - M6", "M5 - M3", "M5 - M2", "M6 - M3"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)

    # Order y rows: FT Rel H=128, FT Concat H=256, Frozen Rel H=128, Frozen Concat H=256
    panels = [
        ("finetuned", "relational_h128", "FT Rel-128"),
        ("finetuned", "concat_h256", "FT Concat-256"),
        ("frozen", "relational_h128", "Frz Rel-128"),
        ("frozen", "concat_h256", "Frz Concat-256"),
    ]
    comp_colors = {
        "M5 - M6": "#7b2cbf",
        "M5 - M3": "#d62728",
        "M5 - M2": "#2ca02c",
        "M6 - M3": "#17becf",
    }

    for ax, metric_prefix, xlabel, title in [
        (axes[0], "f1", "Paired ΔF1 (percentage points, 95% doc bootstrap CI)", "A. Paired End-to-End F1 Differences"),
        (axes[1], "ap", "Paired ΔAP (percentage points, 95% doc bootstrap CI)", "B. Paired End-to-End AP Differences"),
    ]:
        ax.axvline(0.0, color="black", lw=1.0, ls="--")
        y_ticks = []
        y_labels = []
        y_cursor = 0
        for mode, rtag, plbl in panels:
            for ci, comp in enumerate(comps):
                r = next(
                    (x for x in paired_rows if x["mode"] == mode and x["readout_tag"] == rtag and x["comparison"] == comp),
                    None,
                )
                if r is None:
                    continue
                diff = float(r[f"{metric_prefix}_diff_pp"])
                lo = float(r[f"{metric_prefix}_ci_low_pp"])
                hi = float(r[f"{metric_prefix}_ci_high_pp"])
                ax.errorbar(
                    diff, y_cursor, xerr=[[diff - lo], [hi - diff]],
                    fmt="o", color=comp_colors[comp], capsize=3, lw=1.6, markersize=5.5,
                    label=comp if (mode == "finetuned" and rtag == "relational_h128") else None,
                )
                y_ticks.append(y_cursor)
                y_labels.append(f"{plbl}: {comp}")
                y_cursor += 1
            y_cursor += 0.6
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=8.5, frameon=True)
    fig.suptitle("Stage 8B Key Paired Contrasts (2,000 Document Bootstrap Resamples, 291 Dev Docs)", fontsize=11, y=1.05)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, out_dir, "fig5_paired_effects_stage8b")


def plot_fig6_participant_matched_and_repr(
    ds_rows: Sequence[Dict],
    repr_rows: Sequence[Dict],
    out_dir: Path,
) -> Dict[str, str]:
    """Fig 6: Participant-matched causal edge AP across M0-M6 & Layer-6 representation distances."""
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # Panel A: Participant-matched edge AP (FT Rel-128 vs Frozen Rel-128)
    ax = axes[0]
    conds = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
    x = np.arange(len(conds))
    w = 0.36
    ft_pm = [float(next(r for r in ds_rows if r["mode"] == "finetuned" and r["readout_tag"] == "relational_h128" and r["condition"] == c)["participant_matched_ap"]) * 100.0 for c in conds]
    fr_pm = [float(next(r for r in ds_rows if r["mode"] == "frozen" and r["readout_tag"] == "relational_h128" and r["condition"] == c)["participant_matched_ap"]) * 100.0 for c in conds]
    b1 = ax.bar(x - w / 2, fr_pm, width=w, color="#4c72b0", label="Frozen Rel H=128")
    b2 = ax.bar(x + w / 2, ft_pm, width=w, color="#7b2cbf", label="Fine-Tuned Rel H=128")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylim(min(fr_pm) - 2.0, max(ft_pm) + 2.0)
    ax.set_ylabel("Participant-Matched Edge AP (%)")
    ax.set_title("A. Participant-Matched Edge AP (3,452 Pos vs 38,826 G2 Neg)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True, loc="upper left")

    # Panel B: Layer-6 pre-FT relative L2 distances (causal vs other event triggers)
    ax = axes[1]
    pairs = [("M5", "M0"), ("M6", "M0"), ("M5", "M6"), ("M5", "M3"), ("M5", "M2"), ("M3", "M2")]
    xp = np.arange(len(pairs))
    c_l2, o_l2 = [], []
    for a, b in pairs:
        rc = next((r for r in repr_rows if r["stage_family"] == "pre_ft" and r["model_a"] == a and r["model_b"] == b and int(r["layer"]) == 6 and r["group"] == "true_causal_trigger"), None)
        ro = next((r for r in repr_rows if r["stage_family"] == "pre_ft" and r["model_a"] == a and r["model_b"] == b and int(r["layer"]) == 6 and r["group"] == "other_event_trigger"), None)
        c_l2.append(float(rc["rel_l2_mean"]) * 100.0 if rc else 0.0)
        o_l2.append(float(ro["rel_l2_mean"]) * 100.0 if ro else 0.0)
    b1 = ax.bar(xp - w / 2, c_l2, width=w, color="#d62728", label="True Causal Triggers")
    b2 = ax.bar(xp + w / 2, o_l2, width=w, color="#2ca02c", label="Other Event Triggers")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{a} vs {b}" for a, b in pairs], fontsize=8.5)
    ax.set_ylim(0, max(c_l2 + o_l2) + 2.5)
    ax.set_ylabel("Pre-FT Layer-6 Relative L2 Distance (%)")
    ax.set_title("B. Pre-FT Representation Shift & Causal Trigger Selectivity")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True, loc="upper right")

    fig.suptitle("Stage 8B Causal-Edge Discrimination & Representation Analysis", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_participant_matched_and_repr")
