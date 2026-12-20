"""Stage 11 publication-quality figures (PNG + PDF) for joint MLM + directional relational supervision."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

COND_COLORS = {
    "M0": "#6c757d",
    "M2": "#2ca02c",
    "M3": "#d62728",
    "M5": "#9467bd",
    "M7": "#1f77b4",
    "M8": "#ff7f0e",
    "M7_25pct": "#17becf",
    "M8_25pct": "#e377c2",
}
SEED_MARKERS = {42: "o", 137: "s", 2026: "^"}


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


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    pdf_p = out_dir / f"{stem}.pdf"
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_p, bbox_inches="tight")
    plt.close(fig)
    return png_p, pdf_p


def plot_fig1_joint_architecture_flow(out_dir: Path, frozen_lambda: float = 0.5) -> Tuple[Path, Path]:
    """Fig 1: Joint intermediate training architecture, shared encoder flow, and strict head discard."""
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#222", lw=1.3, fs=9.0, bold=False):
        r = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(r)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=("bold" if bold else "normal"),
        )

    def arrow(x1, y1, x2, y2, lbl="", color="#222", ls="-"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6, "linestyle": ls},
        )
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, lbl, ha="center", va="bottom", fontsize=8.0, color=color)

    box(0.2, 2.0, 2.1, 1.5, "M2 Masked Window\n(L=512, 15% MLM,\n25% Event Cap,\nIdentical M2/M7/M8)", "#eef5fc", bold=True)
    box(2.8, 2.0, 2.1, 1.5, "Shared Encoder\nDistilRoBERTa-base\n(Single Forward Pass\nHidden States H)", "#d9ead3", bold=True)
    arrow(2.35, 2.75, 2.75, 2.75)

    # Top MLM branch
    box(5.5, 3.6, 2.6, 1.3, "MLM Head (lm_head)\nPredict 15% Masked\nTokens -> L_MLM\n(token-normalized CE)", "#fff2cc")
    arrow(4.95, 3.15, 5.45, 4.2, "")
    ax.text(5.12, 3.85, "masked\npos", ha="right", va="bottom", fontsize=7.8, color="#222")

    # Bottom Auxiliary Relational branch
    box(5.5, 0.95, 2.6, 1.85, "Visible Trigger Pooling\nh_A, h_B (non-MLM spans)\nz = [h_A; h_B; h_A-h_B; h_A*h_B]\nAux MLP (3072->128->1)\nM7: True | M8: Rewired", "#fce5cd")
    arrow(4.95, 2.35, 5.45, 1.85, "")
    ax.text(5.12, 1.88, "visible\ntriggers", ha="right", va="top", fontsize=7.8, color="#222")

    # Joint Loss box
    box(8.6, 2.1, 1.55, 1.5, f"Joint Loss\nL_MLM +\nλ·L_rel\n(λ={frozen_lambda},\nw_pos=4.0)", "#f4cccc", bold=True)
    arrow(8.15, 4.15, 8.55, 3.25)
    arrow(8.15, 1.85, 8.55, 2.55)
    # Gradient feedback arrow routed cleanly underneath all boxes
    ax.annotate(
        "", xy=(3.85, 1.95), xytext=(9.35, 2.05),
        arrowprops={"arrowstyle": "->", "color": "#b22222", "lw": 1.6, "linestyle": "--", "connectionstyle": "arc3,rad=-0.42"},
    )
    ax.text(6.6, 0.05, "Both objectives update shared DistilRoBERTa encoder (gradients logged separately)", ha="center", fontsize=8.4, color="#b22222", fontweight="bold")

    # Downstream transfer box (Aux head discarded!)
    box(10.5, 2.1, 1.35, 1.5, "Export ONLY\nEncoder\n(Aux Head\nDiscarded!)\n-> Fresh\nDownstream", "#e6e0f8", ec="#4b2e83", lw=1.6, bold=True, fs=8.3)
    arrow(10.2, 2.85, 10.45, 2.85, color="#4b2e83")

    ax.set_title(
        "Stage 11: Joint MLM + Explicit Directional Causal-Relation Intermediate Pre-training Architecture",
        fontsize=11.5,
        fontweight="bold",
        pad=8,
    )
    return _save_fig(fig, out_dir, "fig1_joint_architecture_flow")


def plot_fig2_pair_composition_and_control(
    pair_audit: Dict[str, object],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 2: Positive/negative relational pair composition and M7 vs M8 structural matching."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    s_m7 = pair_audit["sampling_by_condition_seed"]["M7_s42"]
    s_m8 = pair_audit["sampling_by_condition_seed"]["M8_s42"]
    rw = pair_audit["m8_rewiring_audits"]["seed_42"]
    ve = pair_audit["visibility_filter_effect_seed42_exp0"]

    # Panel A: Sampled pair pool counts (Exposure 0, seed 42)
    pools = ["pos", "rev_neg", "g2_hard_neg", "ord_neg"]
    plabels = ["Positive", "Rev-Pos\nHard Neg", "Group-2\nHard Neg", "Ordinary\nNeg"]
    x = np.arange(len(pools))
    w = 0.36
    v7 = [int(s_m7["exposure0_pool_counts"].get(p, 0)) for p in pools]
    v8 = [int(s_m8["exposure0_pool_counts"].get(p, 0)) for p in pools]
    axes[0].bar(x - w / 2, v7, w, color=COND_COLORS["M7"], edgecolor="#222", lw=0.6, label="M7 (True Causal)")
    axes[0].bar(x + w / 2, v8, w, color=COND_COLORS["M8"], edgecolor="#222", lw=0.6, label="M8 (Rewired Control)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(plabels)
    axes[0].set_ylabel("Sampled Pairs (Exposure 0, Seed 42)")
    axes[0].set_title("A. Sampled Relational Pair Pools")
    axes[0].legend(loc="upper right", frameon=True)

    # Panel B: M7 vs M8 structural matching (within-sentence %, forward %, mean tok dist)
    metrics_b = [
        ("Within-Sent\nPos (%)", float(s_m7["exposure0_pos_within_sent_pct"]), float(s_m8["exposure0_pos_within_sent_pct"])),
        ("Within-Sent\nNeg (%)", float(s_m7["exposure0_neg_within_sent_pct"]), float(s_m8["exposure0_neg_within_sent_pct"])),
        ("Forward\nPos (%)", float(s_m7["exposure0_pos_forward_pct"]), float(s_m8["exposure0_pos_forward_pct"])),
        ("Doc Within-\nSent (%)", float(rw["true_within_sent_pct"]), float(rw["shuffled_within_sent_pct"])),
    ]
    xb = np.arange(len(metrics_b))
    axes[1].bar(xb - w / 2, [m[1] for m in metrics_b], w, color=COND_COLORS["M7"], edgecolor="#222", lw=0.6, label="M7 (True)")
    axes[1].bar(xb + w / 2, [m[2] for m in metrics_b], w, color=COND_COLORS["M8"], edgecolor="#222", lw=0.6, label="M8 (Rewired)")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([m[0] for m in metrics_b])
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title(f"B. Structural Match (M8 True Overlap={rw['accidental_true_edge_overlap_pct']:.2f}%)")
    axes[1].legend(loc="lower right", frameon=True)

    # Panel C: Visibility filtering effect (all mentions vs visible triggers only)
    vis_bars = [
        ("Within-Sent\n(%)", float(ve["all_mentions_within_sent_pct"]), float(ve["visible_only_within_sent_pct"])),
        ("CAUSE Share\n(%)", float(ve["all_mentions_cause_pct"]), float(ve["visible_only_cause_pct"])),
        ("Mean Tok\nDist", float(ve["all_mentions_tok_dist_mean"]), float(ve["visible_only_tok_dist_mean"])),
    ]
    xc = np.arange(len(vis_bars))
    axes[2].bar(xc - w / 2, [v[1] for v in vis_bars], w, color="#7f7f7f", edgecolor="#222", lw=0.6, label="All Complete Mentions")
    axes[2].bar(xc + w / 2, [v[2] for v in vis_bars], w, color="#2ca02c", edgecolor="#222", lw=0.6, label="Visible (Non-MLM) Only")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([v[0] for v in vis_bars])
    axes[2].set_ylabel("Value (% or Subwords)")
    axes[2].set_title(f"C. Visibility Filter Impact (Retention={ve['retention_ratio_pct']:.1f}%)")
    axes[2].legend(loc="best", frameon=True)

    fig.suptitle(
        "Stage 11 Auxiliary Pair Composition, M8 Constrained Rewiring Audit, and Visible-Trigger Filter",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_pair_composition_and_control")


def plot_fig3_training_loss_curves(
    train_history_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 3: MLM training loss, auxiliary relation loss, and auxiliary balanced accuracy across 500 updates."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    def _mean_curve(cond: str, field: str) -> Tuple[np.ndarray, np.ndarray]:
        by_u: Dict[int, List[float]] = {}
        for r in train_history_rows:
            if str(r["condition"]) == cond:
                by_u.setdefault(int(r["update"]), []).append(float(r[field]))
        us = sorted(by_u.keys())
        ys = [float(np.mean(by_u[u])) for u in us]
        # Smooth with 10-step moving average for readable curves
        if len(ys) >= 10:
            k = 10
            ys_sm = np.convolve(ys, np.ones(k) / k, mode="valid")
            us_sm = us[k - 1 :]
            return np.array(us_sm), ys_sm
        return np.array(us), np.array(ys)

    for cond in ["M2", "M7", "M8", "M7_25pct", "M8_25pct"]:
        u, y = _mean_curve(cond, "mlm_loss")
        if u.size > 0:
            axes[0].plot(u, y, label=cond, color=COND_COLORS[cond], lw=1.7)
    axes[0].set_xlabel("Optimizer Update")
    axes[0].set_ylabel("Training MLM Cross-Entropy (10-step MA)")
    axes[0].set_title("A. Shared MLM Training Loss")
    axes[0].legend(loc="upper right", frameon=True)

    for cond in ["M7", "M8", "M7_25pct", "M8_25pct"]:
        u, y = _mean_curve(cond, "rel_loss")
        if u.size > 0:
            axes[1].plot(u, y, label=cond, color=COND_COLORS[cond], lw=1.7)
    axes[1].axhline(np.log(2.0), color="#555", ls=":", lw=1.0, label="Chance (ln 2)")
    axes[1].set_xlabel("Optimizer Update")
    axes[1].set_ylabel("Normalized Weighted BCE (10-step MA)")
    axes[1].set_title("B. Auxiliary Relation Loss (L_relation)")
    axes[1].legend(loc="best", frameon=True)

    for cond in ["M7", "M8", "M7_25pct", "M8_25pct"]:
        u, y = _mean_curve(cond, "aux_bal_acc")
        if u.size > 0:
            axes[2].plot(u, y * 100.0, label=cond, color=COND_COLORS[cond], lw=1.7)
    axes[2].axhline(50.0, color="#555", ls=":", lw=1.0, label="Chance (50%)")
    axes[2].set_xlabel("Optimizer Update")
    axes[2].set_ylabel("Auxiliary Train Balanced Accuracy (%)")
    axes[2].set_title("C. Auxiliary Head Convergence (Train)")
    axes[2].legend(loc="lower right", frameon=True)

    fig.suptitle(
        "Stage 11 Intermediate Joint Training Dynamics (3-Seed Mean, 500 Updates)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_training_loss_curves")


def plot_fig4_gradient_norms_and_divergence(
    grad_rows: Sequence[Dict[str, object]],
    div_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 4: Objective-specific encoder gradient norms, ratio, and Layer-6 divergence during joint training."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    def _agg_g(cond: str, field: str) -> Tuple[List[int], List[float], List[float]]:
        by_u: Dict[int, List[float]] = {}
        for r in grad_rows:
            if str(r["condition"]) == cond:
                by_u.setdefault(int(r["update"]), []).append(float(r[field]))
        us = sorted(by_u.keys())
        ms = [float(np.mean(by_u[u])) for u in us]
        sds = [float(np.std(by_u[u], ddof=1)) if len(by_u[u]) > 1 else 0.0 for u in us]
        return us, ms, sds

    # Panel A: Encoder gradient norms (MLM vs lambda*Rel) for M7 and M8
    for cond, ls in [("M7", "-"), ("M8", "--")]:
        u, m_mlm, _ = _agg_g(cond, "enc_grad_norm_mlm")
        _, m_rel, _ = _agg_g(cond, "enc_grad_norm_rel_scaled")
        if u:
            axes[0].plot(u, m_mlm, "o" + ls, color=COND_COLORS[cond], alpha=0.55, lw=1.4, label=f"{cond}: ||∇_enc L_MLM||")
            axes[0].plot(u, m_rel, "s" + ls, color=COND_COLORS[cond], lw=2.0, label=f"{cond}: ||∇_enc λ·L_rel||")
    axes[0].set_xlabel("Optimizer Update")
    axes[0].set_ylabel("Encoder Parameter Gradient L2 Norm")
    axes[0].set_title("A. Objective-Specific Encoder Gradients")
    axes[0].legend(loc="best", frameon=True, fontsize=7.6)

    # Panel B: Gradient norm ratio (lambda*Rel / MLM)
    for cond in ["M7", "M8", "M7_25pct", "M8_25pct"]:
        u, m_r, s_r = _agg_g(cond, "grad_norm_ratio_rel_over_mlm")
        if u:
            axes[1].errorbar(u, m_r, yerr=s_r, fmt="o-", color=COND_COLORS[cond], capsize=3, lw=1.6, label=cond)
    axes[1].axhline(1.0, color="#444", ls=":", lw=1.0, label="1:1 Parity")
    axes[1].set_xlabel("Optimizer Update")
    axes[1].set_ylabel("||∇_enc(λ·L_rel)|| / ||∇_enc(L_MLM)||")
    axes[1].set_title("B. Auxiliary-to-MLM Gradient Ratio")
    axes[1].legend(loc="best", frameon=True)

    # Panel C: Layer-6 representation divergence from M0 during training (seed 42)
    for cond in ["M2", "M7", "M8"]:
        pts = sorted([r for r in div_rows if str(r["condition"]) == cond], key=lambda x: int(x["update"]))
        if pts:
            axes[2].plot(
                [int(p["update"]) for p in pts],
                [float(p["rel_l2_vs_m0"]) * 100.0 for p in pts],
                "o-",
                color=COND_COLORS[cond],
                lw=1.8,
                label=cond,
            )
    axes[2].set_xlabel("Optimizer Update (Seed 42)")
    axes[2].set_ylabel("Layer-6 Mention Rel-L2 vs. M0 (%)")
    axes[2].set_title("C. Representation Divergence vs. M0")
    axes[2].legend(loc="lower right", frameon=True)

    fig.suptitle(
        "Stage 11 Gradient Balance and Representation Evolution During Joint Pre-training",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_gradient_norms_and_divergence")


def plot_fig5_multiseed_downstream_f1_ap(
    downstream_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    hist_agg_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 5: Multi-seed downstream E2E F1 and AP (100% supervision, internal_dev) for M2, M7, M8 + historical M0/M3/M5."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # Build lookup for Stage 11 full_100pct and Stage 9B historical relational_h128
    s11_agg = {(r["mode"], r["condition"]): r for r in agg_rows if r["regime_tag"] == "full_100pct"}
    hist_agg = {(r["mode"], r["condition"]): r for r in hist_agg_rows if r["readout_tag"] == "relational_h128"}
    conds_plot = ["M0", "M3", "M5", "M2", "M8", "M7"]
    xlabels = ["M0\n(Hist.)", "M3\n(Hist.)", "M5\n(Hist.)", "M2\n(Stage 11)", "M8\n(Shuffled)", "M7\n(True Aux)"]
    xs = np.arange(len(conds_plot))

    for row_i, mode in enumerate(["finetuned", "frozen"]):
        for col_i, (metric, mlbl) in enumerate([("e2e_f1", "End-to-End F1 (%)"), ("e2e_ap", "End-to-End AP (%)")]):
            ax = axes[row_i, col_i]
            means, stds, colors, hatches = [], [], [], []
            for c in conds_plot:
                if c in ("M0", "M3", "M5"):
                    r = hist_agg[(mode, c)]
                    hatches.append("//")
                else:
                    r = s11_agg[(mode, c)]
                    hatches.append("")
                means.append(float(r[f"{metric}_mean_pct"]))
                stds.append(float(r[f"{metric}_std_pp"]))
                colors.append(COND_COLORS[c])

            bars = ax.bar(
                xs, means, yerr=stds, capsize=4, color=colors, alpha=0.82,
                edgecolor="#222", lw=0.8, zorder=2, error_kw={"elinewidth": 1.2, "ecolor": "#111", "zorder": 3},
            )
            for b, h in zip(bars, hatches):
                if h:
                    b.set_hatch(h)

            # Overlay individual Stage 11 seeds for M2, M8, M7
            jitter = {42: -0.15, 137: 0.0, 2026: 0.15}
            for s in (42, 137, 2026):
                sx, sy = [], []
                for idx, c in enumerate(conds_plot):
                    if c not in ("M2", "M8", "M7"):
                        continue
                    matches = [
                        r for r in downstream_rows
                        if r["regime_tag"] == "full_100pct" and r["mode"] == mode and r["condition"] == c and int(r["seed"]) == s
                    ]
                    if matches:
                        sx.append(idx + jitter[s])
                        sy.append(float(matches[0][metric]) * 100.0)
                ax.scatter(
                    sx, sy, marker=SEED_MARKERS[s], s=32, facecolor="white",
                    edgecolor="#111", lw=0.9, label=(f"Seed {s}" if row_i == 0 and col_i == 0 else None), zorder=4,
                )

            ax.axvline(2.5, color="#555", ls=":", lw=1.0)
            for rect, m, sd in zip(bars, means, stds):
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0, m + sd + 0.18, f"{m:.2f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                )
            lo = max(0.0, min(means) - 3.0)
            hi = min(100.0, max(means) + 2.8)
            ax.set_ylim(lo, hi)
            ax.set_xticks(xs)
            ax.set_xticklabels(xlabels, fontsize=8.3)
            ax.set_ylabel(mlbl)
            ax.set_title(f"{'Fine-Tuned' if mode == 'finetuned' else 'Frozen Probe'} relational_h128 — {mlbl}")
            if row_i == 0 and col_i == 0:
                ax.legend(loc="lower left", frameon=True, title="Stage 11 seeds (hatched = Stage 9B context)")

    fig.suptitle(
        "Stage 11 Multi-Seed Downstream Results (100% Supervision, internal_dev, 3 Seeds)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_multiseed_downstream_f1_ap")


def plot_fig6_paired_effects_ci(
    bootstrap_rows: Sequence[Dict[str, object]],
    paired_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 6: Paired effects (M7-M2, M7-M8, M8-M2) with 95% doc-bootstrap CIs across regimes."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), sharey=True)

    specs_y = [
        ("full_100pct", "finetuned", "M7 - M2", "100% FT: M7 − M2 [Prim]"),
        ("full_100pct", "finetuned", "M7 - M8", "100% FT: M7 − M8 [Prim]"),
        ("full_100pct", "finetuned", "M8 - M2", "100% FT: M8 − M2 [Sec]"),
        ("full_100pct", "frozen", "M7 - M2", "100% Frz: M7 − M2 [Prim]"),
        ("full_100pct", "frozen", "M7 - M8", "100% Frz: M7 − M8 [Prim]"),
        ("full_100pct", "frozen", "M8 - M2", "100% Frz: M8 − M2 [Sec]"),
        ("budget_matched_25pct", "finetuned", "M7_25pct - M2", "25% Match FT: M7 − M2 [Prim]"),
        ("budget_matched_25pct", "finetuned", "M7_25pct - M8_25pct", "25% Match FT: M7 − M8 [Prim]"),
        ("budget_matched_25pct", "frozen", "M7_25pct - M2", "25% Match Frz: M7 − M2 [Prim]"),
        ("budget_matched_25pct", "frozen", "M7_25pct - M8_25pct", "25% Match Frz: M7 − M8 [Prim]"),
    ]
    b_map = {
        (str(r["regime_tag"]), str(r["mode"]), str(r["comparison"])): r
        for r in bootstrap_rows
        if str(r["seed"]) == "seed_avg"
    }
    p_map = {(str(r["regime_tag"]), str(r["mode"]), str(r["comparison"])): r for r in paired_rows}

    ys = np.arange(len(specs_y))[::-1]
    for ax, m, xlabel, title in [
        (axes[0], "f1", "E2E F1 Difference (pp, 95% doc-bootstrap CI)", "Paired Effects: E2E F1"),
        (axes[1], "ap", "E2E AP Difference (pp, 95% doc-bootstrap CI)", "Paired Effects: E2E AP"),
    ]:
        ax.axvline(0.0, color="#222", ls="--", lw=1.0)
        for y, (reg, mode, comp, lbl) in zip(ys, specs_y):
            br = b_map.get((reg, mode, comp))
            pr = p_map.get((reg, mode, comp))
            if br is None or pr is None:
                continue
            diff = float(br[f"{m}_diff_pp"])
            lo = float(br[f"{m}_ci_low_pp"])
            hi = float(br[f"{m}_ci_high_pp"])
            col = "#1f77b4" if "[Prim]" in lbl else "#7f7f7f"
            ax.errorbar(
                diff, y, xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="D", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=5.5, zorder=3,
            )
            seed_vals = []
            for s in (42, 137, 2026):
                sv = float(pr[f"{m}_diff_seed{s}_pp"])
                seed_vals.append(sv)
                ax.scatter(
                    sv, y + (0.16 if s == 42 else (0.0 if s == 137 else -0.16)),
                    marker=SEED_MARKERS[s], s=24, facecolor="white", edgecolor="#222", lw=0.7, zorder=4,
                )
            p_raw = float(br[f"{m}_p_value"])
            p_h = br.get(f"{m}_p_holm")
            ann = f"{diff:+.2f} (p={p_raw:.3f}" + (f", pH={float(p_h):.3f})" if p_h not in (None, "") else ")")
            ax.text(max(hi, max(seed_vals)) + 0.16, y, ann, va="center", ha="left", fontsize=7.6)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin - 0.3, -1.2), xmax + 2.5)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([x[3] for x in specs_y], fontsize=8.3)
    fig.suptitle(
        "Stage 11 Paired Contrasts on internal_dev (2,000 Seed-Averaged Document Resamples)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_paired_effects_ci")


def plot_fig7_supervision_scaling(
    agg_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 7: Performance vs downstream supervision (10%, 25% reduced after full, 25% budget-matched, 100%)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0))
    amap = {(str(r["regime_tag"]), str(r["mode"]), str(r["condition"])): r for r in agg_rows}

    reg_x = [
        ("reduced_10pct_after_full", "10% DS\n(Full Aux)"),
        ("reduced_25pct_after_full", "25% DS\n(Full Aux)"),
        ("full_100pct", "100% DS\n(Full Aux)"),
    ]
    xs = np.array([0, 1, 2], dtype=float)

    for row_i, mode in enumerate(["finetuned", "frozen"]):
        for col_i, (metric, mlbl) in enumerate([("e2e_f1", "E2E F1 (%)"), ("e2e_ap", "E2E AP (%)")]):
            ax = axes[row_i, col_i]
            for cond, lbl in [("M2", "M2 (MLM-only)"), ("M7", "M7 (100% True Aux)"), ("M8", "M8 (100% Shuf Aux)")]:
                ms = [float(amap[(rt, mode, cond)][f"{metric}_mean_pct"]) for rt, _ in reg_x]
                sds = [float(amap[(rt, mode, cond)][f"{metric}_std_pp"]) for rt, _ in reg_x]
                ax.errorbar(xs, ms, yerr=sds, fmt="o-", color=COND_COLORS[cond], capsize=4, lw=2.0, markersize=6, label=lbl)

            # Plot separate annotation-budget-matched 25% regime clearly at x=3.2
            ax.axvline(2.55, color="#555", ls=":", lw=1.1)
            for offset, (cond, rtag, lbl) in [
                (-0.18, ("M2", "reduced_25pct_after_full", "M2 @ 25% DS")),
                (0.0, ("M7_25pct", "budget_matched_25pct", "M7_25pct (25% Matched Aux)")),
                (0.18, ("M8_25pct", "budget_matched_25pct", "M8_25pct (25% Matched Aux)")),
            ]:
                r = amap.get((rtag, mode, cond))
                if r is not None:
                    ax.errorbar(
                        3.2 + offset,
                        float(r[f"{metric}_mean_pct"]),
                        yerr=float(r[f"{metric}_std_pp"]),
                        fmt="D",
                        color=COND_COLORS[cond],
                        capsize=4,
                        markersize=7,
                        label=(lbl if cond != "M2" else None),
                    )

            ax.set_xticks([0, 1, 2, 3.2])
            ax.set_xticklabels([x[1] for x in reg_x] + ["25% DS\n(25% Budget-\nMatched Aux)"], fontsize=8.5)
            ax.set_ylabel(f"{mlbl} — Mean ± Seed SD")
            ax.set_title(f"{'Fine-Tuned' if mode == 'finetuned' else 'Frozen Probe'}: {mlbl} Across Supervision Regimes")
            ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    fig.suptitle(
        "Stage 11 Downstream Supervision Scaling: Full-Corpus Aux vs. Annotation-Budget-Matched 25%",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_supervision_scaling")


def plot_fig8_frozen_and_probes(
    agg_rows: Sequence[Dict[str, object]],
    probe_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 8: Frozen encoder edge/directionality/FPR metrics and independent Layer-6 Linear Probes A/B/C."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5))

    frz = {str(r["condition"]): r for r in agg_rows if r["regime_tag"] == "full_100pct" and r["mode"] == "frozen"}
    frz_25 = {str(r["condition"]): r for r in agg_rows if r["regime_tag"] == "budget_matched_25pct" and r["mode"] == "frozen"}

    # Panel A: Independent Layer-6 Linear Probes A, B, C (3-seed mean ± SD)
    p_conds = ["M0", "M2", "M8", "M7", "M8_25pct", "M7_25pct"]
    probes = [
        ("probe_A_participation_event_mean", "ap_pct", "Probe A\n(Partic. AP)"),
        ("probe_B_participant_matched_edge", "ap_pct", "Probe B\n(PM-Edge AP)"),
        ("probe_C_reverse_direction", "f1_tuned_pct", "Probe C\n(Dir. Rank Acc)"),
    ]
    xp = np.arange(len(probes))
    bw = 0.13
    for ci, cond in enumerate(p_conds):
        ms, sds = [], []
        for pf, col, _ in probes:
            vals = [float(r[col]) for r in probe_rows if str(r["condition"]) == cond and str(r["probe_family"]) == pf]
            ms.append(float(np.mean(vals)) if vals else 0.0)
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        axes[0].bar(
            xp + (ci - 2.5) * bw, ms, bw, yerr=sds, capsize=2,
            color=COND_COLORS[cond], edgecolor="#222", lw=0.5, label=cond,
        )
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels([p[2] for p in probes])
    axes[0].set_ylabel("Score (%) — Mean ± Seed SD")
    axes[0].set_title("A. Independent Layer-6 Linear Probes")
    axes[0].legend(loc="lower right", frameon=True, ncol=2, fontsize=7.5)

    # Panel B: Frozen relational_h128 Participant-Matched AP & DirAcc (100% M2/M8/M7)
    c_list = ["M2", "M8", "M7"]
    xb = np.arange(len(c_list))
    w = 0.34
    pm_m = [float(frz[c]["participant_matched_ap_mean_pct"]) for c in c_list]
    pm_s = [float(frz[c]["participant_matched_ap_std_pp"]) for c in c_list]
    dr_m = [float(frz[c]["dir_rank_acc_mean_pct"]) for c in c_list]
    dr_s = [float(frz[c]["dir_rank_acc_std_pp"]) for c in c_list]
    axes[1].bar(xb - w / 2, pm_m, w, yerr=pm_s, capsize=3, color="#2c5f8a", edgecolor="#222", lw=0.6, label="Frozen PM-Edge AP (%)")
    axes[1].bar(xb + w / 2, dr_m, w, yerr=dr_s, capsize=3, color="#c0392b", edgecolor="#222", lw=0.6, label="Frozen Dir. Rank Acc (%)")
    for i in range(len(c_list)):
        axes[1].text(i - w / 2, pm_m[i] + pm_s[i] + 0.5, f"{pm_m[i]:.1f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(i + w / 2, dr_m[i] + dr_s[i] + 0.5, f"{dr_m[i]:.1f}", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(c_list)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("B. Frozen Probe: Edge AP & Directionality")
    axes[1].legend(loc="lower right", frameon=True, fontsize=8)

    # Panel C: Negative FPR by Causal-Participant Group (Frozen 100%)
    groups = [("group0_fpr", "Group 0\n(Neither)"), ("group1_fpr", "Group 1\n(One)"), ("group2_fpr", "Group 2\n(Both)"), ("reverse_fpr", "Reverse\nNeg")]
    xc = np.arange(len(groups))
    bw3 = 0.24
    for ci, c in enumerate(c_list):
        gm = [float(frz[c][f"{gk}_mean_pct"]) for gk, _ in groups]
        gs = [float(frz[c][f"{gk}_std_pp"]) for gk, _ in groups]
        axes[2].bar(xc + (ci - 1) * bw3, gm, bw3, yerr=gs, capsize=3, color=COND_COLORS[c], edgecolor="#222", lw=0.6, label=c)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([g[1] for g in groups])
    axes[2].set_ylabel("False Positive Rate (%)")
    axes[2].set_title("C. Frozen Negative FPR by Group")
    axes[2].legend(loc="upper left", frameon=True)

    fig.suptitle(
        "Stage 11 Frozen Encoder Readouts and Independent Layer-6 Diagnostic Probes (internal_dev)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig8_frozen_and_probes")


def generate_all_stage11_figures(
    pair_audit: Dict[str, object],
    train_history_rows: Sequence[Dict[str, object]],
    grad_rows: Sequence[Dict[str, object]],
    div_rows: Sequence[Dict[str, object]],
    downstream_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    hist_agg_rows: Sequence[Dict[str, object]],
    paired_rows: Sequence[Dict[str, object]],
    bootstrap_rows: Sequence[Dict[str, object]],
    probe_rows: Sequence[Dict[str, object]],
    figures_dir: Path,
    frozen_lambda: float = 0.5,
) -> Dict[str, Dict[str, str]]:
    """Generate all 8 required Stage 11 publication figures (PNG + PDF)."""
    gens = [
        ("fig1_joint_architecture_flow", lambda: plot_fig1_joint_architecture_flow(figures_dir, frozen_lambda)),
        ("fig2_pair_composition_and_control", lambda: plot_fig2_pair_composition_and_control(pair_audit, figures_dir)),
        ("fig3_training_loss_curves", lambda: plot_fig3_training_loss_curves(train_history_rows, figures_dir)),
        ("fig4_gradient_norms_and_divergence", lambda: plot_fig4_gradient_norms_and_divergence(grad_rows, div_rows, figures_dir)),
        ("fig5_multiseed_downstream_f1_ap", lambda: plot_fig5_multiseed_downstream_f1_ap(downstream_rows, agg_rows, hist_agg_rows, figures_dir)),
        ("fig6_paired_effects_ci", lambda: plot_fig6_paired_effects_ci(bootstrap_rows, paired_rows, figures_dir)),
        ("fig7_supervision_scaling", lambda: plot_fig7_supervision_scaling(agg_rows, figures_dir)),
        ("fig8_frozen_and_probes", lambda: plot_fig8_frozen_and_probes(agg_rows, probe_rows, figures_dir)),
    ]
    out: Dict[str, Dict[str, str]] = {}
    for name, fn in gens:
        png_p, pdf_p = fn()
        out[name] = {"png": str(png_p), "pdf": str(pdf_p)}
    return out
