"""Publication-quality matplotlib figure generation (PNG + PDF) for Stage 7 audit & representation analysis."""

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
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def plot_fig1_parameter_changes(param_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 1: Layer-wise relative L2 parameter changes after intermediate MLM & downstream fine-tuning."""
    layers = ["embeddings", "layer_0", "layer_1", "layer_2", "layer_3", "layer_4", "layer_5"]
    layer_labels = ["Emb", "L0", "L1", "L2", "L3", "L4", "L5"]
    x = np.arange(len(layers))

    lookup = {
        (r["comparison_family"], r["model_a"], r["model_b"], r["group_name"]): float(r["rel_l2_diff"]) * 100.0
        for r in param_rows
        if r["group_type"] == "layer"
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=False)

    # Left: Intermediate MLM parameter movement vs M0 + pairwise M3 vs M2/M4
    ax = axes[0]
    for m in ("M1", "M2", "M3", "M4"):
        vals = [lookup[("pre_ft_vs_m0", m, "M0", l)] for l in layers]
        ax.plot(x, vals, marker="o", lw=2.0, label=f"{m} vs M0", color=COND_COLORS[m])
    for ca, cb, ls, col in [("M3", "M2", "--", "#8c564b"), ("M3", "M4", ":", "#9467bd")]:
        vals = [lookup[("pre_ft_pairwise", ca, cb, l)] for l in layers]
        ax.plot(x, vals, marker="s", lw=1.8, linestyle=ls, label=f"{ca} vs {cb}", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(layer_labels)
    ax.set_ylabel("Relative L2 Parameter Change (%)")
    ax.set_title("A. After Intermediate MLM (500 Updates)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=2, frameon=True)

    # Right: Downstream fine-tuning drift from own init (FT_Mi vs Mi) vs pairwise FT M3 vs M2/M4
    ax = axes[1]
    for m in ("M0", "M1", "M2", "M3", "M4"):
        vals = [lookup[("ft_drift_from_init", f"FT_{m}", m, l)] for l in layers]
        ax.plot(x, vals, marker="o", lw=2.0, label=f"FT_{m} vs {m}", color=COND_COLORS[m])
    for ca, cb, ls, col in [("FT_M3", "FT_M2", "--", "#8c564b"), ("FT_M3", "FT_M4", ":", "#9467bd")]:
        vals = [lookup[("post_ft_pairwise", ca, cb, l)] for l in layers]
        ax.plot(x, vals, marker="s", lw=1.8, linestyle=ls, label=f"{ca} vs {cb}", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(layer_labels)
    ax.set_ylabel("Relative L2 Parameter Change (%)")
    ax.set_title("B. Downstream Fine-Tuning Drift & Post-FT Distance")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=2, frameon=True)

    fig.suptitle("Layer-Wise Encoder Parameter Changes (Excluding Unused Pooler & MLP Head)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_parameter_changes")


def plot_fig2_representation_similarity(repr_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 2: Layer-wise representation similarity (Cosine & Linear CKA) across M0-M4 before FT."""
    layers = [0, 1, 2, 3, 4, 5, 6]
    layer_labels = ["L0(Emb)", "L1", "L2", "L3", "L4", "L5", "L6"]
    x = np.arange(len(layers))

    lookup = {
        (r["comparison_family"], r["model_a"], r["model_b"], int(r["layer"])): r
        for r in repr_rows
        if r["split"] == "internal_dev" and r["group"] == "all_event_trigger"
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    series = [
        ("pre_ft_vs_m0", "M1", "M0", "M1 vs M0", COND_COLORS["M1"], "-"),
        ("pre_ft_vs_m0", "M2", "M0", "M2 vs M0", COND_COLORS["M2"], "-"),
        ("pre_ft_vs_m0", "M3", "M0", "M3 vs M0", COND_COLORS["M3"], "-"),
        ("pre_ft_vs_m0", "M4", "M0", "M4 vs M0", COND_COLORS["M4"], "-"),
        ("pre_ft_pairwise", "M3", "M2", "M3 vs M2", "#8c564b", "--"),
        ("pre_ft_pairwise", "M3", "M4", "M3 vs M4", "#9467bd", ":"),
        ("pre_ft_pairwise", "M2", "M4", "M2 vs M4", "#17becf", "-."),
    ]

    for ax, metric, ylabel, title in [
        (axes[0], "cosine_mean", "Mean Paired Cosine Similarity", "A. Paired Cosine Similarity (All Event Triggers)"),
        (axes[1], "linear_cka", "Linear CKA", "B. Linear CKA (All Event Triggers)"),
    ]:
        for fam, ma, mb, lbl, col, ls in series:
            vals = [float(lookup[(fam, ma, mb, l)][metric]) for l in layers]
            ax.plot(x, vals, marker="o", lw=1.9, linestyle=ls, color=col, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(layer_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, ncol=2, frameon=True)

    fig.suptitle("Pre-Fine-Tuning Contextual Representation Similarity Across Layers (internal_dev, 322 Windows)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_representation_similarity")


def plot_fig3_causal_vs_other_repr_diff(repr_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 3: Representation differences (Relative L2 & 1 - Cosine) for causal vs other event vs non-event tokens."""
    groups = ["true_causal_trigger", "other_event_trigger", "non_event_token"]
    g_labels = ["True Causal\nTriggers", "Other Event\nTriggers", "Non-Event\nTokens"]
    g_colors = ["#d62728", "#2ca02c", "#7f7f7f"]

    lookup = {
        (r["comparison_family"], r["model_a"], r["model_b"], r["group"]): r
        for r in repr_rows
        if r["split"] == "internal_dev" and int(r["layer"]) == 6
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: Movement from M0 at final layer (L6) across M1-M4
    ax = axes[0]
    models = ["M1", "M2", "M3", "M4"]
    x = np.arange(len(models))
    w = 0.25
    for gi, (grp, glbl, gcol) in enumerate(zip(groups, g_labels, g_colors)):
        vals = [float(lookup[("pre_ft_vs_m0", m, "M0", grp)]["rel_l2_mean"]) * 100.0 for m in models]
        bars = ax.bar(x + (gi - 1) * w, vals, width=w, label=glbl.replace("\n", " "), color=gcol, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 19.5)
    ax.set_ylabel("Mean Relative L2 Distance vs M0 (%)")
    ax.set_title("A. Shift from M0 by Token Category (Layer 6)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=3, loc="upper center", frameon=True)

    # Right: Pairwise distance (M3 vs M2, M3 vs M4, M2 vs M4) at Layer 6 by token category
    ax = axes[1]
    pairs = [("M3", "M2"), ("M3", "M4"), ("M2", "M4")]
    xp = np.arange(len(pairs))
    for gi, (grp, glbl, gcol) in enumerate(zip(groups, g_labels, g_colors)):
        vals = [float(lookup[("pre_ft_pairwise", ca, cb, grp)]["rel_l2_mean"]) * 100.0 for ca, cb in pairs]
        bars = ax.bar(xp + (gi - 1) * w, vals, width=w, label=glbl.replace("\n", " "), color=gcol, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{a} vs {b}" for a, b in pairs])
    ax.set_ylim(0, 5.1)
    ax.set_ylabel("Mean Relative L2 Distance (%)")
    ax.set_title("B. Pairwise Policy Divergence by Token Category (Layer 6)")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=3, loc="upper center", frameon=True)

    fig.suptitle("Does M3 Selectively Shift Causal Trigger Representations? (Pre-Fine-Tuning, internal_dev)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_causal_vs_other_repr_diff")


def plot_fig4_pre_vs_post_finetuning_repr(repr_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 4: Representation differences before vs after downstream fine-tuning across layers."""
    layers = [0, 1, 2, 3, 4, 5, 6]
    layer_labels = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]
    x = np.arange(len(layers))

    lookup = {
        (r["comparison_family"], r["model_a"], r["model_b"], int(r["layer"])): r
        for r in repr_rows
        if r["split"] == "internal_dev" and r["group"] == "true_causal_trigger"
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Left: Pairwise M3 vs M2 and M3 vs M4 BEFORE vs AFTER fine-tuning (Relative L2)
    ax = axes[0]
    for fam, ca, cb, lbl, col, ls in [
        ("pre_ft_pairwise", "M3", "M2", "Pre-FT: M3 vs M2", "#d62728", "--"),
        ("post_ft_pairwise", "FT_M3", "FT_M2", "Post-FT: FT_M3 vs FT_M2", "#d62728", "-"),
        ("pre_ft_pairwise", "M3", "M4", "Pre-FT: M3 vs M4", "#1f77b4", "--"),
        ("post_ft_pairwise", "FT_M3", "FT_M4", "Post-FT: FT_M3 vs FT_M4", "#1f77b4", "-"),
        ("pre_ft_pairwise", "M2", "M4", "Pre-FT: M2 vs M4", "#2ca02c", "--"),
        ("post_ft_pairwise", "FT_M2", "FT_M4", "Post-FT: FT_M2 vs FT_M4", "#2ca02c", "-"),
    ]:
        vals = [float(lookup[(fam, ca, cb, l)]["rel_l2_mean"]) * 100.0 for l in layers]
        ax.plot(x, vals, marker="o", lw=1.9, linestyle=ls, color=col, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(layer_labels)
    ax.set_ylabel("Mean Relative L2 Distance (%)")
    ax.set_title("A. Inter-Model Distance Before vs. After Fine-Tuning")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, frameon=True)

    # Right: Fine-tuning representation drift (FT_Mi vs PreFT_Mi) vs MLM shift (Mi vs M0)
    ax = axes[1]
    for m in ("M0", "M1", "M2", "M3", "M4"):
        vals = [float(lookup[("ft_drift_from_init", f"FT_{m}", m, l)]["rel_l2_mean"]) * 100.0 for l in layers]
        ax.plot(x, vals, marker="o", lw=2.0, color=COND_COLORS[m], label=f"FT drift: FT_{m} vs {m}")
    mlm_m3 = [float(lookup[("pre_ft_vs_m0", "M3", "M0", l)]["rel_l2_mean"]) * 100.0 for l in layers]
    ax.plot(x, mlm_m3, marker="^", lw=2.0, linestyle=":", color="black", label="MLM shift: M3 vs M0")
    ax.set_xticks(x)
    ax.set_xticklabels(layer_labels)
    ax.set_ylabel("Mean Relative L2 Distance (%)")
    ax.set_title("B. Supervised Fine-Tuning Drift vs. MLM Shift")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, frameon=True)

    fig.suptitle("True Causal Trigger Representations Before vs. After Fine-Tuning (internal_dev)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_pre_vs_post_finetuning_repr")


def plot_fig5_diagnostic_probes(probe_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 5: Causal participation (Probe A/C, layers 1-6) vs causal edge (Probe B/C) across M0-M4."""
    conds = ["M0", "M1", "M2", "M3", "M4"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    # Left: Layer-wise Event-Level Causal Participation Probe AP (Layers 1..6)
    ax = axes[0]
    layers = [1, 2, 3, 4, 5, 6]
    part_lookup = {
        (r["condition"], int(r["layer"])): float(r["ap"]) * 100.0
        for r in probe_rows
        if r["probe_family"] == "probe_A_participation_event_mean"
    }
    for c in conds:
        vals = [part_lookup[(c, l)] for l in layers]
        ax.plot(layers, vals, marker="o", lw=2.0, color=COND_COLORS[c], label=c)
    ax.set_xticks(layers)
    ax.set_xticklabels([f"Layer {l}" for l in layers])
    ax.set_ylabel("Event-Level Average Precision (%)")
    ax.set_title("A. Probe A/C: Causal Participation Across Layers")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, ncol=3, frameon=True)

    # Right: Final-layer (L6) comparison across Participation AP, Participant-Matched Edge AP (Linear & MLP), Reverse Dir Acc
    ax = axes[1]
    families = [
        ("probe_A_participation_event_mean", "ap", "Participation\n(Lin AP)"),
        ("probe_B_edge_linear_participant_matched", "ap", "Matched Edge\n(Lin AP)"),
        ("probe_B_stage6_frozen_mlp_participant_matched", "ap", "Matched Edge\n(MLP AP)"),
        ("probe_B_edge_linear_reverse_direction", "dir_rank_acc", "Rev-Dir\n(Lin Acc)"),
        ("probe_B_stage6_frozen_mlp_reverse_direction", "dir_rank_acc", "Rev-Dir\n(MLP Acc)"),
    ]
    fam_lookup = {
        (r["probe_family"], r["condition"]): r
        for r in probe_rows
        if int(r["layer"]) == 6
    }
    x = np.arange(len(families))
    w = 0.16
    for ci, c in enumerate(conds):
        vals = [float(fam_lookup[(fam, c)][metric]) * 100.0 for fam, metric, _ in families]
        ax.bar(x + (ci - 2) * w, vals, width=w, color=COND_COLORS[c], label=c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in families], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)")
    ax.set_title("B. Layer-6 Participation vs. Relational Edge Probes")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, ncol=5, frameon=True, loc="upper center")

    fig.suptitle("Diagnostic Probes on Frozen Pre-Fine-Tuning Representations (internal_dev)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_diagnostic_probes")


def plot_fig6_prediction_agreement(agreement_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Fig 6: Prediction logit correlation heatmap (Fine-tuned) & TP/FP turnover across M3 vs M2/M4."""
    conds = ["M0", "M1", "M2", "M3", "M4"]
    n = len(conds)

    def _build_mat(mode: str, metric: str) -> np.ndarray:
        mat = np.ones((n, n), dtype=np.float64)
        for r in agreement_rows:
            if r["mode"] != mode:
                continue
            i = conds.index(r["model_b"])
            j = conds.index(r["model_a"])
            mat[i, j] = float(r[metric])
            mat[j, i] = float(r[metric])
        return mat

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    # Left: Fine-tuned pairwise logit Pearson r matrix
    ax = axes[0]
    mat_r = _build_mat("finetuned", "pearson_r_logits_all")
    im = ax.imshow(mat_r, vmin=0.980, vmax=1.000, cmap="YlGnBu")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(conds)
    ax.set_yticklabels(conds)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{mat_r[i, j]:.4f}", ha="center", va="center", fontsize=8.5,
                    color="white" if mat_r[i, j] > 0.992 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r (Event Logits)")
    ax.set_title("A. Fine-Tuned Event-Pair Logit Correlation")

    # Right: Positive-prediction Jaccard (matched top-K) & TP turnover (Frozen vs Fine-tuned)
    ax = axes[1]
    key_pairs = [("M3", "M2"), ("M3", "M4"), ("M2", "M4"), ("M2", "M1"), ("M1", "M0")]
    ag_map = {(r["mode"], r["model_b"], r["model_a"]): r for r in agreement_rows}
    xp = np.arange(len(key_pairs))
    w = 0.34
    fr_j = [float(ag_map[("frozen", b, a)]["pos_pred_jaccard_matched_topk"]) * 100.0 for b, a in key_pairs]
    ft_j = [float(ag_map[("finetuned", b, a)]["pos_pred_jaccard_matched_topk"]) * 100.0 for b, a in key_pairs]
    b1 = ax.bar(xp - w / 2, fr_j, width=w, label="Frozen (Matched Top-K)", color="#4c72b0")
    b2 = ax.bar(xp + w / 2, ft_j, width=w, label="Fine-Tuned (Matched Top-K)", color="#dd8452")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xp)
    ax.set_xticklabels([f"{b} vs {a}" for b, a in key_pairs])
    ax.set_ylim(0, 114)
    ax.set_ylabel("Predicted Positive Set Jaccard (%)")
    ax.set_title("B. Predicted Positive Overlap at Matched Top-K")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, ncol=2, loc="upper center", frameon=True)

    fig.suptitle("Stage 6 Prediction Agreement Across Conditions (internal_dev, 171,998 Candidate Event Pairs)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_prediction_agreement")


def plot_fig7_masking_exposure_concentration(exposure_audit: Dict, out_dir: Path) -> Dict[str, str]:
    """Fig 7: Causal target exposure frequency histogram & saturation across 15,980 Stage 5 exposures."""
    details = exposure_audit["exposure_concentration_details"]
    rows_by_m = {r["method"]: r for r in exposure_audit["exposure_concentration_rows"]}

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    # Left: Distribution of selection count (0, 1, 2, 3, 4, 5, 6) per unique causal subword position
    ax = axes[0]
    counts = [0, 1, 2, 3, 4, 5, 6]
    x = np.arange(len(counts))
    w = 0.20
    for mi, m in enumerate(("M1", "M2", "M3", "M4")):
        hist = details[m]["causal_pos_selection_count_histogram"]
        tot = max(1, sum(hist.values()))
        pcts = [100.0 * hist.get(str(k), 0) / tot for k in counts]
        ax.bar(x + (mi - 1.5) * w, pcts, width=w, label=m, color=COND_COLORS[m], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in counts])
    ax.set_xlabel("Times Selected Across 500 MLM Updates (~5.35 Corpus Passes)")
    ax.set_ylabel("Share of Unique Causal Trigger Positions (%)")
    ax.set_title("A. Causal Trigger Position Selection Frequency")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True)

    # Right: Coverage vs 100%-every-exposure saturation + selection rate by causal degree
    ax = axes[1]
    cats = [
        ("unique_causal_pos_coverage_pct", "Ever\nSelected"),
        ("causal_pos_selected_every_exposure_pct", "Selected\n100% Exp."),
        ("sel_rate_deg_1", "Deg=1\nRate"),
        ("sel_rate_deg_3_4", "Deg=3-4\nRate"),
        ("sel_rate_deg_5_plus", "Deg>=5\nRate"),
    ]
    xc = np.arange(len(cats))
    for mi, m in enumerate(("M1", "M2", "M3", "M4")):
        r = rows_by_m[m]
        vals = [
            float(r[k]) if k.endswith("_pct") else float(r[k]) * 100.0
            for k, _ in cats
        ]
        ax.bar(xc + (mi - 1.5) * w, vals, width=w, label=m, color=COND_COLORS[m], alpha=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in cats], fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. Coverage, 100%-Saturation & Degree Selection Rate")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.legend(fontsize=8.5, frameon=True)

    fig.suptitle("Stage 5 MLM Causal Target Exposure Concentration (Reconstructed & SHA-256 Verified)", fontsize=11, y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_masking_exposure_concentration")
