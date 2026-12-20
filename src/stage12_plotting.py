"""Stage 12 publication-quality figures (PNG + PDF) for EventStoryLine cross-corpus transfer."""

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
    "M2-S11": "#2ca02c",
    "M7": "#1f77b4",
    "M8": "#ff7f0e",
    "M2-S9B": "#52b788",
    "M3": "#d62728",
    "M4": "#e07a5f",
    "M5": "#9467bd",
    "M6": "#b5838d",
}
SEED_MARKERS = {42: "o", 137: "s", 2026: "^"}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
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


def plot_fig1_transfer_architecture(out_dir: Path) -> Tuple[Path, Path]:
    """Fig 1: Cross-corpus transfer experimental architecture (MAVEN-ERE encoders -> ESL v0.9 5-fold CV)."""
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#222", lw=1.3, fs=8.8, bold=False):
        r = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight=("bold" if bold else "normal"))

    def arrow(x1, y1, x2, y2, color="#222"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops={"arrowstyle": "->", "color": color, "lw": 1.6})

    # Left: Locked source encoders
    box(0.2, 2.9, 2.5, 1.7, "Primary Encoders (Stage 11)\nM0 (Base), M2-S11 (MLM)\nM7 (MLM + True Rel Aux)\nM8 (MLM + Rewired Aux)\n(Aux head discarded; 3 seeds)", "#e8f1fa", ec="#1f77b4", lw=1.5, bold=True)
    box(0.2, 0.7, 2.5, 1.7, "Secondary Encoders (Stage 9B)\nM2-S9B (Generic Event)\nM3 (Causal Partic.) / M4 (Shuf.)\nM5 (Causal Pair) / M6 (Shuf.)\n(500-update locked; 3 seeds)", "#f3ecfa", ec="#9467bd", lw=1.3)

    # Middle-left: ESL adapter
    box(3.3, 1.65, 2.4, 2.0, "EventStoryLine v0.9 Adapter\n22 News Topics (258 Docs)\n5,334 Mentions (30 discont.)\nL=512 Non-Overlapping\n96.18% Causal Coverage\n0 Exact / Near-Dup Overlap", "#e9f5e9", bold=True)
    arrow(2.78, 3.6, 3.24, 3.0)
    arrow(2.78, 1.6, 3.24, 2.2)

    # Middle-right: 5-fold topic-disjoint CV
    box(6.3, 2.9, 2.6, 1.7, "Regime A: Frozen Encoder\n(Primary Transfer Test)\nExact subword pooling\nFresh relational_h128 MLP\nSymmetric 0.5*(f(A,B)+f(B,A))", "#fff2cc", ec="#b7791f", lw=1.5, bold=True)
    box(6.3, 0.7, 2.6, 1.7, "Regime B: End-to-End FT\nFull encoder + fresh MLP\n5-Fold Topic-Disjoint CV\n(16 Train / 2 Dev [37,41] /\n4 Unseen Test Topics/Fold)", "#fce5cd", ec="#c05621", lw=1.3)
    arrow(5.78, 3.0, 6.24, 3.6)
    arrow(5.78, 2.3, 6.24, 1.6)

    # Right: Statistical evaluation
    box(9.5, 1.35, 2.85, 2.6, "Out-of-Fold Evaluation\n20 Unseen Test Topics\nPooled Micro E2E & Cand F1/AP\nIntra- vs Cross-Sentence\nTopic-Level Paired Bootstrap\n(2,000 resamples + Holm)\n+ Independent ESL Probes A/B/C", "#f4cccc", ec="#9b2c2c", lw=1.5, bold=True)
    arrow(8.98, 3.6, 9.44, 3.0)
    arrow(8.98, 1.6, 9.44, 2.2)

    ax.text(6.3, 0.12, "Zero retraining on ESL MLM/aux | Dev topics (37, 41) solely for early stopping & thresholds | MAVEN-ERE held_out_eval untouched", ha="center", fontsize=8.4, color="#333", style="italic")
    ax.set_title("Stage 12: Cross-Corpus Transfer Evaluation Architecture (MAVEN-ERE Encoders → EventStoryLine v0.9)", fontsize=11.5, fontweight="bold", pad=8)
    return _save_fig(fig, out_dir, "fig1_transfer_architecture")


def plot_fig2_esl_dataset_and_coverage(
    dataset_audit: Dict[str, object],
    split_manifest: Dict[str, object],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 2: ESL v0.9 topic distribution, fold balance, relation types, and L=512 candidate coverage."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))

    pa = dataset_audit["parse_audit"]
    wa = dataset_audit["window_audit"]

    # Panel A: 5-Fold test gold counts (reachable vs unreachable) + Dev
    fold_labels = [f"Fold {f['fold']}\n(T:{','.join(f['test_topics'])})" for f in split_manifest["folds"]]
    reach = [int(f["test_gold_reachable"]) for f in split_manifest["folds"]]
    unreach = [int(f["test_gold_unreachable"]) for f in split_manifest["folds"]]
    x = np.arange(len(fold_labels))
    axes[0].bar(x, reach, 0.58, color="#1f77b4", edgecolor="#222", lw=0.6, label="Reachable (in-window)")
    axes[0].bar(x, unreach, 0.58, bottom=reach, color="#d62728", edgecolor="#222", lw=0.6, label="Unreachable (cross-win FN)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(fold_labels, fontsize=7.6)
    axes[0].set_ylabel("Gold Causal Mention Pairs")
    axes[0].set_title("A. 5-Fold Topic-Disjoint Test Balance")
    axes[0].legend(loc="upper right", frameon=True, fontsize=7.8)

    # Panel B: Causal pair breakdown by sentence scope & relType
    cats = ["Intra-\nSentence", "Cross-\nSentence", "PRECOND.\n(m1→m2)", "FALLING\n(m2→m1)"]
    vals = [
        int(pa["extended_intra_sentence_pairs"]),
        int(pa["extended_cross_sentence_pairs"]),
        int(pa["extended_reltype_counts"].get("PRECONDITION", 0)),
        int(pa["extended_reltype_counts"].get("FALLING_ACTION", 0)),
    ]
    cols = ["#2ca02c", "#ff7f0e", "#1f77b4", "#9467bd"]
    xb = np.arange(len(cats))
    bars = axes[1].bar(xb, vals, 0.56, color=cols, edgecolor="#222", lw=0.7)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 60, f"{v:,}", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, max(vals) * 1.16)
    axes[1].set_ylabel("Extended Causal Pairs (ESL v0.9)")
    axes[1].set_title(f"B. ESL v0.9 Pair Structure (Total={pa['extended_total_causal_pairs']:,})")

    # Panel C: L=512 non-overlapping coverage ceilings
    cov_lbls = ["Mentions\n(5,334)", "Intra-Sent\nPairs (1,770)", "All Causal\nPairs (5,625)", "Cross-Sent\nPairs (3,855)"]
    cov_vals = [
        float(wa["mention_coverage_pct"]),
        float(wa["intra_coverage_ceiling_pct"]),
        float(wa["causal_pair_coverage_ceiling_pct"]),
        float(wa["cross_coverage_ceiling_pct"]),
    ]
    xc = np.arange(len(cov_lbls))
    bars_c = axes[2].bar(xc, cov_vals, 0.56, color=["#2ca02c", "#1f77b4", "#4c72b0", "#ff7f0e"], edgecolor="#222", lw=0.7)
    for b, v in zip(bars_c, cov_vals):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(cov_lbls, fontsize=8.2)
    axes[2].set_ylim(85, 103.5)
    axes[2].set_ylabel("Coverage / Achievable Recall Ceiling (%)")
    axes[2].set_title(f"C. L=512 Window Coverage (Pos Rate={wa['in_window_positive_rate_pct']:.2f}%)")

    fig.suptitle("EventStoryLine v0.9 Dataset Composition, Topic Split Balance, and L=512 Coverage Audit", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_esl_dataset_and_coverage")


def plot_fig3_frozen_vs_finetuned_f1_ap(
    seed_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    cond_order: Sequence[str],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 3: Pooled OOF End-to-End F1 and AP across all conditions (Frozen primary vs Fine-Tuned)."""
    _apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2))
    amap = {(str(r["mode"]), str(r["condition"])): r for r in agg_rows}
    conds = [c for c in cond_order if ("frozen", c) in amap]
    xs = np.arange(len(conds))
    split_idx = sum(1 for c in conds if c in ("M0", "M2-S11", "M8", "M7"))

    for ri, mode in enumerate(["frozen", "finetuned"]):
        for ci, (metric, mlbl) in enumerate([("e2e_f1", "Pooled OOF E2E F1 (%)"), ("e2e_ap", "Pooled OOF E2E AP (%)")]):
            ax = axes[ri, ci]
            means = [float(amap[(mode, c)][f"{metric}_mean_pct"]) for c in conds]
            stds = [float(amap[(mode, c)][f"{metric}_std_pp"]) for c in conds]
            colors = [COND_COLORS.get(c, "#888") for c in conds]
            bars = ax.bar(xs, means, yerr=stds, capsize=3.5, color=colors, alpha=0.84, edgecolor="#222", lw=0.7, zorder=2)

            jitter = {42: -0.15, 137: 0.0, 2026: 0.15}
            for s in (42, 137, 2026):
                sx, sy = [], []
                for idx, c in enumerate(conds):
                    matches = [r for r in seed_rows if str(r["mode"]) == mode and str(r["condition"]) == c and int(r["seed"]) == s]
                    if matches:
                        sx.append(idx + jitter[s])
                        sy.append(float(matches[0][metric]) * 100.0)
                ax.scatter(
                    sx, sy, marker=SEED_MARKERS[s], s=28, facecolor="white", edgecolor="#111", lw=0.8,
                    label=(f"Seed {s}" if ri == 0 and ci == 0 else None), zorder=4,
                )

            if 0 < split_idx < len(conds):
                ax.axvline(split_idx - 0.5, color="#444", ls=":", lw=1.1)
            for rect, m, sd in zip(bars, means, stds):
                ax.text(rect.get_x() + rect.get_width() / 2.0, m + sd + 0.22, f"{m:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
            lo = max(0.0, min(means) - 3.5)
            hi = min(100.0, max(means) + 3.5)
            ax.set_ylim(lo, hi)
            ax.set_xticks(xs)
            ax.set_xticklabels(conds, rotation=18, ha="right", fontsize=8.3)
            ax.set_ylabel(f"{mlbl} (Mean ± Seed SD)")
            title_tag = "Frozen Encoder (Primary Transfer)" if mode == "frozen" else "End-to-End Fine-Tuned"
            ax.set_title(f"{title_tag} — {mlbl}")
            if ri == 0 and ci == 0:
                ax.legend(loc="lower right", frameon=True, ncol=3, fontsize=7.8)

    fig.suptitle("EventStoryLine v0.9 Cross-Corpus Transfer: Pooled Out-of-Fold E2E F1 & AP (20 Unseen Topics, 3 Seeds)", fontsize=11.8, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_frozen_vs_finetuned_f1_ap")


def plot_fig4_paired_effects_ci(
    topic_boot_rows: Sequence[Dict[str, object]],
    paired_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 4: Paired effects with 95% topic-level bootstrap CIs across Frozen & Fine-Tuned ESL."""
    _apply_style()
    b_map = {
        (str(r["mode"]), str(r["comparison"])): r
        for r in topic_boot_rows
        if str(r["seed"]) == "seed_avg" and str(r["cluster_level"]) == "topic_id"
    }
    p_map = {(str(r["mode"]), str(r["comparison"])): r for r in paired_rows}

    candidate_specs = [
        ("frozen", "M7 - M2-S11", "Frz: M7 − M2-S11 [Prim]"),
        ("frozen", "M7 - M8", "Frz: M7 − M8 [Prim]"),
        ("frozen", "M8 - M2-S11", "Frz: M8 − M2-S11 [Sec]"),
        ("frozen", "M7 - M0", "Frz: M7 − M0 [Sec]"),
        ("frozen", "M3 - M2-S9B", "Frz: M3 − M2-S9B [Mask]"),
        ("frozen", "M5 - M6", "Frz: M5 − M6 [Mask]"),
        ("finetuned", "M7 - M2-S11", "FT: M7 − M2-S11 [Sec]"),
        ("finetuned", "M7 - M8", "FT: M7 − M8 [Sec]"),
        ("finetuned", "M8 - M2-S11", "FT: M8 − M2-S11 [Sec]"),
        ("finetuned", "M3 - M2-S9B", "FT: M3 − M2-S9B [Mask]"),
        ("finetuned", "M5 - M6", "FT: M5 − M6 [Mask]"),
    ]
    specs = [s for s in candidate_specs if (s[0], s[1]) in b_map]
    fig, axes = plt.subplots(1, 2, figsize=(13.8, max(4.8, 0.55 * len(specs) + 1.4)), sharey=True)
    ys = np.arange(len(specs))[::-1]

    for ax, m, xlabel, title in [
        (axes[0], "f1", "Pooled OOF E2E F1 Difference (pp, 95% Topic-Boot CI)", "Paired ESL Effects: E2E F1"),
        (axes[1], "ap", "Pooled OOF E2E AP Difference (pp, 95% Topic-Boot CI)", "Paired ESL Effects: E2E AP"),
    ]:
        ax.axvline(0.0, color="#222", ls="--", lw=1.0)
        for y, (mode, comp, lbl) in zip(ys, specs):
            br = b_map[(mode, comp)]
            pr = p_map[(mode, comp)]
            diff = float(br[f"{m}_diff_pp"])
            lo = float(br[f"{m}_ci_low_pp"])
            hi = float(br[f"{m}_ci_high_pp"])
            col = "#1f77b4" if "[Prim]" in lbl else ("#9467bd" if "[Mask]" in lbl else "#666666")
            ax.errorbar(
                diff, y, xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="D", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=5.2, zorder=3,
            )
            svals = []
            for s in (42, 137, 2026):
                sv = float(pr[f"{m}_diff_seed{s}_pp"])
                svals.append(sv)
                ax.scatter(
                    sv, y + (0.16 if s == 42 else (0.0 if s == 137 else -0.16)),
                    marker=SEED_MARKERS[s], s=22, facecolor="white", edgecolor="#222", lw=0.7, zorder=4,
                )
            p_raw = float(br[f"{m}_p_value"])
            p_h = br.get(f"{m}_p_holm")
            ann = f"{diff:+.2f} (p={p_raw:.3f}" + (f", pH={float(p_h):.3f})" if p_h not in (None, "") else ")")
            ax.text(max(hi, max(svals)) + 0.18, y, ann, va="center", ha="left", fontsize=7.6)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin - 0.3, -2.0), xmax + 3.2)

    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([x[2] for x in specs], fontsize=8.3)
    fig.suptitle("Stage 12 Paired Contrasts on EventStoryLine v0.9 (2,000 Seed-Averaged Topic Resamples, 20 Topics)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_paired_effects_ci")


def plot_fig5_intra_vs_cross_sentence(
    agg_rows: Sequence[Dict[str, object]],
    probe_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 5: Intra-sentence vs Cross-sentence ESL E2E F1/AP and independent ESL Layer-6 Linear Probes A/B/C."""
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    amap = {(str(r["mode"]), str(r["condition"])): r for r in agg_rows}
    conds = [c for c in ["M0", "M2-S11", "M8", "M7", "M2-S9B", "M3", "M5"] if ("frozen", c) in amap]
    x = np.arange(len(conds))
    w = 0.36

    # Panel A: Frozen Intra vs Cross E2E F1
    f_in = [float(amap[("frozen", c)]["intra_e2e_f1_mean_pct"]) for c in conds]
    f_in_s = [float(amap[("frozen", c)]["intra_e2e_f1_std_pp"]) for c in conds]
    f_cr = [float(amap[("frozen", c)]["cross_e2e_f1_mean_pct"]) for c in conds]
    f_cr_s = [float(amap[("frozen", c)]["cross_e2e_f1_std_pp"]) for c in conds]
    axes[0].bar(x - w / 2, f_in, w, yerr=f_in_s, capsize=3, color="#2c5f8a", edgecolor="#222", lw=0.6, label="Intra-Sentence F1")
    axes[0].bar(x + w / 2, f_cr, w, yerr=f_cr_s, capsize=3, color="#e67e22", edgecolor="#222", lw=0.6, label="Cross-Sentence F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conds, rotation=20, ha="right", fontsize=8.2)
    axes[0].set_ylabel("Pooled OOF E2E F1 (%)")
    axes[0].set_title("A. Frozen Intra- vs. Cross-Sentence F1")
    axes[0].legend(loc="lower right", frameon=True)

    # Panel B: Fine-Tuned Intra vs Cross E2E F1
    ft_in = [float(amap[("finetuned", c)]["intra_e2e_f1_mean_pct"]) for c in conds]
    ft_in_s = [float(amap[("finetuned", c)]["intra_e2e_f1_std_pp"]) for c in conds]
    ft_cr = [float(amap[("finetuned", c)]["cross_e2e_f1_mean_pct"]) for c in conds]
    ft_cr_s = [float(amap[("finetuned", c)]["cross_e2e_f1_std_pp"]) for c in conds]
    axes[1].bar(x - w / 2, ft_in, w, yerr=ft_in_s, capsize=3, color="#2c5f8a", edgecolor="#222", lw=0.6, label="Intra-Sentence F1")
    axes[1].bar(x + w / 2, ft_cr, w, yerr=ft_cr_s, capsize=3, color="#e67e22", edgecolor="#222", lw=0.6, label="Cross-Sentence F1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conds, rotation=20, ha="right", fontsize=8.2)
    axes[1].set_ylabel("Pooled OOF E2E F1 (%)")
    axes[1].set_title("B. Fine-Tuned Intra- vs. Cross-Sentence F1")
    axes[1].legend(loc="lower right", frameon=True)

    # Panel C: Independent 5-fold OOF ESL Layer-6 Linear Probes A/B/C (Primary 4 conditions)
    p_conds = [c for c in ["M0", "M2-S11", "M8", "M7"] if any(str(r["condition"]) == c for r in probe_rows)]
    probes = [
        ("esl_probe_A_participation", "ap_pct", "Probe A\n(Partic. AP)"),
        ("esl_probe_B_participant_matched_edge", "ap_pct", "Probe B\n(PM-Edge AP)"),
        ("esl_probe_C_directional_rank", "f1_or_acc_pct", "Probe C\n(Dir. Rank Acc)"),
    ]
    xp = np.arange(len(probes))
    bw = 0.18
    for ci, c in enumerate(p_conds):
        ms, sds = [], []
        for pf, col, _ in probes:
            vs = [float(r[col]) for r in probe_rows if str(r["condition"]) == c and str(r["probe_family"]) == pf]
            ms.append(float(np.mean(vs)) if vs else 0.0)
            sds.append(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0)
        axes[2].bar(xp + (ci - 1.5) * bw, ms, bw, yerr=sds, capsize=2.5, color=COND_COLORS[c], edgecolor="#222", lw=0.6, label=c)
    axes[2].set_xticks(xp)
    axes[2].set_xticklabels([p[2] for p in probes])
    axes[2].set_ylabel("OOF Linear Probe Score (%)")
    axes[2].set_title("C. Independent ESL Layer-6 Probes (OOF)")
    axes[2].legend(loc="lower right", frameon=True, ncol=2, fontsize=7.6)

    fig.suptitle("EventStoryLine v0.9 Intra- vs. Cross-Sentence Transfer and Independent Directional Probes", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_intra_vs_cross_sentence")


def plot_fig6_fold_and_seed_variability(
    fold_rows: Sequence[Dict[str, object]],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 6: Per-fold and per-seed variability across the 5 topic-disjoint ESL folds (M0, M2-S11, M8, M7)."""
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.6), sharey=True)
    prim = ["M0", "M2-S11", "M8", "M7"]
    folds = [0, 1, 2, 3, 4]
    xs = np.arange(len(folds))
    offsets = {"M0": -0.24, "M2-S11": -0.08, "M8": 0.08, "M7": 0.24}

    for ax, mode, title in [
        (axes[0], "frozen", "A. Frozen Encoder: Per-Fold E2E F1 (3 Seeds)"),
        (axes[1], "finetuned", "B. End-to-End Fine-Tuned: Per-Fold E2E F1 (3 Seeds)"),
    ]:
        for c in prim:
            f_means, f_sds = [], []
            for fid in folds:
                vs = [float(r["test_e2e_f1"]) * 100.0 for r in fold_rows if str(r["mode"]) == mode and str(r["condition"]) == c and int(r["fold"]) == fid]
                f_means.append(float(np.mean(vs)) if vs else 0.0)
                f_sds.append(float(np.std(vs, ddof=1)) if len(vs) > 1 else 0.0)
                for r in fold_rows:
                    if str(r["mode"]) == mode and str(r["condition"]) == c and int(r["fold"]) == fid:
                        ax.scatter(
                            fid + offsets[c], float(r["test_e2e_f1"]) * 100.0,
                            marker=SEED_MARKERS[int(r["seed"])], s=22, color=COND_COLORS[c], alpha=0.55, zorder=2,
                        )
            ax.errorbar(
                xs + offsets[c], f_means, yerr=f_sds, fmt="o-", color=COND_COLORS[c],
                capsize=3, lw=1.7, markersize=5.5, label=c, zorder=3,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Fold {f}" for f in folds])
        ax.set_ylabel("Fold Test E2E F1 (%)")
        ax.set_title(title)
        ax.legend(loc="lower right", frameon=True, ncol=2)

    fig.suptitle("EventStoryLine v0.9 Fold-Level (Topic Shift) vs. Seed-Level Variability", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_fold_and_seed_variability")


def plot_fig7_maven_vs_esl_synthesis(
    s10_paired_map: Dict[str, float],
    s11_paired_map: Dict[str, float],
    s12_paired_map: Dict[str, float],
    out_dir: Path,
) -> Tuple[Path, Path]:
    """Fig 7: Paired effect-size synthesis across MAVEN-ERE (Stage 10 & 11) and ESL (Stage 12).

    Plots strictly relative paired deltas (in pp) within each dataset's own locked convention—never
    comparing raw absolute F1 scores across incompatible annotation schemas!
    """
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), sharey=False)

    # Panel A: Pure Causal Masking Effects (M3-M2, M3-M4, M5-M2, M5-M6)
    mask_keys = ["M3 - M2", "M3 - M4", "M5 - M2", "M5 - M6"]
    mask_labels = ["M3 − M2", "M3 − M4", "M5 − M2", "M5 − M6"]
    ym = np.arange(len(mask_keys))[::-1]
    h = 0.25
    v_s10_ft = [s10_paired_map.get(f"finetuned_{k}", 0.0) for k in mask_keys]
    v_s12_frz = [s12_paired_map.get(f"frozen_{k.replace('M2', 'M2-S9B')}", 0.0) for k in mask_keys]
    v_s12_ft = [s12_paired_map.get(f"finetuned_{k.replace('M2', 'M2-S9B')}", 0.0) for k in mask_keys]

    axes[0].axvline(0.0, color="#222", ls="--", lw=1.0)
    b0 = axes[0].barh(ym + h, v_s10_ft, h, color="#6c757d", edgecolor="#222", lw=0.6, label="MAVEN-ERE Held-Out FT (Stage 10, Directed)")
    b1 = axes[0].barh(ym, v_s12_frz, h, color="#9467bd", edgecolor="#222", lw=0.6, label="ESL v0.9 Transfer Frozen (Stage 12, Undir.)")
    b2 = axes[0].barh(ym - h, v_s12_ft, h, color="#c5b0d5", edgecolor="#222", lw=0.6, label="ESL v0.9 Transfer FT (Stage 12, Undir.)")
    for bars in (b0, b1, b2):
        for bar in bars:
            w = bar.get_width()
            ha = "left" if w >= 0 else "right"
            dx = 0.04 if w >= 0 else -0.04
            axes[0].text(w + dx, bar.get_y() + bar.get_height() / 2.0, f"{w:+.2f}", va="center", ha=ha, fontsize=7.4, color="#222")
    axes[0].set_yticks(ym)
    axes[0].set_yticklabels(mask_labels, fontsize=9.0, fontweight="bold")
    axes[0].set_xlabel("Paired E2E F1 Effect (pp, within each dataset's protocol)")
    axes[0].set_title("A. Pure Causal Masking (M3, M5) Across Benchmarks", pad=40)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True, ncol=2, fontsize=7.2)

    # Panel B: Explicit Relational Auxiliary Objective Effects (M7-M2, M7-M8, M8-M2)
    aux_keys = ["M7 - M2", "M7 - M8", "M8 - M2"]
    aux_labels = ["M7 − M2", "M7 − M8", "M8 − M2"]
    ya = np.arange(len(aux_keys))[::-1]
    h2 = 0.19
    v11_frz = [s11_paired_map.get(f"frozen_{k}", 0.0) for k in aux_keys]
    v11_ft = [s11_paired_map.get(f"finetuned_{k}", 0.0) for k in aux_keys]
    v12_frz = [s12_paired_map.get(f"frozen_{k.replace('M2', 'M2-S11')}", 0.0) for k in aux_keys]
    v12_ft = [s12_paired_map.get(f"finetuned_{k.replace('M2', 'M2-S11')}", 0.0) for k in aux_keys]

    axes[1].axvline(0.0, color="#222", ls="--", lw=1.0)
    c0 = axes[1].barh(ya + 1.5 * h2, v11_frz, h2, color="#1f77b4", edgecolor="#222", lw=0.6, label="MAVEN-ERE Dev Frozen (Stage 11, Directed)")
    c1 = axes[1].barh(ya + 0.5 * h2, v11_ft, h2, color="#aec7e8", edgecolor="#222", lw=0.6, label="MAVEN-ERE Dev FT (Stage 11, Directed)")
    c2 = axes[1].barh(ya - 0.5 * h2, v12_frz, h2, color="#ff7f0e", edgecolor="#222", lw=0.6, label="ESL v0.9 Transfer Frozen (Stage 12, Undir.)")
    c3 = axes[1].barh(ya - 1.5 * h2, v12_ft, h2, color="#ffbb78", edgecolor="#222", lw=0.6, label="ESL v0.9 Transfer FT (Stage 12, Undir.)")
    for bars in (c0, c1, c2, c3):
        for bar in bars:
            w = bar.get_width()
            ha = "left" if w >= 0 else "right"
            dx = 0.05 if w >= 0 else -0.05
            axes[1].text(w + dx, bar.get_y() + bar.get_height() / 2.0, f"{w:+.2f}", va="center", ha=ha, fontsize=7.4, color="#222")
    axes[1].set_yticks(ya)
    axes[1].set_yticklabels(aux_labels, fontsize=9.0, fontweight="bold")
    axes[1].set_xlabel("Paired E2E F1 Effect (pp, within each dataset's protocol)")
    axes[1].set_title("B. Explicit Relational Auxiliary Loss (M7, M8) Across Benchmarks", pad=40)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=True, ncol=2, fontsize=7.2)

    # Set clean per-panel x-limits with padding for text labels
    axes[0].set_xlim(-1.05, 1.65)
    axes[1].set_xlim(-1.55, 2.35)

    fig.suptitle("Project Synthesis (Stages 1–12): Within-Protocol Paired F1 Effects on MAVEN-ERE vs. EventStoryLine v0.9", fontsize=11.4, fontweight="bold", y=1.01)
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig7_maven_vs_esl_synthesis")


def generate_all_stage12_figures(
    dataset_audit: Dict[str, object],
    split_manifest: Dict[str, object],
    seed_rows: Sequence[Dict[str, object]],
    fold_rows: Sequence[Dict[str, object]],
    agg_rows: Sequence[Dict[str, object]],
    paired_rows: Sequence[Dict[str, object]],
    boot_rows: Sequence[Dict[str, object]],
    probe_rows: Sequence[Dict[str, object]],
    cond_order: Sequence[str],
    s10_paired_map: Dict[str, float],
    s11_paired_map: Dict[str, float],
    s12_paired_map: Dict[str, float],
    figures_dir: Path,
) -> Dict[str, Dict[str, str]]:
    gens = [
        ("fig1_transfer_architecture", lambda: plot_fig1_transfer_architecture(figures_dir)),
        ("fig2_esl_dataset_and_coverage", lambda: plot_fig2_esl_dataset_and_coverage(dataset_audit, split_manifest, figures_dir)),
        ("fig3_frozen_vs_finetuned_f1_ap", lambda: plot_fig3_frozen_vs_finetuned_f1_ap(seed_rows, agg_rows, cond_order, figures_dir)),
        ("fig4_paired_effects_ci", lambda: plot_fig4_paired_effects_ci(boot_rows, paired_rows, figures_dir)),
        ("fig5_intra_vs_cross_sentence", lambda: plot_fig5_intra_vs_cross_sentence(agg_rows, probe_rows, figures_dir)),
        ("fig6_fold_and_seed_variability", lambda: plot_fig6_fold_and_seed_variability(fold_rows, figures_dir)),
        ("fig7_maven_vs_esl_synthesis", lambda: plot_fig7_maven_vs_esl_synthesis(s10_paired_map, s11_paired_map, s12_paired_map, figures_dir)),
    ]
    out: Dict[str, Dict[str, str]] = {}
    for name, fn in gens:
        png_p, pdf_p = fn()
        out[name] = {
            "png": f"reports/stage12/figures/{png_p.name}",
            "pdf": f"reports/stage12/figures/{pdf_p.name}",
        }
    return out
