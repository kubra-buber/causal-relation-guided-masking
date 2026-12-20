"""Publication-ready figure generation and real annotated example extraction for Stage 1."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import PreTrainedTokenizerBase

from src.tokenization import TokenizedDocument
from src.windowing import DocumentWindow, build_document_windows

# Clean academic styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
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

PALETTE = {
    "blue": "#1f77b4",
    "navy": "#1b365d",
    "teal": "#2a9d8f",
    "orange": "#e76f51",
    "amber": "#e9c46a",
    "purple": "#6d597a",
    "gray": "#6c757d",
    "light_blue": "#7fb3d5",
    "crimson": "#c1121f",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def plot_fig1_trigger_coverage(audit: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 1: Causal vs other event-trigger coverage and per-document selectivity."""
    agg = audit["aggregates"]
    roles = audit["event_role_breakdown"]
    raw = audit["raw_arrays_for_plotting"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel A: Causal vs non-causal shares across Events, Mentions, and Event Trigger Subwords
    ax = axes[0]
    cats = ["Events\n(chains)", "Event\nMentions", "Event Trigger\nSubwords"]
    causal_vals = [
        100.0 * agg["causal_event_fraction"],
        100.0 * agg["causal_mention_fraction"],
        100.0 * agg["causal_share_of_event_trigger_subwords"],
    ]
    other_vals = [100.0 - v for v in causal_vals]
    x = np.arange(len(cats))
    b1 = ax.bar(x, causal_vals, width=0.55, color=PALETTE["orange"], label="Causal participant")
    b2 = ax.bar(
        x, other_vals, width=0.55, bottom=causal_vals, color=PALETTE["light_blue"], label="Other event"
    )
    for bar, v in zip(b1, causal_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v / 2,
            f"{v:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=9,
        )
    for bar, v, c in zip(b2, other_vals, causal_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            c + v / 2,
            f"{v:.1f}%",
            ha="center",
            va="center",
            color="#1b263b",
            fontweight="bold",
            fontsize=9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Share of Event Annotations (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Causal vs. Other Event Shares")
    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))

    # Panel B: Directional role breakdown across all events
    ax = axes[1]
    role_keys = ["source", "target", "both", "neither"]
    role_labels = ["Source\nOnly", "Target\nOnly", "Both\n(Src & Tgt)", "Neither\n(Non-causal)"]
    role_pcts = [100.0 * roles[k]["fraction"] for k in role_keys]
    role_colors = [PALETTE["teal"], PALETTE["blue"], PALETTE["orange"], PALETTE["gray"]]
    bars = ax.bar(role_labels, role_pcts, width=0.58, color=role_colors)
    for bar, pct, k in zip(bars, role_pcts, role_keys):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 1.2,
            f"{pct:.1f}%\n({roles[k]['count']:,})",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_ylabel("Share of All Events (%)")
    ax.set_ylim(0, max(role_pcts) + 12)
    ax.set_title("(b) Event Causal Role Distribution")

    # Panel C: Per-document histogram of causal share among event trigger tokens
    ax = axes[2]
    vals = np.asarray(raw["causal_token_fraction_of_event_tokens_per_doc"]) * 100.0
    ax.hist(vals, bins=20, range=(0, 100), color=PALETTE["navy"], alpha=0.82, edgecolor="white")
    med = float(np.median(vals))
    mean = float(np.mean(vals))
    ax.axvline(med, color=PALETTE["orange"], linestyle="-", linewidth=2, label=f"Median: {med:.1f}%")
    ax.axvline(mean, color=PALETTE["teal"], linestyle="--", linewidth=2, label=f"Mean: {mean:.1f}%")
    ax.set_xlabel("Causal Share of Event-Trigger Subwords per Doc (%)")
    ax.set_ylabel("Number of Documents")
    ax.set_title("(c) Document-Level Causal Selectivity")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.85)

    fig.suptitle(
        "MAVEN-ERE Training Partition: Event & Causal Trigger Coverage",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_trigger_coverage")


def plot_fig2_window_causal_presence(window_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 2: Fraction of windows containing event triggers, causal triggers, and relation pairs."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)

    for ax, ov, title_suffix in zip(
        axes, [0.0, 0.25], ["No Overlap (0%)", "25% Overlap"]
    ):
        sub = sorted(
            [r for r in window_rows if abs(r["overlap_fraction"] - ov) < 1e-6],
            key=lambda r: r["max_length"],
        )
        lens = [r["max_length"] for r in sub]
        x = np.arange(len(lens))
        w = 0.25

        ev_pct = [100.0 * r["windows_with_event_frac"] for r in sub]
        ca_pct = [100.0 * r["windows_with_causal_frac"] for r in sub]
        pair_pct = [100.0 * r["windows_with_both_rel_endpoints_frac"] for r in sub]

        b1 = ax.bar(x - w, ev_pct, width=w, color=PALETTE["light_blue"], label=">=1 Complete Event Trigger")
        b2 = ax.bar(x, ca_pct, width=w, color=PALETTE["orange"], label=">=1 Complete Causal Trigger")
        b3 = ax.bar(x + w, pair_pct, width=w, color=PALETTE["navy"], label=">=1 Causal Relation (Both Endpoints)")

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.0,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

        ax.set_xticks(x)
        ax.set_xticklabels([f"L={l}\n(N={r['num_windows']:,})" for l, r in zip(lens, sub)])
        ax.set_xlabel("Maximum Window Length (incl. <s>, </s>)")
        ax.set_ylim(0, 112)
        ax.set_title(f"Window Trigger Presence — {title_suffix}")
        if ov == 0.0:
            ax.set_ylabel("Fraction of Windows (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_window_causal_presence")


def plot_fig3_relation_endpoint_coverage(window_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 3: Unique causal relation endpoint coverage across context lengths & overlap."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Unique causal relation recovery (overall + within-sentence + cross-sentence)
    ax = axes[0]
    lens = sorted({r["max_length"] for r in window_rows})
    for ov, ls, marker, color_all, color_cs in [
        (0.0, "-", "o", PALETTE["navy"], PALETTE["orange"]),
        (0.25, "--", "s", PALETTE["teal"], PALETTE["crimson"]),
    ]:
        sub = sorted(
            [r for r in window_rows if abs(r["overlap_fraction"] - ov) < 1e-6],
            key=lambda r: r["max_length"],
        )
        ov_lbl = "0% overlap" if ov == 0.0 else "25% overlap"
        y_all = [100.0 * r["rels_both_in_common_window_frac"] for r in sub]
        y_cs = [100.0 * r["cross_sent_rels_common_window_frac"] for r in sub]
        ax.plot(lens, y_all, linestyle=ls, marker=marker, linewidth=2.2, color=color_all,
                label=f"All Causal Rels ({ov_lbl})")
        ax.plot(lens, y_cs, linestyle=ls, marker=marker, linewidth=1.8, color=color_cs,
                label=f"Cross-Sentence Only ({ov_lbl})")
        for xv, yv in zip(lens, y_all):
            if ov == 0.25:
                ax.text(xv, yv + 2.2, f"{yv:.1f}%", ha="center", fontsize=8, color=color_all, fontweight="bold")
            else:
                off_x = -8 if xv == 256 else 0
                off_y = -6.0 if xv == 256 else (-5.0 if xv == 128 else -4.8)
                ax.text(xv + off_x, yv + off_y, f"{yv:.1f}%", ha="center", fontsize=8, color=color_all, fontweight="bold")

    ax.set_xticks(lens)
    ax.set_xlabel("Maximum Window Length (tokens)")
    ax.set_ylabel("Unique Causal Relations in a Common Window (%)")
    ax.set_ylim(20, 105)
    ax.set_title("(a) Unique Causal Relation Endpoint Recovery")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8)

    # Panel B: Stacked relation visibility outcome + exposure overhead annotation
    ax = axes[1]
    ordered = sorted(window_rows, key=lambda r: (r["max_length"], r["overlap_fraction"]))
    labels = [
        f"L={r['max_length']}\nO={int(r['overlap_fraction']*100)}%"
        for r in ordered
    ]
    x = np.arange(len(ordered))
    both_common = [100.0 * r["rels_both_in_common_window_frac"] for r in ordered]
    both_sep = [100.0 * r["rels_both_separate_never_common_frac"] for r in ordered]
    one_or_none = [
        100.0 * (r["rels_only_one_endpoint_visible_frac"] + r["rels_neither_endpoint_visible_frac"])
        for r in ordered
    ]
    ax.bar(x, both_common, width=0.58, color=PALETTE["teal"], label="Both in common window")
    ax.bar(x, both_sep, width=0.58, bottom=both_common, color=PALETTE["amber"], label="Both visible, never together")
    ax.bar(
        x,
        one_or_none,
        width=0.58,
        bottom=[a + b for a, b in zip(both_common, both_sep)],
        color=PALETTE["crimson"],
        label="<=1 endpoint visible (boundary split)",
    )
    for i, r in enumerate(ordered):
        ov_mult = r["token_exposure_multiplier"]
        ax.text(
            i,
            101.5,
            f"{ov_mult:.2f}x",
            ha="center",
            va="bottom",
            fontsize=8,
            color=PALETTE["navy"],
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Share of Unique Causal Relations (%)")
    ax.set_ylim(0, 113)
    ax.set_title("(b) Relation Visibility & Token Exposure Overhead")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_relation_endpoint_coverage")


def plot_fig4_feasible_causal_fraction(feas_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 4: Distribution of max feasible causal mask fractions & M1/M2/M3 comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.3))

    # Panel A: Per-window distribution of feasible causal fraction at alpha=0.50 (0% overlap)
    ax = axes[0]
    lens = [128, 256, 512]
    data_tok = []
    data_span = []
    for l in lens:
        row = next(
            r
            for r in feas_rows
            if r["max_length"] == l
            and abs(r["overlap_fraction"] - 0.0) < 1e-6
            and abs(r["causal_allocation_target"] - 0.50) < 1e-6
        )
        data_tok.append(np.asarray(row["raw_feasible_frac_per_window"]) * 100.0)
        data_span.append(np.asarray(row["raw_feasible_span_frac_per_window"]) * 100.0)

    positions_tok = np.arange(len(lens)) * 2.2 - 0.35
    positions_span = np.arange(len(lens)) * 2.2 + 0.35

    bp1 = ax.boxplot(
        data_tok,
        positions=positions_tok,
        widths=0.55,
        whis=(5, 95),
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 2},
    )
    bp2 = ax.boxplot(
        data_span,
        positions=positions_span,
        widths=0.55,
        whis=(5, 95),
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "white", "linewidth": 2},
    )
    for box in bp1["boxes"]:
        box.set(facecolor=PALETTE["navy"], alpha=0.85)
    for box in bp2["boxes"]:
        box.set(facecolor=PALETTE["teal"], alpha=0.85)

    ax.axhline(50.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.4, label="50% Target Cap")
    ax.set_xticks(np.arange(len(lens)) * 2.2)
    ax.set_xticklabels([f"L={l}" for l in lens])
    ax.set_ylabel("Max Feasible Causal Share of MLM Budget (%)")
    ax.set_ylim(-2, 60)
    ax.set_title("(a) Per-Window Feasible Causal Fraction (Target=50%, O=0%)")
    ax.plot([], [], color=PALETTE["navy"], linewidth=7, label="Token-Level Bound")
    ax.plot([], [], color=PALETTE["teal"], linewidth=7, label="Complete-Span Bound")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)

    # Panel B: Budget-weighted realized causal share across strategies M1, M2, M3 (0% overlap, alpha=0.50)
    ax = axes[1]
    x = np.arange(len(lens))
    w = 0.17
    rows_50 = [
        next(
            r
            for r in feas_rows
            if r["max_length"] == l
            and abs(r["overlap_fraction"] - 0.0) < 1e-6
            and abs(r["causal_allocation_target"] - 0.50) < 1e-6
        )
        for l in lens
    ]
    m1_vals = [100.0 * r["weighted_m1_expected_causal_frac_of_B"] for r in rows_50]
    m2_cap_vals = [100.0 * r["weighted_m2_capped_causal_frac_of_B"] for r in rows_50]
    m2_unc_vals = [100.0 * r["weighted_m2_unconstrained_causal_frac_of_B"] for r in rows_50]
    m3_span_vals = [100.0 * r["weighted_feasible_causal_span_frac_of_B"] for r in rows_50]
    m3_tok_vals = [100.0 * r["weighted_feasible_causal_frac_of_B"] for r in rows_50]

    series = [
        (m1_vals, PALETTE["gray"], "M1: Uniform Random"),
        (m2_cap_vals, PALETTE["light_blue"], "M2: Event (50% Cap)"),
        (m2_unc_vals, PALETTE["blue"], "M2: Event (Unconstrained)"),
        (m3_span_vals, PALETTE["teal"], "M3: Causal (Span-Aware)"),
        (m3_tok_vals, PALETTE["orange"], "M3: Causal (Token Bound)"),
    ]
    offsets = np.linspace(-2 * w, 2 * w, len(series))
    for off, (vals, col, lbl) in zip(offsets, series):
        bars = ax.bar(x + off, vals, width=w, color=col, label=lbl)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
            )

    ax.axhline(50.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"L={l}" for l in lens])
    ax.set_ylabel("Budget-Weighted Causal Mask Share (% of MLM Budget)")
    ax.set_ylim(0, 58)
    ax.set_title("(b) Causal Mask Exposure: M1 vs. M2 vs. M3 (Target=50%)")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8, ncol=2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_feasible_causal_fraction")


def plot_fig5_fallback_analysis(feas_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 5: Frequency and magnitude of causal-budget fallback across targets 25%/50%/75%."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    alphas = [0.25, 0.50, 0.75]
    lens = [128, 256, 512]
    colors = {128: PALETTE["light_blue"], 256: PALETTE["blue"], 512: PALETTE["navy"]}

    # Panel A: Fraction of active windows requiring fallback (token-level & span-aware)
    ax = axes[0]
    x = np.arange(len(alphas))
    w = 0.25
    for idx, l in enumerate(lens):
        sub = [
            next(
                r
                for r in feas_rows
                if r["max_length"] == l
                and abs(r["overlap_fraction"] - 0.0) < 1e-6
                and abs(r["causal_allocation_target"] - a) < 1e-6
            )
            for a in alphas
        ]
        fb_tok = [100.0 * r["frac_windows_requiring_fallback_token"] for r in sub]
        fb_span = [100.0 * r["frac_windows_requiring_fallback_span"] for r in sub]
        bars = ax.bar(x + (idx - 1) * w, fb_tok, width=w, color=colors[l], label=f"L={l} (Token)")
        ax.scatter(
            x + (idx - 1) * w,
            fb_span,
            color=PALETTE["orange"],
            marker="D",
            s=28,
            zorder=5,
            label="Span-Aware" if idx == 0 else None,
        )
        for bar, v in zip(bars, fb_tok):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 1.2,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(a*100)}% Target" for a in alphas])
    ax.set_ylabel("Windows Requiring Fallback (%)")
    ax.set_ylim(0, 112)
    ax.set_title("(a) Fallback Frequency Across Targets (O=0%)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)

    # Panel B: Stacked composition of requested causal budget at L=256 and L=512 (O=0%)
    ax = axes[1]
    combos = [(256, a) for a in alphas] + [(512, a) for a in alphas]
    x2 = np.arange(len(combos))
    filled = []
    fb_other = []
    fb_rand = []
    tick_lbls = []
    for l, a in combos:
        r = next(
            row
            for row in feas_rows
            if row["max_length"] == l
            and abs(row["overlap_fraction"] - 0.0) < 1e-6
            and abs(row["causal_allocation_target"] - a) < 1e-6
        )
        req_pct = 100.0 * r["weighted_feasible_causal_frac_of_B"]
        fb_tot_pct = 100.0 * r["weighted_fallback_frac_of_B"]
        fb_o_pct = fb_tot_pct * r["weighted_fallback_absorbed_by_other_events_frac"]
        fb_r_pct = fb_tot_pct * r["weighted_fallback_to_random_frac"]
        filled.append(req_pct)
        fb_other.append(fb_o_pct)
        fb_rand.append(fb_r_pct)
        tick_lbls.append(f"L={l}\n{int(a*100)}%")

    ax.bar(x2, filled, width=0.58, color=PALETTE["teal"], label="Filled by Causal Triggers")
    ax.bar(x2, fb_other, width=0.58, bottom=filled, color=PALETTE["amber"], label="Shortfall -> Other Events")
    ax.bar(
        x2,
        fb_rand,
        width=0.58,
        bottom=[a + b for a, b in zip(filled, fb_other)],
        color=PALETTE["crimson"],
        label="Shortfall -> Random Tokens",
    )
    for i, (f_v, o_v, r_v) in enumerate(zip(filled, fb_other, fb_rand)):
        tot = f_v + o_v + r_v
        ax.text(i, tot + 1.2, f"FB:{o_v+r_v:.1f}pp", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax.set_xticks(x2)
    ax.set_xticklabels(tick_lbls)
    ax.set_ylabel("Share of Total MLM Budget (%)")
    ax.set_ylim(0, 96)
    ax.set_title("(b) Budget-Weighted Causal Target Fulfillment & Fallback")
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_fallback_analysis")


def plot_fig6_shuffled_control(m4_analysis: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 6: Shuffled-control (M4) degeneracy and coreference/subword shift diagnostics."""
    deg = m4_analysis["document_degeneracy"]
    mc = m4_analysis["monte_carlo_summary"]
    conf = m4_analysis["confound_diagnostics"]

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.0))

    # Panel A: Document-level contrast regimes for M4 shuffling
    ax = axes[0]
    cats = ["No Causal\nEvents\n(k=0)", "Partial Causal\n(0 < k < N)\nContrastive", "All Events\nCausal\n(k=N)"]
    counts = [
        deg["docs_zero_causal_events"],
        deg["docs_non_degenerate"],
        deg["docs_all_events_causal"],
    ]
    pcts = [100.0 * c / deg["num_docs"] for c in counts]
    colors = [PALETTE["gray"], PALETTE["teal"], PALETTE["crimson"]]
    bars = ax.bar(cats, pcts, width=0.52, color=colors)
    for bar, pct, cnt in zip(bars, pcts, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 1.5,
            f"{pct:.1f}%\n({cnt:,} docs)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylabel("Share of Training Documents (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Document Contrast Regimes for M4 Shuffling")

    # Panel B: Available causal mentions & subwords relative to M3 ground truth
    ax = axes[1]
    labels = ["M3\n(True Causal)", "M4 Event-Level\nShuffle", "M4 Mention-Level\nShuffle"]
    m_ratios = [
        100.0,
        100.0 + mc["event_level_shuffle"]["mention_count_rel_diff_vs_m3_pct"],
        100.0 + mc["mention_level_shuffle"]["mention_count_rel_diff_vs_m3_pct"],
    ]
    s_ratios = [
        100.0,
        100.0 + mc["event_level_shuffle"]["subword_count_rel_diff_vs_m3_pct"],
        100.0 + mc["mention_level_shuffle"]["subword_count_rel_diff_vs_m3_pct"],
    ]
    x = np.arange(len(labels))
    w = 0.32
    b1 = ax.bar(x - w / 2, m_ratios, width=w, color=PALETTE["navy"], label="Designated Mentions (% of M3)")
    b2 = ax.bar(x + w / 2, s_ratios, width=w, color=PALETTE["orange"], label="Designated Subwords (% of M3)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.8,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    ax.axhline(100.0, color=PALETTE["gray"], linestyle="--", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Relative Available Capacity (% of M3)")
    ax.set_ylim(85, 108)
    ax.set_title("(b) Coreference & Trigger-Length Confound Shift")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig6_shuffled_control_diagnostics")


def _format_example_record(
    category: str,
    description: str,
    td: TokenizedDocument,
    window: DocumentWindow,
    tokenizer: PreTrainedTokenizerBase,
    overlap_recovery_window: DocumentWindow | None = None,
) -> Dict:
    """Serialize one curated real MAVEN-ERE example with full alignment details."""
    doc = td.doc
    win_tokens = tokenizer.convert_ids_to_tokens(window.input_ids)
    decoded_window = tokenizer.decode(window.input_ids, skip_special_tokens=False)

    # Identify relations relevant to this window
    rels_both = []
    rels_one_only = []
    for rel in doc.causal_relations:
        src_in = rel.source_event_id in window.complete_event_ids
        tgt_in = rel.target_event_id in window.complete_event_ids
        src_mentions = [m.trigger_word for m in doc.events[rel.source_event_id].mentions]
        tgt_mentions = [m.trigger_word for m in doc.events[rel.target_event_id].mentions]
        entry = {
            "relation_type": rel.relation_type,
            "source_event_id": rel.source_event_id,
            "source_triggers": src_mentions,
            "target_event_id": rel.target_event_id,
            "target_triggers": tgt_mentions,
            "source_complete_in_window": src_in,
            "target_complete_in_window": tgt_in,
        }
        if src_in and tgt_in:
            rels_both.append(entry)
        elif src_in or tgt_in:
            rels_one_only.append(entry)

    record = {
        "source": "real_maven_ere_train_split",
        "category": category,
        "description": description,
        "doc_id": doc.doc_id,
        "title": doc.title,
        "split": doc.split,
        "num_sentences": len(doc.sentences_tokens),
        "num_words": len(doc.flat_words),
        "num_subwords": len(td.input_ids),
        "original_text_excerpt": " ".join(doc.sentences_text[:5]) if doc.sentences_text else " ".join(doc.flat_words[:120]),
        "window_id": window.window_id,
        "window_max_length": window.max_length,
        "window_overlap_fraction": window.overlap_fraction,
        "doc_subword_span": list(window.doc_subword_span),
        "window_seq_len": window.seq_len,
        "num_eligible_tokens": window.num_eligible_tokens,
        "window_decoded_text": decoded_window,
        "complete_event_triggers_in_window": [
            {
                "mention_id": wm.mention_id,
                "event_id": wm.event_id,
                "event_type": wm.event_type,
                "sent_id": wm.sent_id,
                "trigger_word": wm.trigger_word,
                "is_causal_participant": wm.is_causal_participant,
                "causal_role": wm.causal_role,
                "doc_subword_span": list(wm.doc_subword_span),
                "window_subword_span": list(wm.window_subword_span),
                "window_subword_tokens": win_tokens[wm.window_subword_span[0] : wm.window_subword_span[1]],
            }
            for wm in window.complete_mentions
        ],
        "partial_boundary_triggers_in_window": [
            {
                "mention_id": wm.mention_id,
                "event_id": wm.event_id,
                "trigger_word": wm.trigger_word,
                "is_causal_participant": wm.is_causal_participant,
                "doc_subword_span": list(wm.doc_subword_span),
                "window_subword_span_clipped": list(wm.window_subword_span),
                "window_subword_tokens_clipped": win_tokens[wm.window_subword_span[0] : wm.window_subword_span[1]],
            }
            for wm in window.partial_mentions
        ],
        "causal_event_positions": window.causal_event_positions,
        "other_event_positions": window.other_event_positions,
        "causal_relations_both_endpoints_visible": rels_both[:10],
        "causal_relations_only_one_endpoint_visible": rels_one_only[:10],
    }

    if overlap_recovery_window is not None:
        ov_tokens = tokenizer.convert_ids_to_tokens(overlap_recovery_window.input_ids)
        record["overlap_25pct_recovery_window"] = {
            "window_id": overlap_recovery_window.window_id,
            "doc_subword_span": list(overlap_recovery_window.doc_subword_span),
            "recovered_complete_mentions": [
                {
                    "mention_id": wm.mention_id,
                    "trigger_word": wm.trigger_word,
                    "window_subword_span": list(wm.window_subword_span),
                    "window_subword_tokens": ov_tokens[wm.window_subword_span[0] : wm.window_subword_span[1]],
                }
                for wm in overlap_recovery_window.complete_mentions
                if wm.mention_id in {pm.mention_id for pm in window.partial_mentions}
            ],
        }
    return record


def extract_real_annotated_examples(
    tok_docs: Sequence[TokenizedDocument],
    tokenizer: PreTrainedTokenizerBase,
) -> List[Dict]:
    """Select curated real MAVEN-ERE examples illustrating key Stage 1 phenomena."""
    examples: List[Dict] = []
    used_doc_ids = set()

    # 1. Clean compact example where BOTH causal endpoints are visible (L=256, O=0%)
    for td in tok_docs:
        if not (100 <= len(td.input_ids) <= 240):
            continue
        if not (2 <= len(td.doc.causal_relations) <= 6):
            continue
        has_cause = any(r.relation_type == "CAUSE" for r in td.doc.causal_relations)
        has_noncausal = any(not e.is_causal_participant for e in td.doc.events.values())
        if not (has_cause and has_noncausal):
            continue
        wins = build_document_windows(td, tokenizer, max_length=256, overlap_fraction=0.0)
        if len(wins) == 1 and wins[0].complete_causal_event_ids:
            examples.append(
                _format_example_record(
                    category="both_endpoints_visible",
                    description=(
                        "Single-window document (L=256, O=0%) containing both CAUSE/PRECONDITION "
                        "endpoints completely inside the window alongside non-causal event triggers."
                    ),
                    td=td,
                    window=wins[0],
                    tokenizer=tokenizer,
                )
            )
            used_doc_ids.add(td.doc.doc_id)
            break

    # 2. Example where ONLY ONE endpoint of a causal relation is visible in a window (L=256, O=0%)
    for td in tok_docs:
        if td.doc.doc_id in used_doc_ids or len(td.input_ids) < 320:
            continue
        wins = build_document_windows(td, tokenizer, max_length=256, overlap_fraction=0.0)
        if len(wins) < 2:
            continue
        chosen = None
        for w in wins:
            one_only = [
                r
                for r in td.doc.causal_relations
                if (r.source_event_id in w.complete_event_ids)
                != (r.target_event_id in w.complete_event_ids)
            ]
            both_vis = [
                r
                for r in td.doc.causal_relations
                if (r.source_event_id in w.complete_event_ids)
                and (r.target_event_id in w.complete_event_ids)
            ]
            if len(one_only) >= 1 and len(both_vis) == 0 and len(w.complete_mentions) >= 3:
                chosen = w
                break
        if chosen is not None:
            examples.append(
                _format_example_record(
                    category="only_one_endpoint_visible",
                    description=(
                        "Multi-window document (L=256, O=0%) where this window contains a causal "
                        "trigger whose partner endpoint lies outside the window boundary."
                    ),
                    td=td,
                    window=chosen,
                    tokenizer=tokenizer,
                )
            )
            used_doc_ids.add(td.doc.doc_id)
            break

    # 3. Difficult window-boundary example: a multi-subword causal trigger split across L=128/256 boundary,
    #    and recovered intact under 25% overlap!
    for td in tok_docs:
        if td.doc.doc_id in used_doc_ids:
            continue
        wins_0 = build_document_windows(td, tokenizer, max_length=256, overlap_fraction=0.0)
        partial_win = None
        for w in wins_0:
            if any(pm.is_causal_participant for pm in w.partial_mentions):
                partial_win = w
                break
        if partial_win is not None:
            wins_25 = build_document_windows(td, tokenizer, max_length=256, overlap_fraction=0.25)
            partial_mids = {pm.mention_id for pm in partial_win.partial_mentions if pm.is_causal_participant}
            rec_win = next(
                (
                    w2
                    for w2 in wins_25
                    if any(wm.mention_id in partial_mids for wm in w2.complete_mentions)
                ),
                None,
            )
            examples.append(
                _format_example_record(
                    category="window_boundary_partial_causal_trigger",
                    description=(
                        "Real window-boundary split (L=256, O=0%) where a multi-subword causal trigger "
                        "straddles the window boundary (tracked as partial and excluded from eligible "
                        "causal targets) and is recovered intact under 25% overlap."
                    ),
                    td=td,
                    window=partial_win,
                    tokenizer=tokenizer,
                    overlap_recovery_window=rec_win,
                )
            )
            used_doc_ids.add(td.doc.doc_id)
            break

    # 4. Difficult alignment example: multi-word + multi-subword trigger + coreferential causal event
    for td in tok_docs:
        if td.doc.doc_id in used_doc_ids:
            continue
        multi_word_causal = [
            am
            for am in td.aligned_mentions
            if am.mention.is_causal_participant and am.num_words >= 2 and am.num_subwords >= 3
        ]
        multi_mention_causal = [
            e
            for e in td.doc.events.values()
            if e.is_causal_participant and len(e.mentions) >= 3
        ]
        if multi_word_causal and multi_mention_causal and len(td.input_ids) <= 500:
            wins = build_document_windows(td, tokenizer, max_length=512, overlap_fraction=0.0)
            examples.append(
                _format_example_record(
                    category="multiword_multisubword_and_coreference_propagation",
                    description=(
                        "Real alignment example (L=512, O=0%) featuring both a multi-word/multi-subword "
                        "causal trigger and a coreferential causal event (>=3 mentions) demonstrating "
                        "event-to-mention causal label propagation and exact word_ids() subword alignment."
                    ),
                    td=td,
                    window=wins[0],
                    tokenizer=tokenizer,
                )
            )
            used_doc_ids.add(td.doc.doc_id)
            break

    return examples
