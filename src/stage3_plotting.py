"""Publication-ready Stage 3 figures and curated real downstream example extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import PreTrainedTokenizerBase

from src.downstream_dataset import GoldEventPair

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
    "navy": "#1b365d",
    "blue": "#1f77b4",
    "light_blue": "#7fb3d5",
    "teal": "#2a9d8f",
    "orange": "#e76f51",
    "amber": "#e9c46a",
    "crimson": "#c1121f",
    "gray": "#6c757d",
    "light_gray": "#cfd8dc",
    "purple": "#6d597a",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def plot_stage3_fig1_class_imbalance(split_stats: Dict[str, Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 1: Positive vs negative candidate-pair imbalance & per-window pair distribution."""
    tr = split_stats["train"]
    dv = split_stats["internal_dev"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.1))

    # Panel A: Positive prevalence & neg:pos ratio across Train & Internal Dev (mention vs event level)
    ax = axes[0]
    cats = ["Train\nMention Pairs", "Train\nEvent Pairs", "Internal Dev\nMention Pairs", "Internal Dev\nEvent Pairs"]
    pos_pcts = [
        100.0 * tr["mention_pair_positive_prevalence"],
        100.0 * tr["event_pair_positive_prevalence"],
        100.0 * dv["mention_pair_positive_prevalence"],
        100.0 * dv["event_pair_positive_prevalence"],
    ]
    ratios = [
        tr["mention_pair_neg_to_pos_ratio"],
        tr["event_pair_neg_to_pos_ratio"],
        dv["mention_pair_neg_to_pos_ratio"],
        dv["event_pair_neg_to_pos_ratio"],
    ]
    colors = [PALETTE["orange"], PALETTE["navy"], PALETTE["amber"], PALETTE["teal"]]
    bars = ax.bar(cats, pos_pcts, width=0.52, color=colors)
    for bar, pct, rat in zip(bars, pos_pcts, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pct + 0.12,
            f"{pct:.2f}%\n({rat:.1f}:1)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    ax.set_ylabel("Positive-Class Prevalence (%)")
    ax.set_ylim(0, max(pos_pcts) * 1.38)
    ax.set_title("(a) Extreme Class Imbalance (Neg:Pos Ratio)")

    # Panel B: Distribution of candidate mention pairs per window (train)
    ax = axes[1]
    ppw = np.asarray(tr["raw_arrays"]["pairs_per_window"])
    clipped = np.minimum(ppw, 2500)
    ax.hist(clipped, bins=30, color=PALETTE["blue"], alpha=0.82, edgecolor="white")
    med = float(np.median(ppw))
    mean = float(np.mean(ppw))
    p95 = float(np.percentile(ppw, 95))
    ax.axvline(med, color=PALETTE["orange"], linewidth=2, label=f"Median: {med:.0f}")
    ax.axvline(mean, color=PALETTE["navy"], linestyle="--", linewidth=2, label=f"Mean: {mean:.0f}")
    ax.axvline(p95, color=PALETTE["crimson"], linestyle=":", linewidth=2, label=f"P95: {p95:.0f} (max {int(ppw.max()):,})")
    ax.set_xlabel("Ordered Mention Candidate Pairs per Window (capped at 2,500)")
    ax.set_ylabel("Number of Training Windows (N=2,988)")
    ax.set_title("(b) Candidate Pairs per Window Distribution (Train)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_class_imbalance")


def plot_stage3_fig2_distances(split_stats: Dict[str, Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 2: Candidate-pair token & sentence distance distributions (Positive vs Negative)."""
    raw = split_stats["train"]["raw_arrays"]
    pos_tok = np.asarray(raw["pos_abs_token_dist"])
    neg_tok = np.asarray(raw["neg_abs_token_dist"])
    pos_sent = np.asarray(raw["pos_abs_sent_dist"])
    neg_sent = np.asarray(raw["neg_abs_sent_dist"])

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel A: Subword distance density (clipped at 350)
    ax = axes[0]
    bins_t = np.linspace(0, 350, 29)
    ax.hist(np.minimum(neg_tok, 350), bins=bins_t, density=True, alpha=0.50, color=PALETTE["gray"],
            label=f"Negative Pairs (med {np.median(neg_tok):.0f})")
    ax.hist(np.minimum(pos_tok, 350), bins=bins_t, density=True, alpha=0.68, color=PALETTE["orange"],
            label=f"Positive Causal Pairs (med {np.median(pos_tok):.0f})")
    ax.set_xlabel("Absolute Trigger Subword Distance (capped at 350)")
    ax.set_ylabel("Probability Density")
    ax.set_title("(a) Subword Distance: Positive vs. Negative Pairs (Train)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    # Panel B: Sentence distance distribution (0..10+)
    ax = axes[1]
    bins_s = np.arange(0, 12)
    pos_hist, _ = np.histogram(np.minimum(pos_sent, 10), bins=bins_s)
    neg_hist, _ = np.histogram(np.minimum(neg_sent, 10), bins=bins_s)
    pos_pct = 100.0 * pos_hist / max(1, pos_hist.sum())
    neg_pct = 100.0 * neg_hist / max(1, neg_hist.sum())
    x = np.arange(11)
    w = 0.38
    ax.bar(x - w / 2, pos_pct, width=w, color=PALETTE["orange"], label=f"Positive (within-sent: {pos_pct[0]:.1f}%)")
    ax.bar(x + w / 2, neg_pct, width=w, color=PALETTE["light_blue"], label=f"Negative (within-sent: {neg_pct[0]:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(10)] + ["10+"])
    ax.set_xlabel("Absolute Sentence Distance Between Triggers")
    ax.set_ylabel("Share of Candidate Mention Pairs (%)")
    ax.set_title("(b) Sentence Distance & Forward Order (Train)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_pair_distances")


def plot_stage3_fig3_cause_vs_precondition(split_stats: Dict[str, Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 3: CAUSE vs PRECONDITION composition and directional forward-order skew."""
    tr = split_stats["train"]
    dv = split_stats["internal_dev"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0))

    # Panel A: Gold Event Pairs CAUSE vs PRECONDITION across Train and Internal Dev
    ax = axes[0]
    splits = ["Train\nGold Event Pairs", "Train\nPos Mention Pairs", "Internal Dev\nGold Event Pairs", "Internal Dev\nPos Mention Pairs"]
    cause_pcts = [
        100.0 * tr["gold_cause_only_count"] / max(1, tr["total_gold_event_pairs"]),
        100.0 * tr["mention_pair_cause_only_count"] / max(1, tr["mention_pair_positives"]),
        100.0 * dv["gold_cause_only_count"] / max(1, dv["total_gold_event_pairs"]),
        100.0 * dv["mention_pair_cause_only_count"] / max(1, dv["mention_pair_positives"]),
    ]
    pre_pcts = [100.0 - c for c in cause_pcts]
    x = np.arange(len(splits))
    b1 = ax.bar(x, cause_pcts, width=0.52, color=PALETTE["crimson"], label="CAUSE")
    b2 = ax.bar(x, pre_pcts, width=0.52, bottom=cause_pcts, color=PALETTE["teal"], label="PRECONDITION")
    for i, (cv, pv) in enumerate(zip(cause_pcts, pre_pcts)):
        ax.text(i, cv / 2, f"{cv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        ax.text(i, cv + pv / 2, f"{pv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=8.5)
    ax.set_ylabel("Share of Positive Causal Relations (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) CAUSE vs. PRECONDITION Composition")
    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))

    # Panel B: Directional Forward-Order Share (src before tgt in text) + Within-Sent vs Cross-Sent
    ax = axes[1]
    cats = ["Positive\nCAUSE", "Positive\nPRECONDITION", "All Positive\nMention Pairs", "Negative\nMention Pairs"]
    fwd_pcts = [
        100.0 * tr["pos_cause_forward_frac"],
        100.0 * tr["pos_precond_forward_frac"],
        100.0 * tr["pos_forward_frac"],
        100.0 * tr["neg_forward_frac"],
    ]
    cols = [PALETTE["crimson"], PALETTE["teal"], PALETTE["orange"], PALETTE["gray"]]
    bars = ax.bar(cats, fwd_pcts, width=0.52, color=cols)
    ax.axhline(50.0, color=PALETTE["navy"], linestyle="--", linewidth=1.2, label="50% Symmetric Baseline")
    for bar, v in zip(bars, fwd_pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_ylabel("Forward Text-Order Share (src precedes tgt, %)")
    ax.set_ylim(0, 96)
    ax.set_title("(b) Text-Order Asymmetry of Directed Pairs (Train)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_cause_vs_precondition")


def plot_stage3_fig4_mention_vs_event_coverage(split_stats: Dict[str, Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 4: Mention-level vs event-level candidate counts, coreference inflation, and recall ceiling."""
    tr = split_stats["train"]
    dv = split_stats["internal_dev"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel A: Mention-level vs Event-level positive counts (showing coreference repetition factor)
    ax = axes[0]
    labels = ["Train", "Internal Dev"]
    x = np.arange(len(labels))
    w = 0.25
    gold_ev = [tr["total_gold_event_pairs"], dv["total_gold_event_pairs"]]
    reach_ev = [tr["reachable_gold_event_pairs"], dv["reachable_gold_event_pairs"]]
    pos_mp = [tr["mention_pair_positives"], dv["mention_pair_positives"]]

    b1 = ax.bar(x - w, gold_ev, width=w, color=PALETTE["navy"], label="All Gold Event Pairs")
    b2 = ax.bar(x, reach_ev, width=w, color=PALETTE["teal"], label="Reachable Gold Event Pairs")
    b3 = ax.bar(x + w, pos_mp, width=w, color=PALETTE["orange"], label="Positive Mention Pairs (Coref)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 500, f"{int(h):,}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Positive Causal Pairs")
    ax.set_ylim(0, max(pos_mp) * 1.18)
    ax.set_title("(a) Gold Event Pairs vs. Coref-Expanded Mention Pairs")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # Panel B: Candidate coverage / recall ceiling breakdown (Overall, CAUSE, PRECONDITION, Within-Sent, Cross-Sent)
    ax = axes[1]
    cov_cats = ["Overall", "CAUSE", "PRECOND", "Within-Sent", "Cross-Sent"]
    tr_covs = [
        100.0 * tr["candidate_coverage"],
        100.0 * tr["coverage_cause"],
        100.0 * tr["coverage_precondition"],
        100.0 * tr["coverage_within_sentence"],
        100.0 * tr["coverage_cross_sentence"],
    ]
    dv_covs = [
        100.0 * dv["candidate_coverage"],
        100.0 * dv["coverage_cause"],
        100.0 * dv["coverage_precondition"],
        100.0 * dv["coverage_within_sentence"],
        100.0 * dv["coverage_cross_sentence"],
    ]
    x2 = np.arange(len(cov_cats))
    w2 = 0.35
    b_tr = ax.bar(x2 - w2 / 2, tr_covs, width=w2, color=PALETTE["navy"], label="Train (L=512, O=0%)")
    b_dv = ax.bar(x2 + w2 / 2, dv_covs, width=w2, color=PALETTE["teal"], label="Internal Dev (L=512, O=0%)")
    for bars in (b_tr, b_dv):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(x2)
    ax.set_xticklabels(cov_cats, fontsize=8.6)
    ax.set_ylabel("Candidate Coverage / Recall Ceiling (%)")
    ax.set_ylim(90, 102.5)
    ax.set_title("(b) End-to-End Recall Ceiling by Relation Stratum")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_mention_vs_event_coverage")


def plot_stage3_fig5_sanity_baselines(baseline_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 5: Internal-development sanity-check baseline results (End-to-End Event-Level)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel A: End-to-end Event-Level P / R / F1 / PR-AUC across sanity baselines
    ax = axes[0]
    labels = [r["display_label"] for r in baseline_rows]
    x = np.arange(len(labels))
    w = 0.20
    prec = [100.0 * r["e2e_precision"] for r in baseline_rows]
    rec = [100.0 * r["e2e_recall"] for r in baseline_rows]
    f1 = [100.0 * r["e2e_f1"] for r in baseline_rows]
    ap = [100.0 * r["e2e_pr_auc_ap"] for r in baseline_rows]

    for off, vals, col, lbl in [
        (-1.5 * w, prec, PALETTE["light_blue"], "Precision"),
        (-0.5 * w, rec, PALETTE["teal"], "Recall"),
        (0.5 * w, f1, PALETTE["orange"], "Positive F1 (Primary)"),
        (1.5 * w, ap, PALETTE["navy"], "PR-AUC (AP)"),
    ]:
        bars = ax.bar(x + off, vals, width=w, color=col, label=lbl)
        for bar, v in zip(bars, vals):
            if v >= 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylabel("Score (%) — Internal Dev (End-to-End Event-Level)")
    ax.set_ylim(0, 114)
    ax.set_title("(a) Non-Neural Sanity Baselines on Internal Dev")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.9)

    # Panel B: Stratified End-to-End Positive Recall for the Distance+Order Logistic Regression baseline
    ax = axes[1]
    lr_row = next((r for r in baseline_rows if r["baseline_id"] == "logreg_distance_order_dev_thr"), baseline_rows[-1])
    strata = lr_row["stratified_recall"]
    s_keys = [
        ("relation_CAUSE", "CAUSE"),
        ("relation_PRECONDITION", "PRECOND"),
        ("within_sentence", "Within-Sent"),
        ("cross_sentence", "Cross-Sent"),
        ("single_mention_pair", "Single-Mention"),
        ("multi_mention_pair", "Multi-Mention"),
    ]
    s_lbls = [lbl for _, lbl in s_keys]
    s_vals = [100.0 * strata[k]["end_to_end_recall"] for k, _ in s_keys if k in strata]
    s_cov = [100.0 * strata[k]["coverage"] for k, _ in s_keys if k in strata]
    x2 = np.arange(len(s_lbls))
    bars = ax.bar(x2, s_vals, width=0.52, color=PALETTE["teal"], label="End-to-End Recall (%)")
    ax.plot(x2, s_cov, "--o", color=PALETTE["navy"], linewidth=1.6, label="Recall Ceiling (Coverage)")
    for bar, v in zip(bars, s_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(s_lbls, fontsize=8.2)
    ax.set_ylabel("Positive Recall (%)")
    ax.set_ylim(0, 114)
    ax.set_title(f"(b) Stratified Recall — {lr_row['display_label'].replace(chr(10), ' ')}")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.72), frameon=True, facecolor="white", framealpha=0.95, fontsize=8.2)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_sanity_baselines")


def extract_real_downstream_examples(
    window_records: Sequence,
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence,
    tokenizer: PreTrainedTokenizerBase,
) -> List[Dict]:
    """Extract 5 real training-split examples demonstrating all required Section 18 cases."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    wins_by_doc: Dict[str, List] = {}
    for w in window_records:
        wins_by_doc.setdefault(w.doc_id, []).append(w)

    examples: List[Dict] = []

    # 1 & 2. Positive directional causal pair + its reverse-direction negative candidate (within-sentence)
    for w in window_records:
        if not (100 <= len(w.input_ids) <= 260):
            continue
        pair_map = {(p.src_mention_id, p.tgt_mention_id): p for p in w.pairs}
        pos_within = [p for p in w.pairs if p.label == 1 and p.abs_sentence_distance == 0 and "CAUSE" in p.relation_types]
        if pos_within:
            p = pos_within[0]
            rev = pair_map[(p.tgt_mention_id, p.src_mention_id)]
            m_src = w.mentions[p.src_idx]
            m_tgt = w.mentions[p.tgt_idx]
            examples.append(
                {
                    "source": "real_maven_ere_train_split",
                    "category": "positive_directional_and_reverse_negative",
                    "description": (
                        "A within-sentence CAUSE positive directional pair (src -> tgt, label=1) shown "
                        "side-by-side with its exact reverse-direction candidate (tgt -> src, label=0)."
                    ),
                    "doc_id": w.doc_id,
                    "title": doc_by_id[w.doc_id].title,
                    "window_id": w.window_id,
                    "sentence_text": doc_by_id[w.doc_id].sentences_text[m_src.sent_id],
                    "src_mention": {
                        "mention_id": m_src.mention_id,
                        "event_id": m_src.event_id,
                        "trigger_word": m_src.trigger_word,
                        "window_subword_span": list(m_src.window_subword_span),
                    },
                    "tgt_mention": {
                        "mention_id": m_tgt.mention_id,
                        "event_id": m_tgt.event_id,
                        "trigger_word": m_tgt.trigger_word,
                        "window_subword_span": list(m_tgt.window_subword_span),
                    },
                    "forward_candidate": {
                        "pair_id": p.pair_id,
                        "direction": f"{m_src.trigger_word} -> {m_tgt.trigger_word}",
                        "label": p.label,
                        "relation_types": list(p.relation_types),
                        "token_distance": p.token_distance,
                        "sentence_distance": p.sentence_distance,
                    },
                    "reverse_candidate": {
                        "pair_id": rev.pair_id,
                        "direction": f"{m_tgt.trigger_word} -> {m_src.trigger_word}",
                        "label": rev.label,
                        "relation_types": list(rev.relation_types),
                        "token_distance": rev.token_distance,
                        "sentence_distance": rev.sentence_distance,
                    },
                }
            )
            break

    # 3. Cross-sentence positive causal relation
    for w in window_records:
        if not (120 <= len(w.input_ids) <= 320):
            continue
        pos_cross = [p for p in w.pairs if p.label == 1 and 2 <= p.abs_sentence_distance <= 4]
        if pos_cross:
            p = pos_cross[0]
            m_src = w.mentions[p.src_idx]
            m_tgt = w.mentions[p.tgt_idx]
            doc = doc_by_id[w.doc_id]
            examples.append(
                {
                    "source": "real_maven_ere_train_split",
                    "category": "cross_sentence_causal_relation",
                    "description": (
                        "A cross-sentence directional causal relation recoverable inside a single L=512 window."
                    ),
                    "doc_id": w.doc_id,
                    "title": doc.title,
                    "window_id": w.window_id,
                    "src_sentence_id": m_src.sent_id,
                    "src_sentence_text": doc.sentences_text[m_src.sent_id],
                    "tgt_sentence_id": m_tgt.sent_id,
                    "tgt_sentence_text": doc.sentences_text[m_tgt.sent_id],
                    "pair_id": p.pair_id,
                    "src_trigger": m_src.trigger_word,
                    "tgt_trigger": m_tgt.trigger_word,
                    "src_span": list(m_src.window_subword_span),
                    "tgt_span": list(m_tgt.window_subword_span),
                    "label": p.label,
                    "relation_types": list(p.relation_types),
                    "sentence_distance": p.sentence_distance,
                    "abs_token_distance": p.abs_token_distance,
                }
            )
            break

    # 4. Coreferential mentions mapping to ONE unique event-level causal relation
    for gp in gold_event_pairs:
        if gp.is_reachable and gp.num_candidate_mention_pairs >= 4 and gp.src_num_mentions >= 2 and gp.tgt_num_mentions >= 2:
            doc = doc_by_id[gp.doc_id]
            doc_wins = wins_by_doc.get(gp.doc_id, [])
            matching_pairs = []
            for w in doc_wins:
                for p in w.pairs:
                    if p.src_event_id == gp.src_event_id and p.tgt_event_id == gp.tgt_event_id:
                        matching_pairs.append(
                            {
                                "window_id": w.window_id,
                                "pair_id": p.pair_id,
                                "src_trigger": w.mentions[p.src_idx].trigger_word,
                                "tgt_trigger": w.mentions[p.tgt_idx].trigger_word,
                                "src_span": list(w.mentions[p.src_idx].window_subword_span),
                                "tgt_span": list(w.mentions[p.tgt_idx].window_subword_span),
                                "sentence_distance": p.sentence_distance,
                            }
                        )
            examples.append(
                {
                    "source": "real_maven_ere_train_split",
                    "category": "coreferential_mentions_to_single_event_relation",
                    "description": (
                        "Multiple mention-level positive candidate pairs belonging to coreferential event chains "
                        "that aggregate via mean-logit into ONE unique document-level event pair at evaluation."
                    ),
                    "doc_id": gp.doc_id,
                    "title": doc.title,
                    "src_event_id": gp.src_event_id,
                    "src_event_triggers": [m.trigger_word for m in doc.events[gp.src_event_id].mentions],
                    "tgt_event_id": gp.tgt_event_id,
                    "tgt_event_triggers": [m.trigger_word for m in doc.events[gp.tgt_event_id].mentions],
                    "relation_types": list(gp.relation_types),
                    "num_mention_pairs_for_this_event_pair": len(matching_pairs),
                    "mention_pairs": matching_pairs[:8],
                }
            )
            break

    # 5. Unreachable gold causal relation (cross-window split under L=512, O=0%)
    for gp in gold_event_pairs:
        if not gp.is_reachable:
            doc = doc_by_id[gp.doc_id]
            src_ev = doc.events[gp.src_event_id]
            tgt_ev = doc.events[gp.tgt_event_id]
            doc_wins = wins_by_doc.get(gp.doc_id, [])
            examples.append(
                {
                    "source": "real_maven_ere_train_split",
                    "category": "unreachable_gold_causal_relation",
                    "description": (
                        "A gold document-level causal relation whose source and target mentions fall in "
                        "different L=512 non-overlapping windows; counted as a mandatory false negative in "
                        "end-to-end event-level evaluation."
                    ),
                    "doc_id": gp.doc_id,
                    "title": doc.title,
                    "num_doc_windows": len(doc_wins),
                    "window_doc_subword_spans": [list(w.doc_subword_span) for w in doc_wins],
                    "src_event_id": gp.src_event_id,
                    "src_mentions": [
                        {"mention_id": m.mention_id, "sent_id": m.sent_id, "trigger_word": m.trigger_word}
                        for m in src_ev.mentions
                    ],
                    "tgt_event_id": gp.tgt_event_id,
                    "tgt_mentions": [
                        {"mention_id": m.mention_id, "sent_id": m.sent_id, "trigger_word": m.trigger_word}
                        for m in tgt_ev.mentions
                    ],
                    "relation_types": list(gp.relation_types),
                    "unreachable_reason": gp.unreachable_reason,
                    "min_sentence_distance": gp.min_sentence_distance,
                    "min_subword_distance": gp.min_subword_distance,
                }
            )
            break

    return examples
