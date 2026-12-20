"""Stage 2 empirical masking audit, contrast metrics, sensitivity analysis, and figures."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from transformers import PreTrainedTokenizerBase

from src.coverage import summarize_distribution
from src.dataset import ParsedDocument
from src.masking import (
    MAIN_METHODS,
    MaskSelectionResult,
    WindowMaskInput,
    apply_mlm_corruption,
    build_shuffled_map_from_parsed_docs,
    compute_common_event_quota,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)

# Academic figure styling consistent with Stage 1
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
    "M1": "#6c757d",
    "M2": "#1f77b4",
    "M3": "#e76f51",
    "M4": "#2a9d8f",
    "navy": "#1b365d",
    "amber": "#e9c46a",
    "light_blue": "#7fb3d5",
    "crimson": "#c1121f",
    "purple": "#6d597a",
    "light_gray": "#cfd8dc",
}


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_path), "pdf": str(pdf_path)}


def _js_divergence(counts_a: Counter, counts_b: Counter) -> float:
    """Jensen-Shannon divergence (base 2, in [0, 1]) between two discrete count distributions."""
    keys = set(counts_a.keys()) | set(counts_b.keys())
    tot_a = sum(counts_a.values())
    tot_b = sum(counts_b.values())
    if tot_a == 0 or tot_b == 0 or not keys:
        return 0.0
    jsd = 0.0
    for k in keys:
        p = counts_a.get(k, 0) / tot_a
        q = counts_b.get(k, 0) / tot_b
        m = 0.5 * (p + q)
        if p > 0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0:
            jsd += 0.5 * q * math.log2(q / m)
    return float(jsd)


def _jaccard(a: Set[int], b: Set[int]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def build_event_metadata_lookup(parsed_docs: Sequence[ParsedDocument]) -> Dict[str, Dict]:
    """Build mention_id -> metadata lookup (role, cause/precondition participation, event_type)."""
    mention_meta: Dict[str, Dict] = {}
    for doc in parsed_docs:
        for m in doc.mentions:
            if m.participates_in_cause and m.participates_in_precondition:
                rel_cat = "both_cause_and_precondition"
            elif m.participates_in_cause:
                rel_cat = "cause_only"
            elif m.participates_in_precondition:
                rel_cat = "precondition_only"
            else:
                rel_cat = "neither"
            mention_meta[m.mention_id] = {
                "causal_role": m.causal_role,
                "rel_type_cat": rel_cat,
                "event_type": m.event_type or "UNKNOWN",
                "trigger_word": m.trigger_word,
            }
    return mention_meta


def compute_token_frequency_lookup(windows: Sequence[WindowMaskInput]) -> Dict[int, int]:
    """Compute corpus subword token frequencies across all eligible positions."""
    freq: Counter = Counter()
    for w in windows:
        for p in w.eligible_positions:
            freq[w.input_ids[p]] += 1
    return dict(freq)


def run_primary_masking_audit(
    windows: Sequence[WindowMaskInput],
    parsed_docs: Sequence[ParsedDocument],
    tokenizer: PreTrainedTokenizerBase,
    seeds: Sequence[int] = (42, 137, 2026),
    realizations_per_seed: int = 5,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    share_non_event_samples: bool = True,
    mask_prob: float = 0.80,
    random_prob: float = 0.10,
    keep_prob: float = 0.10,
    include_uncapped_diagnostic: bool = True,
) -> Dict:
    """Execute full Stage 2 empirical masking, fairness, confound, and contrast audits."""
    valid_vocab = get_valid_random_vocab_ids(
        vocab_size=int(tokenizer.vocab_size),
        special_token_ids=tokenizer.all_special_ids,
    )
    mask_token_id = int(tokenizer.mask_token_id)
    special_ids_set = {int(x) for x in tokenizer.all_special_ids if x is not None}
    mention_meta = build_event_metadata_lookup(parsed_docs)
    token_freq = compute_token_frequency_lookup(windows)

    # Precompute common quotas and window-level opportunity flags (annotation-independent)
    win_opportunity_flags: Dict[str, bool] = {}
    win_quotas: Dict[str, Tuple[int, int, int]] = {}
    for w in windows:
        B, R, E = compute_common_event_quota(w, mlm_rate=mlm_rate, event_budget_cap=event_budget_cap)
        win_quotas[w.window_id] = (B, R, E)
        n_ev = len(w.all_event_positions)
        n_c = len(w.causal_event_positions)
        # Meaningful causal-selection opportunity: E > 0, window has both causal & non-causal
        # event tokens, AND more event tokens than E (so M3 can genuinely choose differently from M2!)
        win_opportunity_flags[w.window_id] = (E > 0) and (0 < n_c < n_ev) and (n_ev > E)

    per_seed_method_rows: List[Dict] = []
    per_seed_contrast_rows: List[Dict] = []

    # Aggregators across all (seed, realization) runs for plotting & confound analysis
    plot_win_causal_frac: Dict[str, List[float]] = {m: [] for m in MAIN_METHODS}
    plot_win_event_frac: Dict[str, List[float]] = {m: [] for m in MAIN_METHODS}
    plot_jaccard_m2_m3: List[float] = []
    plot_jaccard_m3_m4: List[float] = []
    plot_delta_m3_m2_win: List[float] = []
    plot_delta_m3_m4_win: List[float] = []

    confound_accum = {
        m: {
            "trigger_lens": [],
            "distinct_mentions_per_win": [],
            "distinct_events_per_win": [],
            "rel_positions": [],
            "event_tok_log_freqs": [],
            "event_types": Counter(),
            "roles": Counter(),
            "rel_type_cats": Counter(),
        }
        for m in MAIN_METHODS
    }

    fairness_checks = {
        "total_window_realizations_checked": 0,
        "total_budget_B_mismatches_M1_to_M4": 0,
        "event_budget_E_mismatches_M2_to_M4": 0,
        "non_event_paired_mismatches_M2_to_M4": 0,
        "special_or_padding_violations_total": 0,
        "duplicate_position_violations_total": 0,
    }

    for seed in seeds:
        shuffled_map = build_shuffled_map_from_parsed_docs(parsed_docs, base_seed=seed)

        # Accumulators for this seed
        m_stats = {
            m: {
                "elig": 0,
                "selected": 0,
                "ev": 0,
                "true_c": 0,
                "other_ev": 0,
                "partial": 0,
                "non_ev": 0,
                "shuf_c": 0,
                "comp_trigs": 0,
                "part_trigs": 0,
                "ev_cap_fb_wins": 0,
                "ev_cap_fb_toks": 0,
                "causal_fb_wins": 0,
                "causal_fb_toks": 0,
                "non_ev_fb_wins": 0,
                "budget_violations": 0,
                "spec_violations": 0,
                "corr_mask": 0,
                "corr_rand": 0,
                "corr_keep": 0,
                "trig_lens": [],
                "win_mask_rate": [],
                "win_ev_frac": [],
                "win_true_c_frac": [],
                "win_shuf_c_frac": [],
                "win_other_ev_frac": [],
                "win_non_ev_frac": [],
                "win_active": 0,
            }
            for m in MAIN_METHODS
        }

        jacc_m2_m3: List[float] = []
        jacc_m3_m4: List[float] = []
        jacc_m2_m4: List[float] = []
        ident_m2_m3 = 0
        ident_m3_m4 = 0
        ident_m2_m4 = 0
        ident_m2_m3_on_opp = 0
        ident_m3_m4_on_opp = 0
        opp_count = 0
        total_pairs = 0

        for exp_id in range(realizations_per_seed):
            for w in windows:
                shuf_eids = shuffled_map.get(w.doc_id, set())
                sels: Dict[str, MaskSelectionResult] = {}
                for m in MAIN_METHODS:
                    sel = select_targets_for_window(
                        window=w,
                        method=m,
                        base_seed=seed,
                        exposure_id=exp_id,
                        mlm_rate=mlm_rate,
                        event_budget_cap=event_budget_cap,
                        shuffled_causal_event_ids=shuf_eids if m == "M4" else shuf_eids,
                        share_non_event_samples=share_non_event_samples,
                    )
                    corr = apply_mlm_corruption(
                        input_ids=w.input_ids,
                        selected_positions=sel.selected_positions,
                        mask_token_id=mask_token_id,
                        valid_random_token_ids=valid_vocab,
                        base_seed=seed,
                        window_id=w.window_id,
                        exposure_id=exp_id,
                        mask_prob=mask_prob,
                        random_prob=random_prob,
                        keep_prob=keep_prob,
                    )
                    sels[m] = sel

                    # Verify zero violations
                    st = m_stats[m]
                    if len(sel.selected_positions) != sel.total_budget_B:
                        st["budget_violations"] += 1
                    if m in ("M2", "M3", "M4") and not sel.non_event_shortfall_fallback:
                        if len(sel.selected_event_positions) != sel.common_event_quota_E:
                            st["budget_violations"] += 1
                    for pos in sel.selected_positions:
                        if w.special_tokens_mask[pos] == 1 or w.input_ids[pos] in special_ids_set:
                            st["spec_violations"] += 1
                            fairness_checks["special_or_padding_violations_total"] += 1
                    if len(sel.selected_positions) != len(set(sel.selected_positions)):
                        fairness_checks["duplicate_position_violations_total"] += 1

                    st["elig"] += sel.num_eligible
                    n_sel = len(sel.selected_positions)
                    n_ev = sel.num_true_causal_tokens + sel.num_other_event_tokens
                    st["selected"] += n_sel
                    st["ev"] += n_ev
                    st["true_c"] += sel.num_true_causal_tokens
                    st["other_ev"] += sel.num_other_event_tokens
                    st["partial"] += sel.num_partial_event_tokens
                    st["non_ev"] += sel.num_non_event_tokens
                    st["shuf_c"] += sel.num_shuffled_participant_tokens
                    st["comp_trigs"] += sel.num_complete_triggers_selected
                    st["part_trigs"] += sel.num_partial_trigger_selections
                    if sel.event_cap_shortfall > 0:
                        st["ev_cap_fb_wins"] += 1
                        st["ev_cap_fb_toks"] += sel.event_cap_shortfall
                    if sel.causal_quota_shortfall > 0:
                        st["causal_fb_wins"] += 1
                        st["causal_fb_toks"] += sel.causal_quota_shortfall
                    if sel.non_event_shortfall_fallback:
                        st["non_ev_fb_wins"] += 1
                    st["corr_mask"] += corr.num_masked
                    st["corr_rand"] += corr.num_random
                    st["corr_keep"] += corr.num_kept
                    st["trig_lens"].extend(sel.selected_trigger_lengths)

                    if n_sel > 0:
                        st["win_active"] += 1
                        st["win_mask_rate"].append(n_sel / sel.num_eligible)
                        st["win_ev_frac"].append(n_ev / n_sel)
                        st["win_true_c_frac"].append(sel.num_true_causal_tokens / n_sel)
                        st["win_shuf_c_frac"].append(sel.num_shuffled_participant_tokens / n_sel)
                        st["win_other_ev_frac"].append(sel.num_other_event_tokens / n_sel)
                        st["win_non_ev_frac"].append(sel.num_non_event_tokens / n_sel)
                        if seed == seeds[0] and exp_id == 0:
                            plot_win_causal_frac[m].append(sel.num_true_causal_tokens / n_sel)
                            plot_win_event_frac[m].append(n_ev / n_sel)

                    # Secondary confound tracking (first realization per seed for compact speed & full coverage)
                    if exp_id == 0:
                        ca = confound_accum[m]
                        ca["trigger_lens"].extend(sel.selected_trigger_lengths)
                        ca["distinct_mentions_per_win"].append(len(sel.selected_mention_ids))
                        ca["distinct_events_per_win"].append(len(sel.selected_event_ids))
                        denom = max(1, len(w.input_ids) - 1)
                        for p in sel.selected_event_positions:
                            ca["rel_positions"].append(p / denom)
                            ca["event_tok_log_freqs"].append(math.log10(max(1, token_freq.get(w.input_ids[p], 1))))
                        for mid in sel.selected_mention_ids:
                            meta = mention_meta.get(mid)
                            if meta:
                                ca["event_types"][meta["event_type"]] += 1
                                ca["roles"][meta["causal_role"]] += 1
                                ca["rel_type_cats"][meta["rel_type_cat"]] += 1

                # Cross-method fairness assertions for this (seed, exp_id, window)
                fairness_checks["total_window_realizations_checked"] += 1
                Bs = {len(sels[m].selected_positions) for m in MAIN_METHODS}
                if len(Bs) != 1:
                    fairness_checks["total_budget_B_mismatches_M1_to_M4"] += 1
                Es = {len(sels[m].selected_event_positions) for m in ("M2", "M3", "M4")}
                if len(Es) != 1:
                    fairness_checks["event_budget_E_mismatches_M2_to_M4"] += 1
                if share_non_event_samples:
                    ne_sets = {sels[m].selected_non_event_positions for m in ("M2", "M3", "M4")}
                    if len(ne_sets) != 1:
                        fairness_checks["non_event_paired_mismatches_M2_to_M4"] += 1

                # Pairwise overlap / contrast
                e2 = set(sels["M2"].selected_event_positions)
                e3 = set(sels["M3"].selected_event_positions)
                e4 = set(sels["M4"].selected_event_positions)
                j23 = _jaccard(e2, e3)
                j34 = _jaccard(e3, e4)
                j24 = _jaccard(e2, e4)
                jacc_m2_m3.append(j23)
                jacc_m3_m4.append(j34)
                jacc_m2_m4.append(j24)
                total_pairs += 1
                if e2 == e3:
                    ident_m2_m3 += 1
                if e3 == e4:
                    ident_m3_m4 += 1
                if e2 == e4:
                    ident_m2_m4 += 1

                is_opp = win_opportunity_flags[w.window_id]
                if is_opp:
                    opp_count += 1
                    if e2 == e3:
                        ident_m2_m3_on_opp += 1
                    if e3 == e4:
                        ident_m3_m4_on_opp += 1

                if seed == seeds[0] and exp_id == 0:
                    plot_jaccard_m2_m3.append(j23)
                    plot_jaccard_m3_m4.append(j34)
                    b_cur = sels["M3"].total_budget_B
                    if b_cur > 0:
                        plot_delta_m3_m2_win.append(
                            (sels["M3"].num_true_causal_tokens - sels["M2"].num_true_causal_tokens) / b_cur
                        )
                        plot_delta_m3_m4_win.append(
                            (sels["M3"].num_true_causal_tokens - sels["M4"].num_true_causal_tokens) / b_cur
                        )

        # Summarize per-seed method metrics
        for m in MAIN_METHODS:
            st = m_stats[m]
            tot_sel = st["selected"]
            tot_ev = st["ev"]
            tot_trigs = st["comp_trigs"] + st["part_trigs"]
            tot_win_runs = len(windows) * realizations_per_seed
            # Chi-square test on 80/10/10 corruption
            obs_corr = [st["corr_mask"], st["corr_rand"], st["corr_keep"]]
            exp_corr = [tot_sel * mask_prob, tot_sel * random_prob, tot_sel * keep_prob]
            chi2_stat, chi2_p = stats.chisquare(obs_corr, f_exp=exp_corr) if tot_sel > 0 else (0.0, 1.0)

            per_seed_method_rows.append(
                {
                    "seed": seed,
                    "method": m,
                    "realizations_per_window": realizations_per_seed,
                    "num_window_runs": tot_win_runs,
                    "total_eligible_tokens": st["elig"],
                    "total_selected_targets": tot_sel,
                    "realized_masking_rate": tot_sel / st["elig"] if st["elig"] else 0.0,
                    "selected_event_tokens": tot_ev,
                    "selected_event_frac": tot_ev / tot_sel if tot_sel else 0.0,
                    "selected_true_causal_tokens": st["true_c"],
                    "selected_true_causal_frac": st["true_c"] / tot_sel if tot_sel else 0.0,
                    "selected_other_event_tokens": st["other_ev"],
                    "selected_other_event_frac": st["other_ev"] / tot_sel if tot_sel else 0.0,
                    "selected_partial_event_tokens": st["partial"],
                    "selected_partial_event_frac": st["partial"] / tot_sel if tot_sel else 0.0,
                    "selected_non_event_tokens": st["non_ev"],
                    "selected_non_event_frac": st["non_ev"] / tot_sel if tot_sel else 0.0,
                    "selected_shuffled_participant_tokens": st["shuf_c"],
                    "selected_shuffled_participant_frac": st["shuf_c"] / tot_sel if tot_sel else 0.0,
                    "true_causal_share_of_selected_events": st["true_c"] / tot_ev if tot_ev else 0.0,
                    "shuffled_share_of_selected_events": st["shuf_c"] / tot_ev if tot_ev else 0.0,
                    "complete_trigger_selection_rate": st["comp_trigs"] / tot_trigs if tot_trigs else 1.0,
                    "selected_trigger_len_mean": float(np.mean(st["trig_lens"])) if st["trig_lens"] else 0.0,
                    "selected_trigger_len_std": float(np.std(st["trig_lens"])) if st["trig_lens"] else 0.0,
                    "event_cap_fallback_win_frac": st["ev_cap_fb_wins"] / tot_win_runs if tot_win_runs else 0.0,
                    "event_cap_fallback_mean_toks": st["ev_cap_fb_toks"] / tot_win_runs if tot_win_runs else 0.0,
                    "causal_quota_fallback_win_frac": st["causal_fb_wins"] / tot_win_runs if tot_win_runs else 0.0,
                    "causal_quota_fallback_mean_toks": st["causal_fb_toks"] / tot_win_runs if tot_win_runs else 0.0,
                    "non_event_shortfall_fallback_wins": st["non_ev_fb_wins"],
                    "budget_violations": st["budget_violations"],
                    "special_or_padding_violations": st["spec_violations"],
                    "corr_mask_frac": st["corr_mask"] / tot_sel if tot_sel else 0.0,
                    "corr_random_frac": st["corr_rand"] / tot_sel if tot_sel else 0.0,
                    "corr_keep_frac": st["corr_keep"] / tot_sel if tot_sel else 0.0,
                    "corr_chi2_stat": float(chi2_stat),
                    "corr_chi2_pvalue": float(chi2_p),
                    # Per-window unweighted summaries
                    "win_mean_event_frac": float(np.mean(st["win_ev_frac"])) if st["win_ev_frac"] else 0.0,
                    "win_median_event_frac": float(np.median(st["win_ev_frac"])) if st["win_ev_frac"] else 0.0,
                    "win_mean_true_causal_frac": float(np.mean(st["win_true_c_frac"])) if st["win_true_c_frac"] else 0.0,
                    "win_median_true_causal_frac": float(np.median(st["win_true_c_frac"])) if st["win_true_c_frac"] else 0.0,
                    "win_std_true_causal_frac": float(np.std(st["win_true_c_frac"])) if st["win_true_c_frac"] else 0.0,
                    "win_mean_shuffled_frac": float(np.mean(st["win_shuf_c_frac"])) if st["win_shuf_c_frac"] else 0.0,
                }
            )

        # Contrast row for this seed
        s_by_m = {r["method"]: r for r in per_seed_method_rows if r["seed"] == seed}
        c1 = s_by_m["M1"]["selected_true_causal_frac"]
        c2 = s_by_m["M2"]["selected_true_causal_frac"]
        c3 = s_by_m["M3"]["selected_true_causal_frac"]
        c4 = s_by_m["M4"]["selected_true_causal_frac"]
        ev1 = s_by_m["M1"]["selected_event_frac"]
        ev2 = s_by_m["M2"]["selected_event_frac"]

        per_seed_contrast_rows.append(
            {
                "seed": seed,
                "m3_minus_m2_true_causal_pp": 100.0 * (c3 - c2),
                "m3_over_m2_causal_ratio": c3 / c2 if c2 else 0.0,
                "m3_minus_m4_true_causal_pp": 100.0 * (c3 - c4),
                "m3_over_m4_causal_ratio": c3 / c4 if c4 else 0.0,
                "m4_minus_m2_true_causal_pp": 100.0 * (c4 - c2),
                "m3_over_m1_causal_ratio": c3 / c1 if c1 else 0.0,
                "m2_minus_m1_event_pp": 100.0 * (ev2 - ev1),
                "m2_over_m1_event_ratio": ev2 / ev1 if ev1 else 0.0,
                "mean_jaccard_m2_m3_events": float(np.mean(jacc_m2_m3)),
                "median_jaccard_m2_m3_events": float(np.median(jacc_m2_m3)),
                "mean_jaccard_m3_m4_events": float(np.mean(jacc_m3_m4)),
                "median_jaccard_m3_m4_events": float(np.median(jacc_m3_m4)),
                "mean_jaccard_m2_m4_events": float(np.mean(jacc_m2_m4)),
                "frac_windows_m2_m3_identical_events": ident_m2_m3 / total_pairs,
                "frac_windows_m3_m4_identical_events": ident_m3_m4 / total_pairs,
                "frac_windows_m2_m4_identical_events": ident_m2_m4 / total_pairs,
                "frac_windows_causal_selection_opportunity": opp_count / total_pairs,
                "frac_opportunity_windows_m2_m3_identical": ident_m2_m3_on_opp / opp_count if opp_count else 0.0,
                "frac_opportunity_windows_m3_m4_identical": ident_m3_m4_on_opp / opp_count if opp_count else 0.0,
            }
        )

    # Aggregate across seeds (mean ± std)
    method_summary: Dict[str, Dict] = {}
    stage1_refs = {"M1": 0.0419, "M2": 0.1227, "M3": 0.2023, "M4": None}
    for m in MAIN_METHODS:
        rows_m = [r for r in per_seed_method_rows if r["method"] == m]
        agg_m: Dict[str, object] = {"method": m, "num_seeds": len(rows_m)}
        numeric_keys = [k for k in rows_m[0].keys() if k not in ("seed", "method")]
        for k in numeric_keys:
            vals = [r[k] for r in rows_m]
            agg_m[f"{k}_mean"] = float(np.mean(vals))
            agg_m[f"{k}_std"] = float(np.std(vals, ddof=0))
        if stage1_refs[m] is not None:
            agg_m["stage1_estimated_true_causal_frac"] = stage1_refs[m]
            agg_m["diff_vs_stage1_pp"] = 100.0 * (agg_m["selected_true_causal_frac_mean"] - stage1_refs[m])
        method_summary[m] = agg_m

    contrast_summary: Dict[str, float] = {}
    for k in per_seed_contrast_rows[0].keys():
        if k == "seed":
            continue
        vals = [r[k] for r in per_seed_contrast_rows]
        contrast_summary[f"{k}_mean"] = float(np.mean(vals))
        contrast_summary[f"{k}_std"] = float(np.std(vals, ddof=0))

    # Secondary confound summary
    confound_summary: Dict[str, Dict] = {}
    for m in MAIN_METHODS:
        ca = confound_accum[m]
        tot_roles = sum(ca["roles"].values())
        tot_relcats = sum(ca["rel_type_cats"].values())
        tot_types = sum(ca["event_types"].values())
        confound_summary[m] = {
            "trigger_len_dist": summarize_distribution(ca["trigger_lens"]),
            "pct_multisubword_triggers": (
                100.0 * sum(1 for x in ca["trigger_lens"] if x > 1) / len(ca["trigger_lens"])
                if ca["trigger_lens"]
                else 0.0
            ),
            "distinct_mentions_per_win": summarize_distribution(ca["distinct_mentions_per_win"]),
            "distinct_events_per_win": summarize_distribution(ca["distinct_events_per_win"]),
            "relative_window_position": summarize_distribution(ca["rel_positions"]),
            "event_token_log10_freq": summarize_distribution(ca["event_tok_log_freqs"]),
            "role_shares": {
                r: (ca["roles"][r] / tot_roles if tot_roles else 0.0)
                for r in ("source", "target", "both", "neither")
            },
            "relation_type_shares": {
                rc: (ca["rel_type_cats"][rc] / tot_relcats if tot_relcats else 0.0)
                for rc in ("cause_only", "precondition_only", "both_cause_and_precondition", "neither")
            },
            "top5_event_types": [
                {"event_type": et, "count": cnt, "share": cnt / tot_types if tot_types else 0.0}
                for et, cnt in ca["event_types"].most_common(5)
            ],
        }
    confound_summary["event_type_jsd_m2_vs_m3"] = _js_divergence(
        confound_accum["M2"]["event_types"], confound_accum["M3"]["event_types"]
    )
    confound_summary["event_type_jsd_m3_vs_m4"] = _js_divergence(
        confound_accum["M3"]["event_types"], confound_accum["M4"]["event_types"]
    )
    confound_summary["event_type_jsd_m2_vs_m4"] = _js_divergence(
        confound_accum["M2"]["event_types"], confound_accum["M4"]["event_types"]
    )

    # Optional diagnostic-only reproduction of original uncapped 50% policy (Section 9)
    uncapped_diag = None
    if include_uncapped_diagnostic:
        unc_m2_ev = unc_m2_c = unc_m3_ev = unc_m3_c = unc_tot_b = 0
        unc_jacc: List[float] = []
        unc_ident = 0
        unc_n = 0
        for exp_id in range(2):
            for w in windows:
                s2 = select_targets_for_window(w, "M2_UNCAPPED_DIAG", base_seed=seeds[0], exposure_id=exp_id, mlm_rate=mlm_rate)
                s3 = select_targets_for_window(w, "M3_UNCAPPED_DIAG", base_seed=seeds[0], exposure_id=exp_id, mlm_rate=mlm_rate)
                unc_tot_b += s2.total_budget_B
                unc_m2_ev += s2.num_true_causal_tokens + s2.num_other_event_tokens
                unc_m2_c += s2.num_true_causal_tokens
                unc_m3_ev += s3.num_true_causal_tokens + s3.num_other_event_tokens
                unc_m3_c += s3.num_true_causal_tokens
                e2 = set(s2.selected_event_positions)
                e3 = set(s3.selected_event_positions)
                unc_jacc.append(_jaccard(e2, e3))
                if e2 == e3:
                    unc_ident += 1
                unc_n += 1
        uncapped_diag = {
            "note": "Diagnostic-only reproduction of original uncapped 50% proposal (NOT a main training condition).",
            "seed": seeds[0],
            "realizations_per_window": 2,
            "m2_uncapped_event_frac": unc_m2_ev / unc_tot_b,
            "m2_uncapped_true_causal_frac": unc_m2_c / unc_tot_b,
            "m3_uncapped_event_frac": unc_m3_ev / unc_tot_b,
            "m3_uncapped_true_causal_frac": unc_m3_c / unc_tot_b,
            "m3_minus_m2_true_causal_pp": 100.0 * ((unc_m3_c - unc_m2_c) / unc_tot_b),
            "mean_jaccard_event_positions": float(np.mean(unc_jacc)),
            "frac_windows_identical_events": unc_ident / unc_n,
        }

    return {
        "per_seed_method_rows": per_seed_method_rows,
        "per_seed_contrast_rows": per_seed_contrast_rows,
        "method_summary": method_summary,
        "contrast_summary": contrast_summary,
        "fairness_checks": fairness_checks,
        "confound_summary": confound_summary,
        "uncapped_diagnostic": uncapped_diag,
        "plot_arrays": {
            "win_causal_frac": plot_win_causal_frac,
            "win_event_frac": plot_win_event_frac,
            "jaccard_m2_m3": plot_jaccard_m2_m3,
            "jaccard_m3_m4": plot_jaccard_m3_m4,
            "delta_m3_m2_win": plot_delta_m3_m2_win,
            "delta_m3_m4_win": plot_delta_m3_m4_win,
        },
    }


def run_event_budget_sensitivity(
    windows: Sequence[WindowMaskInput],
    parsed_docs: Sequence[ParsedDocument],
    caps: Sequence[float] = (0.15, 0.25, 0.35, 0.50),
    seeds: Sequence[int] = (42, 137, 2026),
    realizations_per_seed: int = 2,
    mlm_rate: float = 0.15,
    share_non_event_samples: bool = True,
) -> List[Dict]:
    """Section 10 train-only sensitivity audit across event-budget caps {15%, 25%, 35%, 50%}."""
    shuffled_by_seed = {
        s: build_shuffled_map_from_parsed_docs(parsed_docs, base_seed=s) for s in seeds
    }

    rows: List[Dict] = []
    for cap in caps:
        seed_metrics = []
        for s in seeds:
            smap = shuffled_by_seed[s]
            tot_B = 0
            ev_sum = {m: 0 for m in ("M2", "M3", "M4")}
            c_sum = {m: 0 for m in ("M2", "M3", "M4")}
            shuf_m4_sum = 0
            ev_fb_wins = 0
            c_fb_wins_m3 = 0
            ident_23 = 0
            ident_34 = 0
            jacc_23: List[float] = []
            jacc_34: List[float] = []
            n_runs = 0

            for exp_id in range(realizations_per_seed):
                for w in windows:
                    shuf_eids = smap.get(w.doc_id, set())
                    s2 = select_targets_for_window(w, "M2", s, exp_id, mlm_rate, cap, shuf_eids, share_non_event_samples)
                    s3 = select_targets_for_window(w, "M3", s, exp_id, mlm_rate, cap, shuf_eids, share_non_event_samples)
                    s4 = select_targets_for_window(w, "M4", s, exp_id, mlm_rate, cap, shuf_eids, share_non_event_samples)
                    assert len(s2.selected_event_positions) == len(s3.selected_event_positions) == len(s4.selected_event_positions)

                    tot_B += s2.total_budget_B
                    for m, sm in (("M2", s2), ("M3", s3), ("M4", s4)):
                        ev_sum[m] += sm.num_true_causal_tokens + sm.num_other_event_tokens
                        c_sum[m] += sm.num_true_causal_tokens
                    shuf_m4_sum += s4.num_shuffled_participant_tokens
                    if s3.event_cap_shortfall > 0:
                        ev_fb_wins += 1
                    if s3.causal_quota_shortfall > 0:
                        c_fb_wins_m3 += 1
                    e2 = set(s2.selected_event_positions)
                    e3 = set(s3.selected_event_positions)
                    e4 = set(s4.selected_event_positions)
                    if e2 == e3:
                        ident_23 += 1
                    if e3 == e4:
                        ident_34 += 1
                    jacc_23.append(_jaccard(e2, e3))
                    jacc_34.append(_jaccard(e3, e4))
                    n_runs += 1

            c2 = c_sum["M2"] / tot_B
            c3 = c_sum["M3"] / tot_B
            c4 = c_sum["M4"] / tot_B
            seed_metrics.append(
                {
                    "realized_event_frac": ev_sum["M3"] / tot_B,
                    "m2_true_causal_frac": c2,
                    "m3_true_causal_frac": c3,
                    "m4_true_causal_frac": c4,
                    "m4_shuffled_participant_frac": shuf_m4_sum / tot_B,
                    "m3_minus_m2_pp": 100.0 * (c3 - c2),
                    "m3_over_m2_ratio": c3 / c2 if c2 else 0.0,
                    "m3_minus_m4_pp": 100.0 * (c3 - c4),
                    "m3_over_m4_ratio": c3 / c4 if c4 else 0.0,
                    "event_cap_fallback_win_frac": ev_fb_wins / n_runs,
                    "m3_causal_fallback_win_frac": c_fb_wins_m3 / n_runs,
                    "frac_windows_m2_m3_identical": ident_23 / n_runs,
                    "frac_windows_m3_m4_identical": ident_34 / n_runs,
                    "mean_jaccard_m2_m3": float(np.mean(jacc_23)),
                    "mean_jaccard_m3_m4": float(np.mean(jacc_34)),
                }
            )

        agg: Dict[str, object] = {
            "event_budget_cap": cap,
            "event_budget_cap_pct": int(round(cap * 100)),
            "num_seeds": len(seeds),
            "realizations_per_seed": realizations_per_seed,
        }
        for k in seed_metrics[0].keys():
            vals = [sm[k] for sm in seed_metrics]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals, ddof=0))
        rows.append(agg)

    return rows


# ---------------------------------------------------------------------------
# Stage 2 Publication-Ready Figures (Section 15)
# ---------------------------------------------------------------------------

def plot_stage2_fig1_target_composition(audit: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 1: Stacked MLM target composition (true causal, other event, non-event) for M1-M4."""
    ms = audit["method_summary"]
    unc = audit.get("uncapped_diagnostic")

    methods = ["M1", "M2", "M3", "M4"]
    labels = [
        "M1\nRandom",
        "M2\nGeneric Event\n(25% cap)",
        "M3\nCausal-Guided\n(25% cap)",
        "M4\nShuffled Control\n(25% cap)",
    ]
    c_vals = [100.0 * ms[m]["selected_true_causal_frac_mean"] for m in methods]
    o_vals = [100.0 * ms[m]["selected_other_event_frac_mean"] for m in methods]
    ne_vals = [
        100.0 * (ms[m]["selected_non_event_frac_mean"] + ms[m]["selected_partial_event_frac_mean"])
        for m in methods
    ]

    if unc is not None:
        labels += ["M2 (Diag)\nUncapped", "M3 (Diag)\nUncapped 50%"]
        c_vals += [100.0 * unc["m2_uncapped_true_causal_frac"], 100.0 * unc["m3_uncapped_true_causal_frac"]]
        o_vals += [
            100.0 * (unc["m2_uncapped_event_frac"] - unc["m2_uncapped_true_causal_frac"]),
            100.0 * (unc["m3_uncapped_event_frac"] - unc["m3_uncapped_true_causal_frac"]),
        ]
        ne_vals += [
            100.0 * (1.0 - unc["m2_uncapped_event_frac"]),
            100.0 * (1.0 - unc["m3_uncapped_event_frac"]),
        ]

    fig, ax = plt.subplots(figsize=(10.8, 4.4))
    x = np.arange(len(labels))
    w = 0.56
    b1 = ax.bar(x, c_vals, width=w, color=PALETTE["M3"], label="True Causal Trigger Targets")
    b2 = ax.bar(x, o_vals, width=w, bottom=c_vals, color=PALETTE["light_blue"], label="Other Event Trigger Targets")
    b3 = ax.bar(
        x,
        ne_vals,
        width=w,
        bottom=[a + b for a, b in zip(c_vals, o_vals)],
        color=PALETTE["light_gray"],
        label="Non-Event Targets",
    )

    if unc is not None:
        ax.axvline(3.5, color=PALETTE["navy"], linestyle="--", linewidth=1.3, alpha=0.8)
        ax.text(1.5, 104, "Primary Controlled Conditions (L=512, 15% MLM)", ha="center", fontsize=9.5, fontweight="bold", color=PALETTE["navy"])
        ax.text(4.5, 104, "Legacy Uncapped\nDiagnostic", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["crimson"])

    for i, (cv, ov, nv) in enumerate(zip(c_vals, o_vals, ne_vals)):
        if cv >= 3.5:
            ax.text(i, cv / 2, f"{cv:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
        if ov >= 3.5:
            ax.text(i, cv + ov / 2, f"{ov:.1f}%", ha="center", va="center", color="#1b263b", fontweight="bold", fontsize=8.5)
        ax.text(i, cv + ov + nv / 2, f"{nv:.1f}%", ha="center", va="center", color="#333333", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Share of Realized MLM Prediction Targets (%)")
    ax.set_ylim(0, 114)
    ax.set_title("Realized MLM Target Composition Across Policies (MAVEN-ERE Train, 3 Seeds × 5 Realizations)")
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig1_target_composition")


def plot_stage2_fig2_event_budget_parity(audit: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 2: Realized event-token budget parity across M2-M4 and per-window distribution."""
    ms = audit["method_summary"]
    pa = audit["plot_arrays"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.1))

    # Panel A: Exact parity bar chart (corpus-weighted event share + true causal vs shuffled sub-bars)
    ax = axes[0]
    methods = ["M1", "M2", "M3", "M4"]
    ev_means = [100.0 * ms[m]["selected_event_frac_mean"] for m in methods]
    ev_stds = [100.0 * ms[m]["selected_event_frac_std"] for m in methods]
    x = np.arange(len(methods))
    bars = ax.bar(
        x,
        ev_means,
        yerr=ev_stds,
        capsize=4,
        width=0.52,
        color=[PALETTE[m] for m in methods],
        alpha=0.9,
    )
    ax.axhline(25.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label="Nominal 25% Event Cap")
    ax.axhline(24.86, color=PALETTE["navy"], linestyle=":", linewidth=1.3, label="Stage 1 Est. (24.86%)")
    for bar, v in zip(bars, ev_means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["M1\nRandom", "M2\nEvent", "M3\nCausal", "M4\nShuffled"])
    ax.set_ylabel("Realized Event-Token Share of MLM Targets (%)")
    ax.set_ylim(0, 31)
    ax.set_title("(a) Exact Event-Budget Parity (M2 = M3 = M4)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    # Panel B: Per-window realized event fraction distribution for M1 vs shared M2/M3/M4
    ax = axes[1]
    ev_m1 = np.asarray(pa["win_event_frac"]["M1"]) * 100.0
    ev_m3 = np.asarray(pa["win_event_frac"]["M3"]) * 100.0
    ax.hist(ev_m1, bins=25, range=(0, 35), alpha=0.55, color=PALETTE["M1"], label=f"M1 (mean {ev_m1.mean():.1f}%)")
    ax.hist(ev_m3, bins=25, range=(0, 35), alpha=0.72, color=PALETTE["M2"], label=f"M2 = M3 = M4 (mean {ev_m3.mean():.1f}%)")
    ax.axvline(25.0, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, label="25% Cap")
    ax.set_xlabel("Per-Window Realized Event Share of MLM Targets (%)")
    ax.set_ylabel("Number of Windows (N=2,988)")
    ax.set_title("(b) Per-Window Event-Target Distribution")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig2_event_budget_parity")


def plot_stage2_fig3_causal_enrichment_seeds(audit: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 3: True causal-target enrichment across methods and all 3 seeds vs Stage 1 estimates."""
    rows = audit["per_seed_method_rows"]
    seeds = sorted({r["seed"] for r in rows})
    methods = ["M1", "M2", "M3", "M4"]
    stage1_est = {"M1": 4.19, "M2": 12.27, "M3": 20.23}

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))

    # Panel A: Grouped bar across seeds for M1-M4 (+ M4 shuffled participant diamond)
    ax = axes[0]
    x = np.arange(len(methods))
    w = 0.24
    seed_colors = [PALETTE["light_blue"], PALETTE["M2"], PALETTE["navy"]]
    for si, s in enumerate(seeds):
        vals = [
            100.0 * next(r["selected_true_causal_frac"] for r in rows if r["seed"] == s and r["method"] == m)
            for m in methods
        ]
        ax.bar(x + (si - 1) * w, vals, width=w, color=seed_colors[si], label=f"Seed {s}")

    # Overlay Stage 1 estimates
    for mi, m in enumerate(methods):
        if m in stage1_est:
            ax.scatter(
                [mi],
                [stage1_est[m]],
                color=PALETTE["crimson"],
                marker="*",
                s=110,
                zorder=6,
                label="Stage 1 Estimate" if mi == 0 else None,
            )
    # Overlay M4 shuffled-participant selection
    m4_shuf = 100.0 * audit["method_summary"]["M4"]["selected_shuffled_participant_frac_mean"]
    ax.scatter(
        [3],
        [m4_shuf],
        color=PALETTE["M3"],
        marker="D",
        s=75,
        zorder=6,
        label=f"M4 Shuffled Target ({m4_shuf:.1f}%)",
    )
    # Annotate method mean above bars
    for mi, m in enumerate(methods):
        mean_v = 100.0 * audit["method_summary"][m]["selected_true_causal_frac_mean"]
        std_v = 100.0 * audit["method_summary"][m]["selected_true_causal_frac_std"]
        ax.text(mi, mean_v + 0.9, f"{mean_v:.2f}%\n(±{std_v:.2f})", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["M1\nRandom", "M2\nGeneric Event", "M3\nCausal-Guided", "M4\nShuffled Control"])
    ax.set_ylabel("True Causal Share of MLM Targets (%)")
    ax.set_ylim(0, 26.5)
    ax.set_title("(a) True Causal-Target Enrichment Across Seeds")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8, ncol=2)

    # Panel B: Share of selected EVENT tokens that are true causal participants
    ax = axes[1]
    ev_c_means = [100.0 * audit["method_summary"][m]["true_causal_share_of_selected_events_mean"] for m in methods]
    ev_c_stds = [100.0 * audit["method_summary"][m]["true_causal_share_of_selected_events_std"] for m in methods]
    bars = ax.bar(x, ev_c_means, yerr=ev_c_stds, capsize=4, width=0.52, color=[PALETTE[m] for m in methods])
    ax.axhline(49.50, color=PALETTE["navy"], linestyle="--", linewidth=1.2, label="Corpus Causal Event Base Rate (49.5%)")
    for bar, v in zip(bars, ev_c_means):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.4, f"{v:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["M1\nRandom", "M2\nGeneric Event", "M3\nCausal-Guided", "M4\nShuffled Control"])
    ax.set_ylabel("True Causal Share of Selected Event Targets (%)")
    ax.set_ylim(0, 96)
    ax.set_title("(b) Causal Concentration Inside Event Targets")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig3_causal_enrichment_seeds")


def plot_stage2_fig4_sensitivity(sens_rows: Sequence[Dict], out_dir: Path) -> Dict[str, str]:
    """Figure 4: Event-budget cap sensitivity (15%, 25%, 35%, 50%) vs separation and collapse."""
    caps = [r["event_budget_cap_pct"] for r in sens_rows]
    m2_c = [100.0 * r["m2_true_causal_frac_mean"] for r in sens_rows]
    m3_c = [100.0 * r["m3_true_causal_frac_mean"] for r in sens_rows]
    m4_c = [100.0 * r["m4_true_causal_frac_mean"] for r in sens_rows]
    d32 = [r["m3_minus_m2_pp_mean"] for r in sens_rows]
    d34 = [r["m3_minus_m4_pp_mean"] for r in sens_rows]
    c_fb = [100.0 * r["m3_causal_fallback_win_frac_mean"] for r in sens_rows]
    id23 = [100.0 * r["frac_windows_m2_m3_identical_mean"] for r in sens_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))

    # Panel A: True causal selection & M3-M2 / M3-M4 separation
    ax = axes[0]
    ax.plot(caps, m3_c, "-o", color=PALETTE["M3"], linewidth=2.2, label="M3 Causal-Guided (%)")
    ax.plot(caps, m4_c, "--^", color=PALETTE["M4"], linewidth=1.9, label="M4 Shuffled Control (%)")
    ax.plot(caps, m2_c, "-s", color=PALETTE["M2"], linewidth=2.0, label="M2 Generic Event (%)")
    ax.fill_between(caps, m2_c, m3_c, color=PALETTE["M3"], alpha=0.14, label="M3 − M2 Gap")
    ax.axvline(25, color=PALETTE["navy"], linestyle=":", linewidth=1.5, label="Primary Cap (25%)")
    for c_x, y3, gap in zip(caps, m3_c, d32):
        ax.text(c_x, y3 + 1.0, f"+{gap:.1f}pp", ha="center", fontsize=8.3, fontweight="bold", color=PALETTE["M3"])
    ax.set_xticks(caps)
    ax.set_xticklabels([f"{c}%" for c in caps])
    ax.set_xlabel("Shared Event-Target Budget Cap (% of MLM Targets)")
    ax.set_ylabel("True Causal Share of MLM Targets (%)")
    ax.set_ylim(0, 32)
    ax.set_title("(a) True Causal Enrichment & M3−M2 Separation")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0)

    # Panel B: Separation (pp) vs Fallback & Collapse Trade-off
    ax = axes[1]
    ax.plot(caps, c_fb, "-o", color=PALETTE["crimson"], linewidth=2.1, label="M3 Causal Fallback Windows (%)")
    ax.plot(caps, id23, "--s", color=PALETTE["purple"], linewidth=2.0, label="M2 == M3 Identical Event Windows (%)")
    ax.axvline(25, color=PALETTE["navy"], linestyle=":", linewidth=1.5)
    ax.set_xticks(caps)
    ax.set_xticklabels([f"{c}%" for c in caps])
    ax.set_xlabel("Shared Event-Target Budget Cap (% of MLM Targets)")
    ax.set_ylabel("Fraction of Windows (%)")
    ax.set_ylim(0, 102)
    ax.set_title("(b) Fallback & Policy Collapse vs. Event Cap")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)
    ax2.plot(caps, d32, "-D", color=PALETTE["M3"], linewidth=2.0, label="M3 − M2 Separation (pp)")
    ax2.plot(caps, d34, ":D", color=PALETTE["M4"], linewidth=2.0, label="M3 − M4 Separation (pp)")
    ax2.set_ylabel("True Causal Separation (percentage points)", color=PALETTE["M3"])
    ax2.set_ylim(0, 10.5)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig4_event_budget_sensitivity")


def plot_stage2_fig5_overlap_and_contrast(audit: Dict, out_dir: Path) -> Dict[str, str]:
    """Figure 5: Per-window Jaccard overlap, causal contrast distribution, and role selection."""
    pa = audit["plot_arrays"]
    conf = audit["confound_summary"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.1))

    # Panel A: Per-window Jaccard similarity of selected event positions
    ax = axes[0]
    j23 = np.asarray(pa["jaccard_m2_m3"])
    j34 = np.asarray(pa["jaccard_m3_m4"])
    ax.hist(j23, bins=20, range=(0, 1), alpha=0.65, color=PALETTE["M2"], label=f"M2 vs M3 (mean {j23.mean():.2f})")
    ax.hist(j34, bins=20, range=(0, 1), alpha=0.55, color=PALETTE["M4"], label=f"M3 vs M4 (mean {j34.mean():.2f})")
    ax.set_xlabel("Event-Position Jaccard Similarity")
    ax.set_ylabel("Number of Windows (N=2,988)")
    ax.set_title("(a) Event-Selection Overlap per Window")
    ax.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    # Panel B: Per-window causal target contrast (M3 - M2 and M3 - M4 in pp of MLM budget)
    ax = axes[1]
    d32 = np.asarray(pa["delta_m3_m2_win"]) * 100.0
    d34 = np.asarray(pa["delta_m3_m4_win"]) * 100.0
    ax.hist(d32, bins=25, range=(-10, 30), alpha=0.68, color=PALETTE["M3"], label=f"M3 − M2 (mean +{d32.mean():.1f}pp)")
    ax.hist(d34, bins=25, range=(-10, 30), alpha=0.52, color=PALETTE["M4"], label=f"M3 − M4 (mean +{d34.mean():.1f}pp)")
    ax.axvline(0.0, color=PALETTE["navy"], linestyle="--", linewidth=1.2)
    ax.set_xlabel("Per-Window True Causal Gain (pp of MLM Budget)")
    ax.set_ylabel("Number of Windows")
    ax.set_title("(b) Per-Window Causal Selection Gain")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.2)

    # Panel C: Role composition of selected event mentions across M1-M4
    ax = axes[2]
    methods = ["M1", "M2", "M3", "M4"]
    roles = ["source", "target", "both", "neither"]
    role_colors = [PALETTE["M4"], PALETTE["M2"], PALETTE["M3"], PALETTE["light_gray"]]
    role_labels = ["Source only", "Target only", "Both", "Neither"]
    x = np.arange(len(methods))
    bottom = np.zeros(len(methods))
    for r, col, lbl in zip(roles, role_colors, role_labels):
        vals = np.array([100.0 * conf[m]["role_shares"][r] for m in methods])
        ax.bar(x, vals, width=0.55, bottom=bottom, color=col, label=lbl)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Share of Selected Event Mentions (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(c) Causal Roles of Selected Event Mentions")
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    fig.tight_layout()
    return _save_fig(fig, out_dir, "fig5_policy_overlap_contrast")


# ---------------------------------------------------------------------------
# Curated Real Side-by-Side M1-M4 Masking Examples (Section 15)
# ---------------------------------------------------------------------------

def _render_corrupted_excerpt(
    orig_ids: Sequence[int],
    corrupted_ids: Sequence[int],
    labels: Sequence[int],
    actions: Dict[int, str],
    tokenizer: PreTrainedTokenizerBase,
) -> str:
    """Create a human-readable annotated string highlighting <mask>, [RAND:...], and [KEEP:...]."""
    orig_toks = tokenizer.convert_ids_to_tokens(list(orig_ids))
    corr_toks = tokenizer.convert_ids_to_tokens(list(corrupted_ids))
    pieces: List[str] = []
    for i, (ot, ct) in enumerate(zip(orig_toks, corr_toks)):
        if i in actions:
            act = actions[i]
            clean_o = ot.replace("Ġ", "")
            clean_c = ct.replace("Ġ", "")
            if act == "mask":
                pieces.append(f"[MASK:{clean_o}]")
            elif act == "random":
                pieces.append(f"[RAND:{clean_c}<-{clean_o}]")
            else:
                pieces.append(f"[KEEP:{clean_o}]")
        else:
            if ot in ("<s>", "</s>"):
                pieces.append(ot)
            else:
                pieces.append(ot.replace("Ġ", " "))
    return "".join(pieces).strip()


def extract_real_masking_examples(
    windows: Sequence[WindowMaskInput],
    parsed_docs: Sequence[ParsedDocument],
    tokenizer: PreTrainedTokenizerBase,
    base_seed: int = 42,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
) -> List[Dict]:
    """Select 4 real MAVEN-ERE training windows comparing M1, M2, M3, and M4 side-by-side."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    shuffled_map = build_shuffled_map_from_parsed_docs(parsed_docs, base_seed=base_seed)
    valid_vocab = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)
    mask_token_id = int(tokenizer.mask_token_id)

    def _build_record(category: str, description: str, w: WindowMaskInput) -> Dict:
        doc = doc_by_id[w.doc_id]
        shuf_eids = shuffled_map.get(w.doc_id, set())
        orig_toks = tokenizer.convert_ids_to_tokens(w.input_ids)
        method_outputs: Dict[str, Dict] = {}

        for m in MAIN_METHODS:
            sel = select_targets_for_window(
                w,
                method=m,
                base_seed=base_seed,
                exposure_id=0,
                mlm_rate=mlm_rate,
                event_budget_cap=event_budget_cap,
                shuffled_causal_event_ids=shuf_eids,
                share_non_event_samples=True,
            )
            corr = apply_mlm_corruption(
                w.input_ids,
                sel.selected_positions,
                mask_token_id,
                valid_vocab,
                base_seed=base_seed,
                window_id=w.window_id,
                exposure_id=0,
            )
            method_outputs[m] = {
                "total_budget_B": sel.total_budget_B,
                "common_event_quota_E": sel.common_event_quota_E,
                "selected_positions": list(sel.selected_positions),
                "selected_event_positions": list(sel.selected_event_positions),
                "selected_non_event_positions": list(sel.selected_non_event_positions),
                "selected_event_tokens": [orig_toks[p] for p in sel.selected_event_positions],
                "selected_mention_ids": list(sel.selected_mention_ids),
                "num_event_tokens": sel.num_true_causal_tokens + sel.num_other_event_tokens,
                "num_true_causal_tokens": sel.num_true_causal_tokens,
                "num_other_event_tokens": sel.num_other_event_tokens,
                "num_non_event_tokens": sel.num_non_event_tokens,
                "num_shuffled_participant_tokens": sel.num_shuffled_participant_tokens,
                "corruption_counts": {
                    "mask": corr.num_masked,
                    "random": corr.num_random,
                    "keep": corr.num_kept,
                },
                "corrupted_decoded_text": tokenizer.decode(corr.corrupted_input_ids, skip_special_tokens=False),
                "annotated_corruption_view": _render_corrupted_excerpt(
                    w.input_ids, corr.corrupted_input_ids, corr.labels, corr.actions_by_position, tokenizer
                ),
            }

        return {
            "source": "real_maven_ere_train_split",
            "seed": base_seed,
            "exposure_id": 0,
            "category": category,
            "description": description,
            "doc_id": w.doc_id,
            "title": doc.title,
            "window_id": w.window_id,
            "seq_len": len(w.input_ids),
            "num_eligible_tokens": len(w.eligible_positions),
            "original_text": tokenizer.decode(w.input_ids, skip_special_tokens=True),
            "event_triggers": [
                {
                    "mention_id": m.mention_id,
                    "event_id": m.event_id,
                    "trigger_word": m.trigger_word,
                    "window_subword_span": list(m.window_subword_span),
                    "tokens": [orig_toks[p] for p in m.positions],
                    "is_true_causal": m.is_true_causal,
                    "causal_role": m.causal_role,
                    "is_m4_shuffled_participant": m.event_id in shuf_eids,
                }
                for m in w.complete_mentions
            ],
            "methods": method_outputs,
        }

    examples: List[Dict] = []
    used: Set[str] = set()

    # 1. Strong contrast example (M3 selects strictly more true causal than M2 and M4, compact readable doc)
    for w in windows:
        if not (120 <= len(w.input_ids) <= 260) or w.doc_id in used:
            continue
        shuf_eids = shuffled_map.get(w.doc_id, set())
        s2 = select_targets_for_window(w, "M2", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
        s3 = select_targets_for_window(w, "M3", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
        s4 = select_targets_for_window(w, "M4", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
        if s3.common_event_quota_E >= 5 and s3.num_true_causal_tokens >= s2.num_true_causal_tokens + 3 and s3.num_true_causal_tokens >= s4.num_true_causal_tokens + 2:
            examples.append(
                _build_record(
                    "strong_causal_contrast",
                    "Readable single-window document where M2, M3, and M4 select the exact same event quota E "
                    "and identical non-event background tokens, while M3 concentrates heavily on true causal triggers "
                    "compared to M2 (generic event) and M4 (shuffled event control).",
                    w,
                )
            )
            used.add(w.doc_id)
            break

    # 2. Multi-subword / multi-word trigger contrast example
    for w in windows:
        if not (140 <= len(w.input_ids) <= 320) or w.doc_id in used:
            continue
        shuf_eids = shuffled_map.get(w.doc_id, set())
        s2 = select_targets_for_window(w, "M2", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
        s3 = select_targets_for_window(w, "M3", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
        has_multi_c = any(len(m.positions) >= 2 and m.is_true_causal and m.mention_id in s3.selected_mention_ids for m in w.complete_mentions)
        if has_multi_c and s3.num_true_causal_tokens >= s2.num_true_causal_tokens + 2:
            examples.append(
                _build_record(
                    "multisubword_complete_span_contrast",
                    "Window demonstrating complete multi-subword causal trigger selection under M3 "
                    "with exact event-budget parity across M2, M3, and M4.",
                    w,
                )
            )
            used.add(w.doc_id)
            break

    # 3. Limited-event collapse example (available event tokens <= E -> M2, M3, M4 identical!)
    for w in windows:
        if not (120 <= len(w.input_ids) <= 280) or w.doc_id in used:
            continue
        B, R, E = compute_common_event_quota(w, mlm_rate, event_budget_cap)
        if 2 <= len(w.all_event_positions) <= R and len(w.causal_event_positions) > 0 and len(w.other_event_positions) > 0:
            shuf_eids = shuffled_map.get(w.doc_id, set())
            s2 = select_targets_for_window(w, "M2", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
            s3 = select_targets_for_window(w, "M3", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
            s4 = select_targets_for_window(w, "M4", base_seed, 0, mlm_rate, event_budget_cap, shuf_eids, True)
            if s2.selected_event_positions == s3.selected_event_positions == s4.selected_event_positions:
                examples.append(
                    _build_record(
                        "limited_event_availability_collapse",
                        "Window with fewer total event tokens than nominal cap R: all three event-aware methods "
                        "(M2, M3, M4) naturally select the exact same complete event triggers and fall back identically.",
                        w,
                    )
                )
                used.add(w.doc_id)
                break

    # 4. Degenerate all-causal document example (k == N_events -> M3 == M4 naturally!)
    for w in windows:
        if not (120 <= len(w.input_ids) <= 320) or w.doc_id in used:
            continue
        doc = doc_by_id[w.doc_id]
        if len(doc.events) >= 6 and all(e.is_causal_participant for e in doc.events.values()):
            examples.append(
                _build_record(
                    "degenerate_all_causal_document",
                    "Document where 100% of annotated events are causal participants: event-level shuffling "
                    "preserves all labels naturally, so M2, M3, and M4 all draw from 100% causal triggers.",
                    w,
                )
            )
            used.add(w.doc_id)
            break

    return examples
