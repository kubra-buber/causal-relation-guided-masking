"""Stage 11 statistical aggregation, paired bootstraps with Holm-Bonferroni, probes, and diagnostics."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from src.dataset import ParsedDocument, load_parsed_documents
from src.diagnostic_probes import (
    _aggregate_event_level_embeddings,
    _best_f1_and_at_05,
    _build_pair_subset_indices,
    _exact_auroc,
    _extract_split_layer_mention_embeddings,
    _materialize_pair_features,
    fit_l2_logistic_regression,
)
from src.downstream_dataset import GoldEventPair, load_downstream_jsonl_items, load_gold_event_pairs
from src.downstream_trainer import load_predictions_jsonl
from src.evaluation import (
    EventPairPrediction,
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
)
from src.representation_analysis import (
    _load_encoder_only,
    extract_all_layer_representations,
    paired_representation_metrics,
    prepare_unmasked_windows_for_repr,
)
from src.stage10_evaluation import (
    compute_all_paired_bootstraps_fast,
    compute_min_trigger_word_distance,
    evaluate_locked_event_predictions,
    holm_bonferroni_adjust,
)
from src.stage11_trainer import _cleanup_cuda


def enrich_stage11_downstream_row_with_distance(
    row: Dict[str, object],
    pred_path: Path,
    dev_gold: Sequence[GoldEventPair],
    dev_parsed: Sequence[ParsedDocument],
) -> Tuple[Dict[str, object], Dict[Tuple[str, str, str], EventPairPrediction]]:
    """Load saved dev predictions, aggregate to event pairs, and add trigger-distance recall strata."""
    mpreds = load_predictions_jsonl(pred_path)
    agg = aggregate_mention_predictions_to_event_pairs(mpreds, aggregation="mean_logit")
    thr = float(row["threshold"])
    ev = evaluate_locked_event_predictions(agg, dev_gold, dev_parsed, threshold=thr)
    enriched = dict(row)
    enriched["dist_near_0_15_recall"] = float(ev["dist_near_0_15_recall"])
    enriched["dist_mid_16_60_recall"] = float(ev["dist_mid_16_60_recall"])
    enriched["dist_far_61_plus_recall"] = float(ev["dist_far_61_plus_recall"])
    enriched["both_directions_pred_pos"] = int(ev["both_directions_pred_pos"])
    return enriched, agg


def aggregate_stage11_downstream(
    downstream_rows: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Aggregate per-seed metrics by (regime_tag, mode, condition)."""
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for r in downstream_rows:
        grouped[(str(r["regime_tag"]), str(r["mode"]), str(r["condition"]))].append(r)

    metrics = [
        "e2e_f1",
        "e2e_ap",
        "e2e_precision",
        "e2e_recall",
        "e2e_f1_thr05",
        "cand_f1",
        "cand_ap",
        "participant_matched_ap",
        "participant_matched_f1",
        "participant_matched_auroc",
        "dir_rank_acc",
        "reverse_fpr",
        "group0_fpr",
        "group1_fpr",
        "group2_fpr",
        "cause_recall",
        "precond_recall",
        "within_sent_recall",
        "cross_sent_recall",
        "dist_near_0_15_recall",
        "dist_mid_16_60_recall",
        "dist_far_61_plus_recall",
    ]
    out: List[Dict[str, object]] = []
    for (reg, mode, cond), rs in sorted(grouped.items()):
        rs_s = sorted(rs, key=lambda x: int(x["seed"]))
        row: Dict[str, object] = {
            "regime_tag": reg,
            "mode": mode,
            "condition": cond,
            "num_seeds": len(rs_s),
            "seeds": ",".join(str(int(x["seed"])) for x in rs_s),
            "epochs_by_seed": ",".join(str(int(x["best_epoch"])) for x in rs_s),
            "thresholds_by_seed": ",".join(f"{float(x['threshold']):.2f}" for x in rs_s),
        }
        for m in metrics:
            if m not in rs_s[0]:
                continue
            vals = np.array([float(x[m]) * 100.0 for x in rs_s], dtype=np.float64)
            row[f"{m}_mean_pct"] = round(float(np.mean(vals)), 4)
            row[f"{m}_std_pp"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
            row[f"{m}_min_pct"] = round(float(np.min(vals)), 4)
            row[f"{m}_max_pct"] = round(float(np.max(vals)), 4)
        out.append(row)
    return out


def compute_stage11_paired_differences_and_bootstraps(
    downstream_rows: Sequence[Dict[str, object]],
    agg_by_run_key: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]],
    dev_gold: Sequence[GoldEventPair],
    seeds: Sequence[int] = (42, 137, 2026),
    num_resamples: int = 2000,
    bootstrap_seed: int = 42,
    num_workers: int = 4,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Compute paired seed differences & exact 2,000-resample paired document bootstraps across all regimes."""
    # Map (regime_tag, mode, condition, seed) -> row & agg
    row_map: Dict[Tuple[str, str, str, int], Dict[str, object]] = {}
    for r in downstream_rows:
        row_map[(str(r["regime_tag"]), str(r["mode"]), str(r["condition"]), int(r["seed"]))] = r

    # Prepare regime contrast specifications
    # Note: for budget_matched_25pct, M2 at 25% comes from reduced_25pct_after_full (same 25% downstream data, 0% aux!)
    regime_specs = [
        (
            "full_100pct",
            [("M7", "full_100pct", "M2", "full_100pct", "primary"),
             ("M7", "full_100pct", "M8", "full_100pct", "primary"),
             ("M8", "full_100pct", "M2", "full_100pct", "secondary")],
        ),
        (
            "reduced_25pct_after_full",
            [("M7", "reduced_25pct_after_full", "M2", "reduced_25pct_after_full", "primary"),
             ("M7", "reduced_25pct_after_full", "M8", "reduced_25pct_after_full", "primary"),
             ("M8", "reduced_25pct_after_full", "M2", "reduced_25pct_after_full", "secondary")],
        ),
        (
            "reduced_10pct_after_full",
            [("M7", "reduced_10pct_after_full", "M2", "reduced_10pct_after_full", "primary"),
             ("M7", "reduced_10pct_after_full", "M8", "reduced_10pct_after_full", "primary"),
             ("M8", "reduced_10pct_after_full", "M2", "reduced_10pct_after_full", "secondary")],
        ),
        (
            "budget_matched_25pct",
            [("M7_25pct", "budget_matched_25pct", "M2", "reduced_25pct_after_full", "primary"),
             ("M7_25pct", "budget_matched_25pct", "M8_25pct", "budget_matched_25pct", "primary"),
             ("M8_25pct", "budget_matched_25pct", "M2", "reduced_25pct_after_full", "secondary")],
        ),
    ]

    paired_rows: List[Dict[str, object]] = []
    boot_rows: List[Dict[str, object]] = []

    for reg_name, comps in regime_specs:
        # Build flat agg_by_key & thresholds_by_key keyed by "{mode}_{reg_name}_{cond}_s{seed}"
        sub_agg: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]] = {}
        sub_thr: Dict[str, float] = {}
        prim_pairs: List[List[str]] = []
        sec_pairs: List[List[str]] = []

        for cb, rb_reg, ca, ra_reg, fam in comps:
            if fam == "primary":
                prim_pairs.append([cb, ca])
            else:
                sec_pairs.append([cb, ca])

            for mode in ("frozen", "finetuned"):
                f1_diffs, ap_diffs, pm_diffs, dir_diffs, used_s = [], [], [], [], []
                for s in seeds:
                    r_b = row_map.get((rb_reg, mode, cb, int(s)))
                    r_a = row_map.get((ra_reg, mode, ca, int(s)))
                    if r_b is None or r_a is None:
                        continue
                    used_s.append(int(s))
                    f1_diffs.append((float(r_b["e2e_f1"]) - float(r_a["e2e_f1"])) * 100.0)
                    ap_diffs.append((float(r_b["e2e_ap"]) - float(r_a["e2e_ap"])) * 100.0)
                    pm_diffs.append((float(r_b["participant_matched_ap"]) - float(r_a["participant_matched_ap"])) * 100.0)
                    dir_diffs.append((float(r_b["dir_rank_acc"]) - float(r_a["dir_rank_acc"])) * 100.0)

                    kb_orig = f"{rb_reg}_{mode}_{cb}_s{int(s)}"
                    ka_orig = f"{ra_reg}_{mode}_{ca}_s{int(s)}"
                    sub_agg[f"{mode}_{reg_name}_{cb}_s{int(s)}"] = agg_by_run_key[kb_orig]
                    sub_thr[f"{mode}_{reg_name}_{cb}_s{int(s)}"] = float(r_b["threshold"])
                    sub_agg[f"{mode}_{reg_name}_{ca}_s{int(s)}"] = agg_by_run_key[ka_orig]
                    sub_thr[f"{mode}_{reg_name}_{ca}_s{int(s)}"] = float(r_a["threshold"])

                if not f1_diffs:
                    continue
                f1_a = np.array(f1_diffs, dtype=np.float64)
                ap_a = np.array(ap_diffs, dtype=np.float64)
                pm_a = np.array(pm_diffs, dtype=np.float64)
                dr_a = np.array(dir_diffs, dtype=np.float64)
                prow: Dict[str, object] = {
                    "regime_tag": reg_name,
                    "mode": mode,
                    "family": fam,
                    "comparison": f"{cb} - {ca}",
                    "cond_b": cb,
                    "cond_a": ca,
                    "num_seeds": len(used_s),
                    "f1_mean_diff_pp": round(float(np.mean(f1_a)), 4),
                    "f1_std_diff_pp": round(float(np.std(f1_a, ddof=1)) if len(f1_a) > 1 else 0.0, 4),
                    "f1_min_diff_pp": round(float(np.min(f1_a)), 4),
                    "f1_max_diff_pp": round(float(np.max(f1_a)), 4),
                    "f1_seeds_favoring_b": int(np.sum(f1_a > 0.0)),
                    "ap_mean_diff_pp": round(float(np.mean(ap_a)), 4),
                    "ap_std_diff_pp": round(float(np.std(ap_a, ddof=1)) if len(ap_a) > 1 else 0.0, 4),
                    "ap_min_diff_pp": round(float(np.min(ap_a)), 4),
                    "ap_max_diff_pp": round(float(np.max(ap_a)), 4),
                    "ap_seeds_favoring_b": int(np.sum(ap_a > 0.0)),
                    "pm_ap_mean_diff_pp": round(float(np.mean(pm_a)), 4),
                    "pm_ap_std_diff_pp": round(float(np.std(pm_a, ddof=1)) if len(pm_a) > 1 else 0.0, 4),
                    "dir_acc_mean_diff_pp": round(float(np.mean(dr_a)), 4),
                }
                for s_i, df1, dap in zip(used_s, f1_diffs, ap_diffs):
                    prow[f"f1_diff_seed{s_i}_pp"] = round(df1, 4)
                    prow[f"ap_diff_seed{s_i}_pp"] = round(dap, 4)
                paired_rows.append(prow)

        if sub_agg:
            b_res = compute_all_paired_bootstraps_fast(
                agg_by_key=sub_agg,
                thresholds_by_key=sub_thr,
                gold_event_pairs=dev_gold,
                modes=["frozen", "finetuned"],
                readouts=[reg_name],
                seeds=seeds,
                primary_comparisons=prim_pairs,
                secondary_comparisons=sec_pairs,
                num_resamples=num_resamples,
                confidence_level=0.95,
                bootstrap_seed=bootstrap_seed,
                num_workers=num_workers,
            )
            for br in b_res:
                br["regime_tag"] = br.pop("readout_tag")
                boot_rows.append(br)

    return paired_rows, boot_rows


def run_stage11_repr_and_independent_probes(
    ckpt_map_by_seed: Dict[int, Dict[str, str]],
    base_checkpoint: str,
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = 16,
    probe_seed: int = 42,
    c_reg: float = 1.0,
) -> Dict[str, object]:
    """Run Layer-6 representation similarity and newly initialized independent Probes A/B/C on internal_dev."""
    pad_id = int(tokenizer.pad_token_id)
    dev_prep = prepare_unmasked_windows_for_repr(
        split_name="internal_dev",
        windows_jsonl=downstream_dir / "internal_dev_windows.jsonl",
        parsed_jsonl=dev_parsed_jsonl,
        max_windows=None,
        non_event_tokens_per_window=16,
        seed=probe_seed,
    )
    train_items = load_downstream_jsonl_items(
        downstream_dir / "train_windows.jsonl", downstream_dir / "train_labels.jsonl"
    )
    dev_items = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl", downstream_dir / "internal_dev_labels.jsonl"
    )
    tr_doc_by_id = {d.doc_id: d for d in load_parsed_documents(train_parsed_jsonl)}
    dv_doc_by_id = {d.doc_id: d for d in load_parsed_documents(dev_parsed_jsonl)}
    tr_gold = load_gold_event_pairs(downstream_dir / "train_gold_event_pairs.jsonl")
    dv_gold = load_gold_event_pairs(downstream_dir / "internal_dev_gold_event_pairs.jsonl")
    tr_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in tr_gold}
    dv_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in dv_gold}

    tr_pm_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "participant_matched", max_neg_per_pos=5, seed=probe_seed
    )
    dv_pm_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "participant_matched", max_neg_per_pos=None, seed=probe_seed
    )
    tr_rev_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=probe_seed
    )
    dv_rev_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=probe_seed
    )

    m0_enc = _load_encoder_only(base_checkpoint, ckpt_kind="mlm", device=device)
    m0_dev_m, m0_dev_ne = extract_all_layer_representations(m0_enc, dev_prep, pad_id, device, batch_size=batch_size)
    tr_embs_m0 = _extract_split_layer_mention_embeddings(m0_enc, train_items, [6], pad_id, device, batch_size=batch_size)
    dv_embs_m0 = _extract_split_layer_mention_embeddings(m0_enc, dev_items, [6], pad_id, device, batch_size=batch_size)
    del m0_enc
    _cleanup_cuda(device)

    probe_rows: List[Dict[str, object]] = []
    repr_rows: List[Dict[str, object]] = []

    def _run_probes(seed_label: int, cond: str, tr_e: np.ndarray, dv_e: np.ndarray) -> None:
        # Independent newly-initialized L2 logistic regression probes (zero weight transfer from aux head!)
        # Probe A: Causal participation
        xtr_ev, ytr_ev = _aggregate_event_level_embeddings(train_items, tr_e, tr_doc_by_id, mode="mean")
        xdv_ev, ydv_ev = _aggregate_event_level_embeddings(dev_items, dv_e, dv_doc_by_id, mode="mean")
        _, probs_ev = fit_l2_logistic_regression(xtr_ev, ytr_ev, xdv_ev, c_reg=c_reg, max_iter=500, device=device)
        f1_a = _best_f1_and_at_05(probs_ev, ydv_ev)
        probe_rows.append(
            {
                "seed": seed_label,
                "condition": cond,
                "probe_family": "probe_A_participation_event_mean",
                "layer": 6,
                "f1_tuned_pct": round(float(f1_a["f1_tuned"]) * 100.0, 4),
                "ap_pct": round(float(compute_average_precision(probs_ev.tolist(), ydv_ev.tolist())) * 100.0, 4),
                "auroc_pct": round(float(_exact_auroc(probs_ev, ydv_ev)) * 100.0, 4),
            }
        )
        # Probe B: Participant-matched causal edge (event-level aggregated)
        xtr_pm, ytr_pm = _materialize_pair_features(tr_e, tr_pm_specs)
        xdv_pm, _ = _materialize_pair_features(dv_e, dv_pm_specs)
        logits_pm, _ = fit_l2_logistic_regression(xtr_pm, ytr_pm, xdv_pm, c_reg=c_reg, max_iter=500, device=device)
        mp_pm = [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_pm_specs, logits_pm)]
        agg_pm = aggregate_mention_predictions_to_event_pairs(mp_pm, aggregation="mean_logit")
        pm_keys = sorted(agg_pm.keys())
        pm_probs = np.array([agg_pm[k].probability for k in pm_keys], dtype=np.float64)
        pm_y = np.array([1 if k in dv_gold_keys else 0 for k in pm_keys], dtype=np.int64)
        f1_b = _best_f1_and_at_05(pm_probs, pm_y)
        probe_rows.append(
            {
                "seed": seed_label,
                "condition": cond,
                "probe_family": "probe_B_participant_matched_edge",
                "layer": 6,
                "f1_tuned_pct": round(float(f1_b["f1_tuned"]) * 100.0, 4),
                "ap_pct": round(float(compute_average_precision(pm_probs.tolist(), pm_y.tolist())) * 100.0, 4),
                "auroc_pct": round(float(_exact_auroc(pm_probs, pm_y)) * 100.0, 4),
            }
        )
        # Probe C: Reverse-direction discrimination (event-level aggregated)
        xtr_rv, ytr_rv = _materialize_pair_features(tr_e, tr_rev_specs)
        xdv_rv, _ = _materialize_pair_features(dv_e, dv_rev_specs)
        logits_rv, _ = fit_l2_logistic_regression(xtr_rv, ytr_rv, xdv_rv, c_reg=c_reg, max_iter=500, device=device)
        mp_rv = [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_rev_specs, logits_rv)]
        agg_rv = aggregate_mention_predictions_to_event_pairs(mp_rv, aggregation="mean_logit")
        rv_keys = sorted(agg_rv.keys())
        rv_probs = np.array([agg_rv[k].probability for k in rv_keys], dtype=np.float64)
        rv_y = np.array([1 if k in dv_gold_keys else 0 for k in rv_keys], dtype=np.int64)
        n_dt = n_ok = 0
        for k in rv_keys:
            if k in dv_gold_keys:
                rk = (k[0], k[2], k[1])
                if rk in agg_rv:
                    n_dt += 1
                    if agg_rv[k].aggregated_logit > agg_rv[rk].aggregated_logit:
                        n_ok += 1
        dir_acc = n_ok / max(1, n_dt)
        probe_rows.append(
            {
                "seed": seed_label,
                "condition": cond,
                "probe_family": "probe_C_reverse_direction",
                "layer": 6,
                "f1_tuned_pct": round(dir_acc * 100.0, 4),
                "ap_pct": round(float(compute_average_precision(rv_probs.tolist(), rv_y.tolist())) * 100.0, 4),
                "auroc_pct": round(float(_exact_auroc(rv_probs, rv_y)) * 100.0, 4),
            }
        )

    _run_probes(0, "M0", tr_embs_m0[6], dv_embs_m0[6])

    groups = ("true_causal_trigger", "other_event_trigger", "non_event_token")
    pairs_to_compare = [
        ("M7", "M2"),
        ("M7", "M8"),
        ("M8", "M2"),
        ("M7", "M0"),
        ("M8", "M0"),
        ("M2", "M0"),
        ("M7_25pct", "M2"),
        ("M7_25pct", "M8_25pct"),
        ("M8_25pct", "M2"),
    ]
    for s in sorted(ckpt_map_by_seed.keys()):
        s_dev_m: Dict[str, Dict[int, np.ndarray]] = {"M0": m0_dev_m}
        s_dev_ne: Dict[str, Dict[int, np.ndarray]] = {"M0": m0_dev_ne}
        for cond in sorted(ckpt_map_by_seed[s].keys()):
            cpath = ckpt_map_by_seed[s][cond]
            enc = _load_encoder_only(cpath, ckpt_kind="mlm", device=device)
            s_dev_m[cond], s_dev_ne[cond] = extract_all_layer_representations(
                enc, dev_prep, pad_id, device, batch_size=batch_size
            )
            tr_e = _extract_split_layer_mention_embeddings(enc, train_items, [6], pad_id, device, batch_size=batch_size)
            dv_e = _extract_split_layer_mention_embeddings(enc, dev_items, [6], pad_id, device, batch_size=batch_size)
            del enc
            _cleanup_cuda(device)
            _run_probes(int(s), cond, tr_e[6], dv_e[6])

        for a, b in pairs_to_compare:
            if a not in s_dev_m or b not in s_dev_m:
                continue
            for grp in groups:
                if grp == "non_event_token":
                    xa, xb = s_dev_ne[a][6], s_dev_ne[b][6]
                else:
                    mask = dev_prep.mention_groups[grp]
                    xa, xb = s_dev_m[a][6][mask], s_dev_m[b][6][mask]
                pm = paired_representation_metrics(xa, xb, cka_max_samples=3000, seed=probe_seed)
                repr_rows.append(
                    {
                        "seed": int(s),
                        "model_a": a,
                        "model_b": b,
                        "layer": 6,
                        "group": grp,
                        "cosine_mean": round(float(pm["cosine_mean"]), 6),
                        "rel_l2_mean": round(float(pm["rel_l2_mean"]), 6),
                        "linear_cka": round(float(pm["linear_cka"]), 6),
                    }
                )

    return {"probe_results": probe_rows, "representation_similarity": repr_rows}
