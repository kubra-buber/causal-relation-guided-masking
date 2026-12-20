"""Stage 12 statistical analysis: pooled OOF micro metrics, paired topic-level bootstraps,
document-level sensitivity bootstraps, Holm-Bonferroni adjustment, independent ESL Layer-6
diagnostic probes (A/B/C including directional), stratified rare/OOV analysis, and error examples.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import AutoModel

from src.diagnostic_probes import _best_f1_and_at_05, _exact_auroc, fit_l2_logistic_regression
from src.evaluation import compute_average_precision
from src.stage10_evaluation import holm_bonferroni_adjust
from src.stage12_trainer import ESLSymmetricRelationalClassifier, ESLWindowDataset, _cleanup_cuda, build_esl_frozen_cache, evaluate_esl_predictions


def compute_pooled_oof_seed_metrics(
    fold_records_for_seed: Sequence[Dict[str, object]],
    pred_paths_for_seed: Sequence[Tuple[int, Path, float]],
    cv_gold_records: Sequence[Dict[str, object]],
) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    """Pool all 5 test folds (20 unseen topics, 233 docs) into exact micro out-of-fold metrics!

    CRITICAL: Uses each fold's own dev-selected threshold for binary predictions (TP/FP/FN),
    and pools exact fold logits/probs for OOF AP — never reports mean of fold F1 as pooled micro F1!
    """
    pooled_preds: List[Dict[str, object]] = []
    tp = fp = fn_cand = tn = 0
    tp_i = fp_i = fn_i = 0
    tp_c = fp_c = fn_c = 0
    probs_all, ys_all = [], []
    probs_i, ys_i = [], []
    probs_c, ys_c = [], []
    probs_pm, ys_pm = [], []

    grp_fp: Counter = Counter()
    grp_neg: Counter = Counter()
    rel_tp: Counter = Counter()
    dist_tp: Counter = Counter()
    rare_tp = rare_cand_pos = 0
    common_tp = common_cand_pos = 0
    oov_tp = oov_cand_pos = 0
    iv_tp = iv_cand_pos = 0

    for fold_id, ppath, fold_thr in pred_paths_for_seed:
        for line in ppath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prob = float(r["prob"])
            y = int(r["label"])
            pred = 1 if prob >= fold_thr else 0
            r_out = {**r, "fold": int(fold_id), "fold_thr": float(fold_thr), "pred": pred}
            pooled_preds.append(r_out)

            probs_all.append(prob)
            ys_all.append(y)
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 1 and y == 0:
                fp += 1
            elif pred == 0 and y == 1:
                fn_cand += 1
            else:
                tn += 1

            if r["is_intra_sentence"]:
                probs_i.append(prob)
                ys_i.append(y)
                if pred == 1 and y == 1:
                    tp_i += 1
                elif pred == 1 and y == 0:
                    fp_i += 1
                elif pred == 0 and y == 1:
                    fn_i += 1
            else:
                probs_c.append(prob)
                ys_c.append(y)
                if pred == 1 and y == 1:
                    tp_c += 1
                elif pred == 1 and y == 0:
                    fp_c += 1
                elif pred == 0 and y == 1:
                    fn_c += 1

            pg = int(r["participant_group"])
            if pg == 2:
                probs_pm.append(prob)
                ys_pm.append(y)
            if y == 0:
                grp_neg[pg] += 1
                if pred == 1:
                    grp_fp[pg] += 1
            else:
                rel_tp[str(r["rel_type"])] += pred
                wd = int(r["word_distance"])
                if wd <= 15:
                    dist_tp["near"] += pred
                elif wd <= 60:
                    dist_tp["mid"] += pred
                else:
                    dist_tp["far"] += pred
                if int(r.get("min_trigger_freq", 99)) <= 2:
                    rare_cand_pos += 1
                    rare_tp += pred
                else:
                    common_cand_pos += 1
                    common_tp += pred
                if bool(r.get("has_maven_oov_trigger", False)):
                    oov_cand_pos += 1
                    oov_tp += pred
                else:
                    iv_cand_pos += 1
                    iv_tp += pred

    unreach_all = sum(1 for g in cv_gold_records if not g["reachable"])
    unreach_i = sum(1 for g in cv_gold_records if (not g["reachable"]) and g["is_intra_sentence"])
    unreach_c = sum(1 for g in cv_gold_records if (not g["reachable"]) and (not g["is_intra_sentence"]))

    def _f1_pack(tp_: int, fp_: int, fn_c_: int, unreach_: int, probs_: List[float], ys_: List[int]) -> Dict[str, float]:
        prec = tp_ / (tp_ + fp_) if (tp_ + fp_) > 0 else 0.0
        rec_c = tp_ / (tp_ + fn_c_) if (tp_ + fn_c_) > 0 else 0.0
        f1_c = (2.0 * prec * rec_c / (prec + rec_c)) if (prec + rec_c) > 0 else 0.0
        ap_c = float(compute_average_precision(probs_, ys_)) if sum(ys_) > 0 else 0.0
        tot_g = tp_ + fn_c_ + unreach_
        rec_e = tp_ / tot_g if tot_g > 0 else 0.0
        f1_e = (2.0 * prec * rec_e / (prec + rec_e)) if (prec + rec_e) > 0 else 0.0
        ap_e = ap_c * ((tp_ + fn_c_) / tot_g) if tot_g > 0 else 0.0
        return {
            "e2e_precision": prec,
            "e2e_recall": rec_e,
            "e2e_f1": f1_e,
            "e2e_ap": ap_e,
            "cand_precision": prec,
            "cand_recall": rec_c,
            "cand_f1": f1_c,
            "cand_ap": ap_c,
        }

    ov = _f1_pack(tp, fp, fn_cand, unreach_all, probs_all, ys_all)
    intra = _f1_pack(tp_i, fp_i, fn_i, unreach_i, probs_i, ys_i)
    cross = _f1_pack(tp_c, fp_c, fn_c, unreach_c, probs_c, ys_c)

    pm_ap = float(compute_average_precision(probs_pm, ys_pm)) if sum(ys_pm) > 0 else 0.0
    tot_pre = sum(1 for g in cv_gold_records if g["rel_type"] == "PRECONDITION")
    tot_fal = sum(1 for g in cv_gold_records if g["rel_type"] == "FALLING_ACTION")
    tot_near = sum(1 for g in cv_gold_records if int(g["word_distance"]) <= 15)
    tot_mid = sum(1 for g in cv_gold_records if 16 <= int(g["word_distance"]) <= 60)
    tot_far = sum(1 for g in cv_gold_records if int(g["word_distance"]) >= 61)
    tot_rare = sum(1 for g in cv_gold_records if int(g.get("min_trigger_freq", 99)) <= 2)
    tot_comm = len(cv_gold_records) - tot_rare
    tot_oov = sum(1 for g in cv_gold_records if bool(g.get("has_maven_oov_trigger", False)))
    tot_iv = len(cv_gold_records) - tot_oov

    mean_fold_f1 = float(np.mean([float(r["test_e2e_f1"]) for r in fold_records_for_seed]))
    std_fold_f1 = float(np.std([float(r["test_e2e_f1"]) for r in fold_records_for_seed], ddof=1))

    res = {
        **ov,
        "mean_fold_e2e_f1": mean_fold_f1,
        "std_fold_e2e_f1": std_fold_f1,
        "tp": tp,
        "fp": fp,
        "fn_cand": fn_cand,
        "fn_e2e": fn_cand + unreach_all,
        "tn": tn,
        "unreachable_fn": unreach_all,
        "intra_e2e_f1": intra["e2e_f1"],
        "intra_e2e_ap": intra["e2e_ap"],
        "intra_cand_f1": intra["cand_f1"],
        "intra_cand_ap": intra["cand_ap"],
        "intra_e2e_precision": intra["e2e_precision"],
        "intra_e2e_recall": intra["e2e_recall"],
        "cross_e2e_f1": cross["e2e_f1"],
        "cross_e2e_ap": cross["e2e_ap"],
        "cross_cand_f1": cross["cand_f1"],
        "cross_cand_ap": cross["cand_ap"],
        "cross_e2e_precision": cross["e2e_precision"],
        "cross_e2e_recall": cross["e2e_recall"],
        "participant_matched_ap": pm_ap,
        "group0_fpr": grp_fp[0] / max(1, grp_neg[0]),
        "group1_fpr": grp_fp[1] / max(1, grp_neg[1]),
        "group2_fpr": grp_fp[2] / max(1, grp_neg[2]),
        "precondition_recall": rel_tp["PRECONDITION"] / max(1, tot_pre),
        "falling_action_recall": rel_tp["FALLING_ACTION"] / max(1, tot_fal),
        "dist_near_0_15_recall": dist_tp["near"] / max(1, tot_near),
        "dist_mid_16_60_recall": dist_tp["mid"] / max(1, tot_mid),
        "dist_far_61_plus_recall": dist_tp["far"] / max(1, tot_far),
        "rare_trigger_recall": rare_tp / max(1, tot_rare),
        "common_trigger_recall": common_tp / max(1, tot_comm),
        "maven_oov_trigger_recall": oov_tp / max(1, tot_oov),
        "maven_iv_trigger_recall": iv_tp / max(1, tot_iv),
    }
    return res, pooled_preds


def _fast_ap_numpy(scores: np.ndarray, labels: np.ndarray, total_gold_pos: int) -> float:
    if total_gold_pos <= 0 or scores.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = labels[order]
    tp_cum = np.cumsum(y_sorted)
    pos_idx = np.flatnonzero(y_sorted == 1)
    if pos_idx.size == 0:
        return 0.0
    precisions = tp_cum[pos_idx] / (pos_idx + 1.0)
    return float(np.sum(precisions) / float(total_gold_pos))


def compute_paired_cluster_bootstrap(
    oof_preds_by_key: Dict[Tuple[str, str, int], List[Dict[str, object]]],
    cv_gold_records: Sequence[Dict[str, object]],
    modes: Sequence[str],
    seeds: Sequence[int],
    comparisons_with_family: Sequence[Tuple[str, str, str]],
    cluster_field: str = "topic_id",
    num_resamples: int = 2000,
    bootstrap_seed: int = 42,
    confidence_level: float = 0.95,
) -> List[Dict[str, object]]:
    """Exact paired cluster bootstrap (topic_id primary; doc_id sensitivity) on pooled OOF predictions.

    Uses IDENTICAL resampled clusters across all compared models and seeds!
    """
    cluster_set = {str(g[cluster_field]) for g in cv_gold_records}
    for plist in oof_preds_by_key.values():
        for r in plist:
            cluster_set.add(str(r[cluster_field]))
        break
    clusters = sorted(cluster_set, key=lambda x: (int(x) if x.isdigit() else 0, x))
    c_to_idx = {c: i for i, c in enumerate(clusters)}
    n_c = len(clusters)

    # Precompute unreachable gold count and total gold count per cluster
    unreach_per_c = np.zeros(n_c, dtype=np.int64)
    gold_per_c = np.zeros(n_c, dtype=np.int64)
    for g in cv_gold_records:
        ci = c_to_idx[str(g[cluster_field])]
        gold_per_c[ci] += 1
        if not g["reachable"]:
            unreach_per_c[ci] += 1

    # Pre-index each (mode, cond, seed) by cluster for fast vectorized resampling
    per_model_stats: Dict[Tuple[str, str, int], Dict[str, object]] = {}
    for key, plist in oof_preds_by_key.items():
        tp_c = np.zeros(n_c, dtype=np.int64)
        fp_c = np.zeros(n_c, dtype=np.int64)
        fn_c = np.zeros(n_c, dtype=np.int64)
        by_c_scores: List[List[float]] = [[] for _ in range(n_c)]
        by_c_ys: List[List[int]] = [[] for _ in range(n_c)]
        for r in plist:
            ci = c_to_idx[str(r[cluster_field])]
            y = int(r["label"])
            pr = int(r["pred"])
            if pr == 1 and y == 1:
                tp_c[ci] += 1
            elif pr == 1 and y == 0:
                fp_c[ci] += 1
            elif pr == 0 and y == 1:
                fn_c[ci] += 1
            by_c_scores[ci].append(float(r["prob"]))
            by_c_ys[ci].append(y)
        per_model_stats[key] = {
            "tp": tp_c,
            "fp": fp_c,
            "fn_e2e": fn_c + unreach_per_c,
            "scores": [np.array(s, dtype=np.float32) for s in by_c_scores],
            "ys": [np.array(y, dtype=np.int8) for y in by_c_ys],
        }

    # Draw shared cluster resample matrix (num_resamples, n_c)
    rng = np.random.default_rng(bootstrap_seed)
    draws = rng.integers(0, n_c, size=(num_resamples, n_c))
    alpha = 1.0 - confidence_level
    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    def _eval_boot(key: Tuple[str, str, int]) -> Tuple[float, float, np.ndarray, np.ndarray]:
        st = per_model_stats[key]
        tp_tot = int(st["tp"].sum())
        fp_tot = int(st["fp"].sum())
        fn_tot = int(st["fn_e2e"].sum())
        obs_f1 = (2.0 * tp_tot / (2.0 * tp_tot + fp_tot + fn_tot)) * 100.0 if (2 * tp_tot + fp_tot + fn_tot) > 0 else 0.0
        all_s = np.concatenate(st["scores"])
        all_y = np.concatenate(st["ys"])
        obs_ap = _fast_ap_numpy(all_s, all_y, int(gold_per_c.sum())) * 100.0

        # Vectorized F1 over all resamples
        tp_b = st["tp"][draws].sum(axis=1)
        fp_b = st["fp"][draws].sum(axis=1)
        fn_b = st["fn_e2e"][draws].sum(axis=1)
        denom = 2.0 * tp_b + fp_b + fn_b
        f1_b = np.where(denom > 0, (2.0 * tp_b / np.maximum(1.0, denom)) * 100.0, 0.0)

        # AP over resamples (exact weighted concatenation by cluster multiplicities)
        ap_b = np.zeros(num_resamples, dtype=np.float64)
        for bi in range(num_resamples):
            idxs = draws[bi]
            g_tot = int(gold_per_c[idxs].sum())
            if g_tot <= 0:
                continue
            s_cat = np.concatenate([st["scores"][ci] for ci in idxs if st["scores"][ci].size > 0])
            y_cat = np.concatenate([st["ys"][ci] for ci in idxs if st["ys"][ci].size > 0])
            ap_b[bi] = _fast_ap_numpy(s_cat, y_cat, g_tot) * 100.0
        return obs_f1, obs_ap, f1_b, ap_b

    # Cache bootstrap trajectories per (mode, cond, seed)
    boot_cache: Dict[Tuple[str, str, int], Tuple[float, float, np.ndarray, np.ndarray]] = {}
    for key in sorted(per_model_stats.keys()):
        boot_cache[key] = _eval_boot(key)

    rows: List[Dict[str, object]] = []
    for mode in modes:
        # Per-seed rows and seed_avg rows
        for seed_lbl in [str(s) for s in seeds] + ["seed_avg"]:
            mode_seed_rows: List[Dict[str, object]] = []
            for cb, ca, fam in comparisons_with_family:
                if seed_lbl == "seed_avg":
                    if not all((mode, cb, int(s)) in boot_cache and (mode, ca, int(s)) in boot_cache for s in seeds):
                        continue
                    obs_f1_d = float(np.mean([boot_cache[(mode, cb, int(s))][0] - boot_cache[(mode, ca, int(s))][0] for s in seeds]))
                    obs_ap_d = float(np.mean([boot_cache[(mode, cb, int(s))][1] - boot_cache[(mode, ca, int(s))][1] for s in seeds]))
                    df1_b = np.mean([boot_cache[(mode, cb, int(s))][2] - boot_cache[(mode, ca, int(s))][2] for s in seeds], axis=0)
                    dap_b = np.mean([boot_cache[(mode, cb, int(s))][3] - boot_cache[(mode, ca, int(s))][3] for s in seeds], axis=0)
                else:
                    s_int = int(seed_lbl)
                    if (mode, cb, s_int) not in boot_cache or (mode, ca, s_int) not in boot_cache:
                        continue
                    obs_f1_d = boot_cache[(mode, cb, s_int)][0] - boot_cache[(mode, ca, s_int)][0]
                    obs_ap_d = boot_cache[(mode, cb, s_int)][1] - boot_cache[(mode, ca, s_int)][1]
                    df1_b = boot_cache[(mode, cb, s_int)][2] - boot_cache[(mode, ca, s_int)][2]
                    dap_b = boot_cache[(mode, cb, s_int)][3] - boot_cache[(mode, ca, s_int)][3]

                f1_lo, f1_hi = float(np.percentile(df1_b, lo_q)), float(np.percentile(df1_b, hi_q))
                ap_lo, ap_hi = float(np.percentile(dap_b, lo_q)), float(np.percentile(dap_b, hi_q))
                p_f1 = min(1.0, 2.0 * min(float(np.mean(df1_b <= 0.0)), float(np.mean(df1_b >= 0.0))))
                p_ap = min(1.0, 2.0 * min(float(np.mean(dap_b <= 0.0)), float(np.mean(dap_b >= 0.0))))

                mode_seed_rows.append(
                    {
                        "cluster_level": cluster_field,
                        "num_clusters": n_c,
                        "num_resamples": num_resamples,
                        "mode": mode,
                        "seed": seed_lbl,
                        "family": fam,
                        "comparison": f"{cb} - {ca}",
                        "cond_b": cb,
                        "cond_a": ca,
                        "f1_diff_pp": round(obs_f1_d, 4),
                        "f1_ci_low_pp": round(f1_lo, 4),
                        "f1_ci_high_pp": round(f1_hi, 4),
                        "f1_p_value": round(p_f1, 4),
                        "f1_p_holm": "",
                        "f1_ci_includes_zero": bool(f1_lo <= 0.0 <= f1_hi),
                        "ap_diff_pp": round(obs_ap_d, 4),
                        "ap_ci_low_pp": round(ap_lo, 4),
                        "ap_ci_high_pp": round(ap_hi, 4),
                        "ap_p_value": round(p_ap, 4),
                        "ap_p_holm": "",
                        "ap_ci_includes_zero": bool(ap_lo <= 0.0 <= ap_hi),
                    }
                )

            # Holm-Bonferroni adjustment for the primary comparison family
            prim_idx = [i for i, r in enumerate(mode_seed_rows) if r["family"] == "primary"]
            if prim_idx:
                adj_f1 = holm_bonferroni_adjust([float(mode_seed_rows[i]["f1_p_value"]) for i in prim_idx])
                adj_ap = holm_bonferroni_adjust([float(mode_seed_rows[i]["ap_p_value"]) for i in prim_idx])
                for i, pf, pa in zip(prim_idx, adj_f1, adj_ap):
                    mode_seed_rows[i]["f1_p_holm"] = round(float(pf), 4)
                    mode_seed_rows[i]["ap_p_holm"] = round(float(pa), 4)
            rows.extend(mode_seed_rows)
    return rows


def run_esl_independent_linear_probes(
    encoder_map: Dict[str, Dict[int, Dict[str, object]]],
    conditions_to_probe: Sequence[str],
    seeds: Sequence[int],
    window_items: Sequence[Dict[str, object]],
    split_manifest: Dict[str, object],
    pad_token_id: int,
    device: torch.device,
    c_reg: float = 1.0,
) -> List[Dict[str, object]]:
    """Run independent 5-fold OOF Layer-6 linear probes on ESL (zero weight transfer!).

    Evaluates:
      - Probe A: ESL event causal-participation AP / F1 / AUROC (single-mention h_m)
      - Probe B: ESL participant-matched undirected edge AP / F1 / AUROC (symmetric [h_A+h_B; |h_A-h_B|; h_A*h_B])
      - Probe C: ESL directional reverse-direction discrimination (cause->effect vs effect->cause)
                 using [h_A; h_B; h_A - h_B; h_A * h_B] on directed PRECONDITION/FALLING_ACTION pairs!
    """
    folds = split_manifest["folds"]
    cv_topics = set(split_manifest["cv_topics"])
    cv_windows = [w for w in window_items if str(w["topic_id"]) in cv_topics]
    cv_ds = ESLWindowDataset(cv_windows)

    probe_rows: List[Dict[str, object]] = []
    for cond in conditions_to_probe:
        run_seeds = [seeds[0]] if cond == "M0" else list(seeds)
        for s in run_seeds:
            cpath = str(encoder_map[cond][int(s)]["checkpoint"])
            model = ESLSymmetricRelationalClassifier(
                encoder_checkpoint=cpath,
                mlp_hidden_size=128,
                mlp_dropout=0.1,
                freeze_encoder=True,
                pair_representation="relational",
            ).to(device)
            cache = build_esl_frozen_cache(model, cv_ds, pad_token_id, device, batch_size=8, fp16=(device.type == "cuda"))
            del model
            _cleanup_cuda(device)

            # Map window_id -> topic_id & extract per-window mention embeddings
            win_by_id = {w["window_id"]: w for w in cv_windows}
            oof_a_p, oof_a_y = [], []
            oof_b_p, oof_b_y = [], []
            oof_c_fwd_lg, oof_c_rev_lg = [], []
            oof_c_p, oof_c_y = [], []

            for f in folds:
                tr_t = set(f["train_topics"])
                te_t = set(f["test_topics"])

                # Build Probe A (mention participation), Probe B (Group-2 undirected), Probe C (directed rev)
                xa_tr, ya_tr, xa_te, ya_te = [], [], [], []
                xb_tr, yb_tr, xb_te, yb_te = [], [], [], []
                xc_tr, yc_tr, xc_te, yc_te = [], [], [], []

                for cw in cache:
                    wraw = win_by_id[cw.window_id]
                    tid = str(wraw["topic_id"])
                    is_tr = tid in tr_t
                    is_te = tid in te_t
                    if not (is_tr or is_te):
                        continue
                    embs = cw.mention_repr.numpy()
                    parts = wraw["mention_is_causal_participant"]
                    if is_tr:
                        xa_tr.append(embs)
                        ya_tr.extend(int(p) for p in parts)
                    else:
                        xa_te.append(embs)
                        ya_te.extend(int(p) for p in parts)

                    srcs = cw.pair_src_idx.numpy()
                    tgts = cw.pair_tgt_idx.numpy()
                    for pi, meta in enumerate(cw.pair_meta):
                        ha = embs[srcs[pi]]
                        hb = embs[tgts[pi]]
                        # Probe B: Group-2 participant-matched undirected edge
                        if int(meta["participant_group"]) == 2:
                            feat_sym = np.concatenate([ha + hb, np.abs(ha - hb), ha * hb], axis=0)
                            if is_tr:
                                xb_tr.append(feat_sym)
                                yb_tr.append(int(meta["label"]))
                            else:
                                xb_te.append(feat_sym)
                                yb_te.append(int(meta["label"]))
                        # Probe C: Directed cause->effect vs effect->cause on PRECONDITION / FALLING_ACTION
                        if int(meta["label"]) == 1 and meta.get("cause_id") is not None:
                            if meta["cause_id"] == meta["m1_id"]:
                                hc, he = ha, hb
                            else:
                                hc, he = hb, ha
                            f_pos = np.concatenate([hc, he, hc - he, hc * he], axis=0)
                            f_neg = np.concatenate([he, hc, he - hc, he * hc], axis=0)
                            if is_tr:
                                xc_tr.append(f_pos); yc_tr.append(1)
                                xc_tr.append(f_neg); yc_tr.append(0)
                            else:
                                xc_te.append(f_pos); yc_te.append(1)
                                xc_te.append(f_neg); yc_te.append(0)

                # Fit independent L2 logistic regressions per fold (test fold strictly held out!)
                _, pa = fit_l2_logistic_regression(
                    np.concatenate(xa_tr, axis=0), np.array(ya_tr, dtype=np.int64),
                    np.concatenate(xa_te, axis=0), c_reg=c_reg, max_iter=400, device=device,
                )
                oof_a_p.extend(pa.tolist()); oof_a_y.extend(ya_te)

                _, pb = fit_l2_logistic_regression(
                    np.stack(xb_tr, axis=0), np.array(yb_tr, dtype=np.int64),
                    np.stack(xb_te, axis=0), c_reg=c_reg, max_iter=400, device=device,
                )
                oof_b_p.extend(pb.tolist()); oof_b_y.extend(yb_te)

                lc, pc = fit_l2_logistic_regression(
                    np.stack(xc_tr, axis=0), np.array(yc_tr, dtype=np.int64),
                    np.stack(xc_te, axis=0), c_reg=c_reg, max_iter=400, device=device,
                )
                oof_c_p.extend(pc.tolist()); oof_c_y.extend(yc_te)
                for idx_pair in range(0, len(lc), 2):
                    oof_c_fwd_lg.append(float(lc[idx_pair]))
                    oof_c_rev_lg.append(float(lc[idx_pair + 1]))

            pa_arr, ya_arr = np.array(oof_a_p), np.array(oof_a_y)
            pb_arr, yb_arr = np.array(oof_b_p), np.array(oof_b_y)
            pc_arr, yc_arr = np.array(oof_c_p), np.array(oof_c_y)
            dir_acc = float(np.mean(np.array(oof_c_fwd_lg) > np.array(oof_c_rev_lg)))

            seed_out = 0 if cond == "M0" else int(s)
            probe_rows.extend(
                [
                    {
                        "seed": seed_out,
                        "condition": cond,
                        "probe_family": "esl_probe_A_participation",
                        "f1_or_acc_pct": round(float(_best_f1_and_at_05(pa_arr, ya_arr)["f1_tuned"]) * 100.0, 4),
                        "ap_pct": round(float(compute_average_precision(oof_a_p, oof_a_y)) * 100.0, 4),
                        "auroc_pct": round(float(_exact_auroc(pa_arr, ya_arr)) * 100.0, 4),
                    },
                    {
                        "seed": seed_out,
                        "condition": cond,
                        "probe_family": "esl_probe_B_participant_matched_edge",
                        "f1_or_acc_pct": round(float(_best_f1_and_at_05(pb_arr, yb_arr)["f1_tuned"]) * 100.0, 4),
                        "ap_pct": round(float(compute_average_precision(oof_b_p, oof_b_y)) * 100.0, 4),
                        "auroc_pct": round(float(_exact_auroc(pb_arr, yb_arr)) * 100.0, 4),
                    },
                    {
                        "seed": seed_out,
                        "condition": cond,
                        "probe_family": "esl_probe_C_directional_rank",
                        "f1_or_acc_pct": round(dir_acc * 100.0, 4),
                        "ap_pct": round(float(compute_average_precision(oof_c_p, oof_c_y)) * 100.0, 4),
                        "auroc_pct": round(float(_exact_auroc(pc_arr, yc_arr)) * 100.0, 4),
                    },
                ]
            )
    return probe_rows


def collect_esl_error_examples(
    oof_preds_by_key: Dict[Tuple[str, str, int], List[Dict[str, object]]],
    annotated_dir: Path,
    mode: str = "frozen",
    seed: int = 42,
    max_per_category: int = 4,
) -> Dict[str, List[Dict[str, object]]]:
    """Collect representative real-data ESL error & disagreement examples comparing M2-S11, M7, and M8."""
    import xml.etree.ElementTree as ET

    if not all((mode, c, seed) in oof_preds_by_key for c in ("M2-S11", "M7", "M8")):
        return {}

    m2_map = {r["pair_id"]: r for r in oof_preds_by_key[(mode, "M2-S11", seed)]}
    m7_map = {r["pair_id"]: r for r in oof_preds_by_key[(mode, "M7", seed)]}
    m8_map = {r["pair_id"]: r for r in oof_preds_by_key[(mode, "M8", seed)]}

    # Build lightweight sentence lookup from ESL XMLs
    doc_sents: Dict[str, Dict[int, str]] = {}
    for tdir in annotated_dir.iterdir():
        if not (tdir.is_dir() and tdir.name.isdigit()):
            continue
        for xp in tdir.glob("*.xml"):
            did = xp.name.replace(".xml.xml", "").replace(".xml", "")
            root = ET.parse(str(xp)).getroot()
            sb: Dict[int, List[str]] = defaultdict(list)
            for tok in sorted(root.findall("token"), key=lambda x: int(x.get("t_id"))):
                sb[int(tok.get("sentence"))].append(tok.text or "")
            doc_sents[did] = {si: " ".join(ws) for si, ws in sb.items()}

    def _fmt(pid: str) -> Dict[str, object]:
        r2, r7, r8 = m2_map[pid], m7_map[pid], m8_map[pid]
        did = str(r7["doc_id"])
        s1, s2 = int(r7["m1_sent"]), int(r7["m2_sent"])
        excerpt = doc_sents.get(did, {}).get(s1, "")
        if s2 != s1:
            excerpt = f"[S{s1}] {excerpt} ... [S{s2}] {doc_sents.get(did, {}).get(s2, '')}"
        return {
            "pair_id": pid,
            "topic_id": r7["topic_id"],
            "doc_id": did,
            "m1_trigger": r7["m1_trigger"],
            "m2_trigger": r7["m2_trigger"],
            "label": int(r7["label"]),
            "rel_type": r7["rel_type"],
            "is_intra_sentence": bool(r7["is_intra_sentence"]),
            "word_distance": int(r7["word_distance"]),
            "participant_group": int(r7["participant_group"]),
            "m2_s11_prob": r2["prob"],
            "m2_s11_pred": r2["pred"],
            "m7_prob": r7["prob"],
            "m7_pred": r7["pred"],
            "m8_prob": r8["prob"],
            "m8_pred": r8["pred"],
            "excerpt": excerpt[:480],
        }

    cats: Dict[str, List[Tuple[float, str]]] = {
        "m7_tp_over_m2_and_m8": [],
        "m7_and_m8_tp_over_m2": [],
        "shared_hard_group2_false_positive": [],
        "shared_cross_sentence_false_negative": [],
        "m7_unique_false_positive": [],
    }
    for pid, r7 in m7_map.items():
        r2, r8 = m2_map[pid], m8_map[pid]
        y = int(r7["label"])
        p2, p7, p8 = int(r2["pred"]), int(r7["pred"]), int(r8["pred"])
        if y == 1 and p7 == 1 and p2 == 0 and p8 == 0:
            cats["m7_tp_over_m2_and_m8"].append((float(r7["prob"]) - max(float(r2["prob"]), float(r8["prob"])), pid))
        elif y == 1 and p7 == 1 and p8 == 1 and p2 == 0:
            cats["m7_and_m8_tp_over_m2"].append((min(float(r7["prob"]), float(r8["prob"])) - float(r2["prob"]), pid))
        elif y == 0 and int(r7["participant_group"]) == 2 and p2 == 1 and p7 == 1 and p8 == 1:
            cats["shared_hard_group2_false_positive"].append((min(float(r2["prob"]), float(r7["prob"]), float(r8["prob"])), pid))
        elif y == 1 and (not r7["is_intra_sentence"]) and p2 == 0 and p7 == 0 and p8 == 0:
            cats["shared_cross_sentence_false_negative"].append((1.0 - max(float(r2["prob"]), float(r7["prob"]), float(r8["prob"])), pid))
        elif y == 0 and p7 == 1 and p2 == 0 and p8 == 0:
            cats["m7_unique_false_positive"].append((float(r7["prob"]) - max(float(r2["prob"]), float(r8["prob"])), pid))

    out: Dict[str, List[Dict[str, object]]] = {}
    for k, items in cats.items():
        items.sort(reverse=True)
        out[k] = [_fmt(pid) for _, pid in items[:max_per_category]]
    return out
