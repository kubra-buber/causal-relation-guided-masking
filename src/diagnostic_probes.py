"""Stage 7 lightweight diagnostic probes: causal participation vs. causal edge representation.

Implements Section 11:
- Probe A: Causal participation linear probe (event-level coref-deduplicated primary +
  first-mention sensitivity + mention-level secondary) across M0-M4.
- Probe B: Causal edge identification (reused Stage 6 frozen MLP + lightweight linear
  pair probes on participant-matched and reverse-direction hard-negative subsets).
- Probe C: Layer-wise information across DistilRoBERTa Transformer layers 1..6.

Uses exact convex L2-regularized logistic regression (scipy L-BFGS-B on standardized
train features) so comparisons across M0-M4 are globally optimal and deterministic.
"""

from __future__ import annotations

import gc
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from scipy.optimize import minimize
from torch.utils.data import DataLoader
from transformers import AutoModelForMaskedLM, PreTrainedTokenizerBase

from src.dataset import load_parsed_documents
from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    GoldEventPair,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
)


def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _exact_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = labels == 1
    neg = labels == 0
    n_p = int(pos.sum())
    n_n = int(neg.sum())
    if n_p == 0 or n_n == 0:
        return 0.0
    order = np.argsort(scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]
    n_tot = s_sorted.size
    ranks = np.empty(n_tot, dtype=np.float64)
    i = 0
    while i < n_tot:
        j = i
        while j + 1 < n_tot and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n))


def _best_f1_and_at_05(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    y = labels.astype(np.int64)
    n_pos = int(y.sum())

    def _f1_at(thr: float) -> Tuple[float, float, float]:
        pred = probs >= thr
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = n_pos - tp
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return f1, p, r

    f1_05, p_05, r_05 = _f1_at(0.50)
    grid = sorted(
        set(
            [round(0.05 * i, 4) for i in range(1, 20)]
            + [float(q) for q in np.quantile(probs, np.linspace(0.2, 0.99, 40))]
        )
    )
    best_f1, best_p, best_r, best_thr = -1.0, 0.0, 0.0, 0.50
    for thr in grid:
        if not (0.0 < thr < 1.0):
            continue
        f1, p, r = _f1_at(thr)
        if f1 > best_f1 + 1e-12:
            best_f1, best_p, best_r, best_thr = f1, p, r, thr
    return {
        "f1_thr05": f1_05,
        "prec_thr05": p_05,
        "rec_thr05": r_05,
        "f1_tuned": best_f1,
        "prec_tuned": best_p,
        "rec_tuned": best_r,
        "best_thr": best_thr,
    }


def fit_l2_logistic_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    c_reg: float = 1.0,
    max_iter: int = 500,
    class_weight_balanced: bool = True,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit exact convex L2-regularized logistic regression on z-scored features.

    Uses GPU-accelerated PyTorch L-BFGS when ``device`` is CUDA and ``x_train`` is large,
    and SciPy L-BFGS-B otherwise (both optimize the identical convex objective).
    Returns ``(eval_logits, eval_probs)``.
    """
    n, d = x_train.shape
    mu = x_train.mean(axis=0, keepdims=True, dtype=np.float64)
    sd = x_train.std(axis=0, keepdims=True, dtype=np.float64)
    sd = np.where(sd < 1e-6, 1.0, sd)

    if class_weight_balanced:
        n_pos = max(1.0, float(y_train.sum()))
        n_neg = max(1.0, float(n - n_pos))
        w_pos = n / (2.0 * n_pos)
        w_neg = n / (2.0 * n_neg)
        sw = np.where(y_train == 1, w_pos, w_neg).astype(np.float64)
    else:
        sw = np.ones(n, dtype=np.float64)
    sw_norm = sw / float(sw.sum())
    lam = 1.0 / (max(1e-8, c_reg) * n)

    if device is not None and device.type == "cuda" and n * d >= 2_000_000:
        xtr_t = torch.from_numpy(((x_train - mu) / sd).astype(np.float32)).to(device)
        ytr_t = torch.from_numpy(y_train.astype(np.float32)).to(device)
        sw_t = torch.from_numpy(sw_norm.astype(np.float32)).to(device)
        xev_t = torch.from_numpy(((x_eval - mu) / sd).astype(np.float32)).to(device)

        w_p = torch.zeros(d, dtype=torch.float32, device=device, requires_grad=True)
        b_p = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
        opt = torch.optim.LBFGS(
            [w_p, b_p],
            lr=1.0,
            max_iter=min(120, max_iter),
            tolerance_grad=1e-7,
            tolerance_change=1e-9,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            opt.zero_grad(set_to_none=True)
            z = xtr_t @ w_p + b_p
            loss_vec = torch.nn.functional.binary_cross_entropy_with_logits(
                z, ytr_t, reduction="none"
            )
            loss = torch.dot(sw_t, loss_vec) + 0.5 * lam * torch.dot(w_p, w_p)
            loss.backward()
            return loss

        opt.step(_closure)
        with torch.no_grad():
            logits_t = (xev_t @ w_p + b_p).double().cpu().numpy()
        del xtr_t, ytr_t, sw_t, xev_t, w_p, b_p, opt
        torch.cuda.empty_cache()
        return logits_t, _sigmoid_np(logits_t)

    xtr_n = ((x_train.astype(np.float64) - mu) / sd)
    xev_n = ((x_eval.astype(np.float64) - mu) / sd)
    ytr = y_train.astype(np.float64)

    def _loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:-1]
        b = params[-1]
        z = xtr_n @ w + b
        loss_vec = np.logaddexp(0.0, z) - ytr * z
        loss = float(np.dot(sw_norm, loss_vec)) + 0.5 * lam * float(np.dot(w, w))
        p = _sigmoid_np(z)
        err = sw_norm * (p - ytr)
        gw = xtr_n.T @ err + lam * w
        gb = float(err.sum())
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:-1] = gw
        grad[-1] = gb
        return loss, grad

    init = np.zeros(d + 1, dtype=np.float64)
    res = minimize(
        _loss_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": max_iter, "ftol": 1e-9},
    )
    w_hat = res.x[:-1]
    b_hat = res.x[-1]
    logits = xev_n @ w_hat + b_hat
    probs = _sigmoid_np(logits)
    return logits, probs


@torch.no_grad()
def _extract_split_layer_mention_embeddings(
    encoder: torch.nn.Module,
    items: Sequence[Dict],
    layers: Sequence[int],
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[int, List[np.ndarray]]:
    """Extract per-window mean-pooled mention embeddings for requested Transformer layers."""
    encoder.eval()
    ds = DownstreamCausalityDataset(items, include_labels=False)
    collator = DownstreamCausalityCollator(
        pad_token_id=pad_token_id,
        include_labels=False,
        record_metadata=True,
        return_metadata=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)
    use_amp = bool(device.type == "cuda")

    by_layer: Dict[int, List[np.ndarray]] = {int(l): [] for l in layers}
    for raw_batch in loader:
        meta = collator.last_batch_metadata
        assert meta is not None
        input_ids = raw_batch["input_ids"].to(device, non_blocking=True)
        attention_mask = raw_batch["attention_mask"].to(device, non_blocking=True)
        mention_spans = raw_batch["mention_spans"].to(device, non_blocking=True)
        mention_mask = raw_batch["mention_mask"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            outputs = encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            all_h = outputs.hidden_states

        for l in layers:
            pooled = EventCausalityClassifier.pool_mentions(
                all_h[l].float(), mention_spans, mention_mask
            ).cpu().numpy()
            for bi, nm in enumerate(meta.num_mentions):
                by_layer[l].append(pooled[bi, :nm].astype(np.float32))
    return by_layer


def _aggregate_event_level_embeddings(
    items: Sequence[Dict],
    win_embs: Sequence[np.ndarray],
    doc_by_id: Dict,
    mode: str = "mean",
) -> Tuple[np.ndarray, np.ndarray]:
    """Build ONE vector per unique (doc_id, event_id) to prevent coreference inflation."""
    grouped: Dict[Tuple[str, str], List[np.ndarray]] = defaultdict(list)
    for item, emb in zip(items, win_embs):
        did = item["doc_id"]
        for mi, eid in enumerate(item["mention_event_ids"]):
            grouped[(did, eid)].append(emb[mi])

    xs: List[np.ndarray] = []
    ys: List[int] = []
    for key in sorted(grouped.keys()):
        did, eid = key
        vecs = grouped[key]
        if mode == "mean":
            xs.append(np.mean(vecs, axis=0))
        elif mode == "first":
            xs.append(vecs[0])
        else:
            raise ValueError(f"Unknown aggregation mode={mode!r}")
        ys.append(1 if doc_by_id[did].events[eid].is_causal_participant else 0)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def _flatten_mention_embeddings(
    items: Sequence[Dict],
    win_embs: Sequence[np.ndarray],
    doc_by_id: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for item, emb in zip(items, win_embs):
        did = item["doc_id"]
        for mi, eid in enumerate(item["mention_event_ids"]):
            xs.append(emb[mi])
            ys.append(1 if doc_by_id[did].events[eid].is_causal_participant else 0)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def _build_pair_subset_indices(
    items: Sequence[Dict],
    doc_by_id: Dict,
    gold_keys: Set[Tuple[str, str, str]],
    subset_kind: str,
    max_neg_per_pos: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[int, int, int, str, str, str, int]]:
    """Pre-select identical candidate mention pairs across all encoders for Probe B/C.

    Returns tuples: ``(win_idx, src_mi, tgt_mi, doc_id, src_eid, tgt_eid, label)``.
    """
    pos_list: List[Tuple[int, int, int, str, str, str, int]] = []
    neg_list: List[Tuple[int, int, int, str, str, str, int]] = []

    for wi, item in enumerate(items):
        did = item["doc_id"]
        doc = doc_by_id[did]
        for s_i, t_i, s_eid, t_eid, lbl in zip(
            item["pair_src_idx"],
            item["pair_tgt_idx"],
            item["pair_src_event_ids"],
            item["pair_tgt_event_ids"],
            item["pair_labels"],
        ):
            y = int(lbl)
            if y == 1:
                pos_list.append((wi, int(s_i), int(t_i), did, s_eid, t_eid, 1))
            else:
                if subset_kind == "participant_matched":
                    if (
                        doc.events[s_eid].is_causal_participant
                        and doc.events[t_eid].is_causal_participant
                    ):
                        neg_list.append((wi, int(s_i), int(t_i), did, s_eid, t_eid, 0))
                elif subset_kind == "reverse_direction":
                    if (did, t_eid, s_eid) in gold_keys:
                        neg_list.append((wi, int(s_i), int(t_i), did, s_eid, t_eid, 0))
                else:
                    raise ValueError(f"Unknown subset_kind={subset_kind!r}")

    if max_neg_per_pos is not None and len(neg_list) > max_neg_per_pos * len(pos_list):
        rng = np.random.default_rng(seed)
        keep_idx = np.sort(
            rng.choice(len(neg_list), size=max_neg_per_pos * len(pos_list), replace=False)
        )
        neg_list = [neg_list[i] for i in keep_idx]

    return pos_list + neg_list


def _materialize_pair_features(
    win_embs: Sequence[np.ndarray],
    pair_specs: Sequence[Tuple[int, int, int, str, str, str, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(pair_specs)
    h = win_embs[0].shape[1]
    x = np.empty((n, 2 * h), dtype=np.float32)
    y = np.empty(n, dtype=np.int64)
    for idx, (wi, si, ti, _, _, _, lbl) in enumerate(pair_specs):
        emb = win_embs[wi]
        x[idx, :h] = emb[si]
        x[idx, h:] = emb[ti]
        y[idx] = lbl
    return x, y


def run_diagnostic_probes(
    mlm_ckpt_map: Dict[str, str],
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    stage6_frozen_group_fpr_csv: Path,
    stage6_frozen_dir_csv: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    participation_layers: Sequence[int] = (1, 2, 3, 4, 5, 6),
    pair_layers: Sequence[int] = (2, 4, 6),
    max_train_neg_per_pos: int = 5,
    c_reg: float = 1.0,
    max_iter: int = 500,
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Probes A, B, and C cleanly across M0-M4 using cached frozen representations."""
    pad_id = int(tokenizer.pad_token_id)

    train_items = load_downstream_jsonl_items(
        downstream_dir / "train_windows.jsonl",
        labels_path=downstream_dir / "train_labels.jsonl",
    )
    dev_items = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl",
        labels_path=downstream_dir / "internal_dev_labels.jsonl",
    )
    train_gold = load_gold_event_pairs(downstream_dir / "train_gold_event_pairs.jsonl")
    dev_gold = load_gold_event_pairs(downstream_dir / "internal_dev_gold_event_pairs.jsonl")
    train_docs = load_parsed_documents(train_parsed_jsonl)
    dev_docs = load_parsed_documents(dev_parsed_jsonl)

    tr_doc_by_id = {d.doc_id: d for d in train_docs}
    dv_doc_by_id = {d.doc_id: d for d in dev_docs}
    tr_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in train_gold}
    dv_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in dev_gold}

    # Identical candidate pair indices across ALL encoders M0-M4
    tr_pm_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "participant_matched",
        max_neg_per_pos=max_train_neg_per_pos, seed=seed,
    )
    dv_pm_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "participant_matched",
        max_neg_per_pos=None, seed=seed,  # FULL internal_dev participant-matched subset
    )
    tr_rev_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "reverse_direction",
        max_neg_per_pos=None, seed=seed,
    )
    dv_rev_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "reverse_direction",
        max_neg_per_pos=None, seed=seed,
    )

    all_layers = sorted(set(int(l) for l in participation_layers) | set(int(l) for l in pair_layers))
    conds = ["M0", "M1", "M2", "M3", "M4"]
    probe_rows: List[Dict[str, object]] = []

    for c in conds:
        mlm = AutoModelForMaskedLM.from_pretrained(mlm_ckpt_map[c])
        enc = mlm.roberta.to(device)
        enc.eval()

        tr_embs = _extract_split_layer_mention_embeddings(
            enc, train_items, all_layers, pad_id, device, batch_size=batch_size
        )
        dv_embs = _extract_split_layer_mention_embeddings(
            enc, dev_items, all_layers, pad_id, device, batch_size=batch_size
        )
        del enc, mlm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Probe A & Probe C (Layer-wise Causal Participation)
        for layer in participation_layers:
            # A1: Primary event-level mean-pooled (coref-deduplicated)
            xtr_ev, ytr_ev = _aggregate_event_level_embeddings(train_items, tr_embs[layer], tr_doc_by_id, mode="mean")
            xdv_ev, ydv_ev = _aggregate_event_level_embeddings(dev_items, dv_embs[layer], dv_doc_by_id, mode="mean")
            _, probs_ev = fit_l2_logistic_regression(
                xtr_ev, ytr_ev, xdv_ev, c_reg=c_reg, max_iter=max_iter, device=device
            )
            f1_d = _best_f1_and_at_05(probs_ev, ydv_ev)
            ap_ev = compute_average_precision(probs_ev.tolist(), ydv_ev.tolist())
            auroc_ev = _exact_auroc(probs_ev, ydv_ev)
            probe_rows.append(
                {
                    "probe_family": "probe_A_participation_event_mean",
                    "condition": c,
                    "layer": int(layer),
                    "eval_unit": "unique_event",
                    "n_train": int(len(ytr_ev)),
                    "n_eval": int(len(ydv_ev)),
                    "eval_pos_count": int(ydv_ev.sum()),
                    "eval_pos_prevalence": round(float(ydv_ev.mean()), 6),
                    "f1_tuned": round(f1_d["f1_tuned"], 6),
                    "f1_thr05": round(f1_d["f1_thr05"], 6),
                    "precision_tuned": round(f1_d["prec_tuned"], 6),
                    "recall_tuned": round(f1_d["rec_tuned"], 6),
                    "best_threshold": round(f1_d["best_thr"], 4),
                    "ap": round(float(ap_ev), 6),
                    "auroc": round(float(auroc_ev), 6),
                    "dir_rank_acc": None,
                }
            )

            # At final layer (layer 6), also run first-mention event-level & mention-level checks
            if int(layer) == 6:
                xtr_f, ytr_f = _aggregate_event_level_embeddings(train_items, tr_embs[layer], tr_doc_by_id, mode="first")
                xdv_f, ydv_f = _aggregate_event_level_embeddings(dev_items, dv_embs[layer], dv_doc_by_id, mode="first")
                _, probs_f = fit_l2_logistic_regression(
                    xtr_f, ytr_f, xdv_f, c_reg=c_reg, max_iter=max_iter, device=device
                )
                f1_f = _best_f1_and_at_05(probs_f, ydv_f)
                probe_rows.append(
                    {
                        "probe_family": "probe_A_participation_event_first_mention",
                        "condition": c,
                        "layer": 6,
                        "eval_unit": "unique_event",
                        "n_train": int(len(ytr_f)),
                        "n_eval": int(len(ydv_f)),
                        "eval_pos_count": int(ydv_f.sum()),
                        "eval_pos_prevalence": round(float(ydv_f.mean()), 6),
                        "f1_tuned": round(f1_f["f1_tuned"], 6),
                        "f1_thr05": round(f1_f["f1_thr05"], 6),
                        "precision_tuned": round(f1_f["prec_tuned"], 6),
                        "recall_tuned": round(f1_f["rec_tuned"], 6),
                        "best_threshold": round(f1_f["best_thr"], 4),
                        "ap": round(float(compute_average_precision(probs_f.tolist(), ydv_f.tolist())), 6),
                        "auroc": round(float(_exact_auroc(probs_f, ydv_f)), 6),
                        "dir_rank_acc": None,
                    }
                )

                xtr_m, ytr_m = _flatten_mention_embeddings(train_items, tr_embs[layer], tr_doc_by_id)
                xdv_m, ydv_m = _flatten_mention_embeddings(dev_items, dv_embs[layer], dv_doc_by_id)
                _, probs_m = fit_l2_logistic_regression(
                    xtr_m, ytr_m, xdv_m, c_reg=c_reg, max_iter=max_iter, device=device
                )
                f1_m = _best_f1_and_at_05(probs_m, ydv_m)
                probe_rows.append(
                    {
                        "probe_family": "probe_A_participation_mention_level",
                        "condition": c,
                        "layer": 6,
                        "eval_unit": "mention",
                        "n_train": int(len(ytr_m)),
                        "n_eval": int(len(ydv_m)),
                        "eval_pos_count": int(ydv_m.sum()),
                        "eval_pos_prevalence": round(float(ydv_m.mean()), 6),
                        "f1_tuned": round(f1_m["f1_tuned"], 6),
                        "f1_thr05": round(f1_m["f1_thr05"], 6),
                        "precision_tuned": round(f1_m["prec_tuned"], 6),
                        "recall_tuned": round(f1_m["rec_tuned"], 6),
                        "best_threshold": round(f1_m["best_thr"], 4),
                        "ap": round(float(compute_average_precision(probs_m.tolist(), ydv_m.tolist())), 6),
                        "auroc": round(float(_exact_auroc(probs_m, ydv_m)), 6),
                        "dir_rank_acc": None,
                    }
                )

        # Probe B & Probe C (Layer-wise Linear Pair Probes: participant-matched & reverse-direction)
        for layer in pair_layers:
            # B1: Participant-matched linear pair probe (event-level mean_logit aggregated on dev!)
            xtr_pm, ytr_pm = _materialize_pair_features(tr_embs[layer], tr_pm_specs)
            xdv_pm, _ = _materialize_pair_features(dv_embs[layer], dv_pm_specs)
            logits_pm, _ = fit_l2_logistic_regression(
                xtr_pm, ytr_pm, xdv_pm, c_reg=c_reg, max_iter=max_iter, device=device
            )
            mp_preds_pm = [
                MentionPairPrediction(doc_id=sp[3], src_event_id=sp[4], tgt_event_id=sp[5], logit=float(lg), gold_label=sp[6])
                for sp, lg in zip(dv_pm_specs, logits_pm)
            ]
            agg_pm = aggregate_mention_predictions_to_event_pairs(mp_preds_pm, aggregation="mean_logit")
            pm_keys = sorted(agg_pm.keys())
            pm_probs = np.array([agg_pm[k].probability for k in pm_keys], dtype=np.float64)
            pm_y = np.array([1 if k in dv_gold_keys else 0 for k in pm_keys], dtype=np.int64)
            f1_pm = _best_f1_and_at_05(pm_probs, pm_y)
            probe_rows.append(
                {
                    "probe_family": "probe_B_edge_linear_participant_matched",
                    "condition": c,
                    "layer": int(layer),
                    "eval_unit": "event_pair_participant_matched",
                    "n_train": int(len(ytr_pm)),
                    "n_eval": int(len(pm_y)),
                    "eval_pos_count": int(pm_y.sum()),
                    "eval_pos_prevalence": round(float(pm_y.mean()), 6),
                    "f1_tuned": round(f1_pm["f1_tuned"], 6),
                    "f1_thr05": round(f1_pm["f1_thr05"], 6),
                    "precision_tuned": round(f1_pm["prec_tuned"], 6),
                    "recall_tuned": round(f1_pm["rec_tuned"], 6),
                    "best_threshold": round(f1_pm["best_thr"], 4),
                    "ap": round(float(compute_average_precision(pm_probs.tolist(), pm_y.tolist())), 6),
                    "auroc": round(float(_exact_auroc(pm_probs, pm_y)), 6),
                    "dir_rank_acc": None,
                }
            )

            # B2: Reverse-direction hard-negative linear pair probe (event-level mean_logit aggregated on dev!)
            xtr_rv, ytr_rv = _materialize_pair_features(tr_embs[layer], tr_rev_specs)
            xdv_rv, _ = _materialize_pair_features(dv_embs[layer], dv_rev_specs)
            logits_rv, _ = fit_l2_logistic_regression(
                xtr_rv, ytr_rv, xdv_rv, c_reg=c_reg, max_iter=max_iter, device=device
            )
            mp_preds_rv = [
                MentionPairPrediction(doc_id=sp[3], src_event_id=sp[4], tgt_event_id=sp[5], logit=float(lg), gold_label=sp[6])
                for sp, lg in zip(dv_rev_specs, logits_rv)
            ]
            agg_rv = aggregate_mention_predictions_to_event_pairs(mp_preds_rv, aggregation="mean_logit")
            rv_keys = sorted(agg_rv.keys())
            rv_probs = np.array([agg_rv[k].probability for k in rv_keys], dtype=np.float64)
            rv_y = np.array([1 if k in dv_gold_keys else 0 for k in rv_keys], dtype=np.int64)
            f1_rv = _best_f1_and_at_05(rv_probs, rv_y)
            # Exact directional rank accuracy: score(A->B) > score(B->A)
            n_dir_tot = 0
            n_dir_ok = 0
            for k in rv_keys:
                if k in dv_gold_keys:
                    rk = (k[0], k[2], k[1])
                    if rk in agg_rv:
                        n_dir_tot += 1
                        if agg_rv[k].aggregated_logit > agg_rv[rk].aggregated_logit:
                            n_dir_ok += 1
            dir_acc = n_dir_ok / max(1, n_dir_tot)
            probe_rows.append(
                {
                    "probe_family": "probe_B_edge_linear_reverse_direction",
                    "condition": c,
                    "layer": int(layer),
                    "eval_unit": "event_pair_fwd_vs_rev",
                    "n_train": int(len(ytr_rv)),
                    "n_eval": int(len(rv_y)),
                    "eval_pos_count": int(rv_y.sum()),
                    "eval_pos_prevalence": round(float(rv_y.mean()), 6),
                    "f1_tuned": round(f1_rv["f1_tuned"], 6),
                    "f1_thr05": round(f1_rv["f1_thr05"], 6),
                    "precision_tuned": round(f1_rv["prec_tuned"], 6),
                    "recall_tuned": round(f1_rv["rec_tuned"], 6),
                    "best_threshold": round(f1_rv["best_thr"], 4),
                    "ap": round(float(compute_average_precision(rv_probs.tolist(), rv_y.tolist())), 6),
                    "auroc": round(float(_exact_auroc(rv_probs, rv_y)), 6),
                    "dir_rank_acc": round(float(dir_acc), 6),
                }
            )

        del tr_embs, dv_embs
        gc.collect()

    # Append reused Stage 6 frozen MLP probe results (Layer 6) for direct side-by-side comparison
    import csv

    seen_s6_pm = set()
    with stage6_frozen_group_fpr_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["mode"] == "frozen" and row["condition"] not in seen_s6_pm:
                seen_s6_pm.add(row["condition"])
                probe_rows.append(
                    {
                        "probe_family": "probe_B_stage6_frozen_mlp_participant_matched",
                        "condition": row["condition"],
                        "layer": 6,
                        "eval_unit": "event_pair_participant_matched",
                        "n_train": 1916910,
                        "n_eval": 42278,
                        "eval_pos_count": 3452,
                        "eval_pos_prevalence": round(3452 / 42278, 6),
                        "f1_tuned": float(row["participant_matched_f1"]),
                        "f1_thr05": None,
                        "precision_tuned": None,
                        "recall_tuned": None,
                        "best_threshold": float(row["threshold"]),
                        "ap": float(row["participant_matched_ap"]),
                        "auroc": float(row["participant_matched_auroc"]),
                        "dir_rank_acc": None,
                    }
                )
    with stage6_frozen_dir_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["mode"] == "frozen":
                probe_rows.append(
                    {
                        "probe_family": "probe_B_stage6_frozen_mlp_reverse_direction",
                        "condition": row["condition"],
                        "layer": 6,
                        "eval_unit": "event_pair_fwd_vs_rev",
                        "n_train": 1916910,
                        "n_eval": int(row["n_eligible_reverse_negatives"]) * 2,
                        "eval_pos_count": int(row["n_eligible_reverse_negatives"]),
                        "eval_pos_prevalence": 0.5,
                        "f1_tuned": None,
                        "f1_thr05": None,
                        "precision_tuned": None,
                        "recall_tuned": None,
                        "best_threshold": float(row["threshold"]),
                        "ap": None,
                        "auroc": None,
                        "dir_rank_acc": round(float(row["correct_direction_rank_rate"]), 6),
                    }
                )

    return {
        "probe_protocol": {
            "classifier": "L2-regularized LogisticRegression (exact convex L-BFGS-B, balanced class weights, train z-score)",
            "c_reg": c_reg,
            "participation_layers": list(participation_layers),
            "pair_layers": list(pair_layers),
            "max_train_neg_per_pos_participant_matched": max_train_neg_per_pos,
            "train_pm_mention_pairs": len(tr_pm_specs),
            "dev_pm_mention_pairs": len(dv_pm_specs),
            "train_rev_mention_pairs": len(tr_rev_specs),
            "dev_rev_mention_pairs": len(dv_rev_specs),
        },
        "diagnostic_probe_rows": probe_rows,
    }
