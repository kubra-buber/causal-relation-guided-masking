"""Stage 12 ESL symmetric relational_h128 classifier, checkpoint verifier, dev pilot, and resumable trainer.

Key design guarantees:
  - Reuses the exact DistilRoBERTa-base encoder and parameter-matched relational_h128 MLP head:
      z_AB = concat(h_A, h_B, h_A - h_B, h_A * h_B) -> Linear(3072, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1)
  - Primary undirected ESL convention uses exact symmetric scoring:
      s_undir({A, B}) = 0.5 * (f_theta(h_A, h_B) + f_theta(h_B, h_A))
    which is strictly order-invariant with zero extra parameters.
  - Explicitly pools exact subword index lists per mention so BOTH contiguous multi-token and
    all 30 discontinuous ESL mentions are mean-pooled cleanly without intervening-token contamination.
  - Strictly excludes test-fold topics from training, class-weight estimation, early stopping,
    checkpoint selection, and threshold tuning (all selection occurs on dev Topics 37 & 41 ONLY).
  - Verifies zero aux_head keys in imported Stage 11 checkpoints, exact SHA-256 encoder hashes,
    frozen encoder weight immutability (before vs. after SHA-256), and identical fresh pair_head
    initialization across all conditions within every (mode, seed, fold).
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoModelForMaskedLM, get_linear_schedule_with_warmup

from src.downstream_trainer import set_all_seeds
from src.evaluation import compute_average_precision
from src.mlm_trainer import compute_state_dict_sha256
from src.relational_readout import build_pair_features, compute_pair_feature_dim


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class ESLSymmetricRelationalClassifier(nn.Module):
    """DistilRoBERTa encoder + exact subword-index mention pooling + symmetric relational_h128 MLP."""

    def __init__(
        self,
        encoder_checkpoint: str,
        mlp_hidden_size: int = 128,
        mlp_dropout: float = 0.1,
        freeze_encoder: bool = False,
        pair_chunk_size: int = 2048,
        pair_representation: str = "relational",
    ) -> None:
        super().__init__()
        # Preserve global RNG across pretrained encoder loading so missing unused pooler
        # weights never perturb pair_head initialization across M0 vs intermediate encoders!
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        self.encoder = AutoModel.from_pretrained(encoder_checkpoint)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)

        self.hidden_size = int(self.encoder.config.hidden_size)
        self.mlp_hidden_size = int(mlp_hidden_size)
        self.mlp_dropout = float(mlp_dropout)
        self.freeze_encoder = bool(freeze_encoder)
        self.pair_chunk_size = int(pair_chunk_size)
        self.pair_representation = str(pair_representation)

        in_dim = compute_pair_feature_dim(self.hidden_size, self.pair_representation)
        self.pair_head = nn.Sequential(
            nn.Linear(in_dim, self.mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(self.mlp_dropout),
            nn.Linear(self.mlp_hidden_size, 1),
        )

        if self.freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()

    def train(self, mode: bool = True) -> "ESLSymmetricRelationalClassifier":
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode_and_pool_mentions(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mention_subword_indices: List[List[List[int]]],
    ) -> List[torch.Tensor]:
        """Encode windows once and mean-pool exact subword index lists per mention (handles discontinuous spans!)."""
        if self.freeze_encoder:
            with torch.no_grad():
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state  # (B, L, H)
        device = hidden.device

        pooled_per_win: List[torch.Tensor] = []
        for bi, win_mentions in enumerate(mention_subword_indices):
            if not win_mentions:
                pooled_per_win.append(hidden.new_zeros((0, self.hidden_size)))
                continue
            # Vectorized mean pooling via flat gather + index_add_ (works for both contiguous & discontinuous spans!)
            flat_toks: List[int] = []
            flat_mids: List[int] = []
            counts: List[float] = []
            for mi, sidxs in enumerate(win_mentions):
                flat_toks.extend(sidxs)
                flat_mids.extend([mi] * len(sidxs))
                counts.append(float(len(sidxs)))
            tok_t = torch.tensor(flat_toks, dtype=torch.long, device=device)
            mid_t = torch.tensor(flat_mids, dtype=torch.long, device=device)
            cnt_t = torch.tensor(counts, dtype=hidden.dtype, device=device).unsqueeze(-1).clamp_min(1.0)
            selected = hidden[bi].index_select(0, tok_t)  # (sum_len, H)
            acc = hidden.new_zeros((len(win_mentions), self.hidden_size))
            acc.index_add_(0, mid_t, selected)
            pooled_per_win.append(acc / cnt_t)
        return pooled_per_win

    def score_symmetric_pairs(self, h_a: torch.Tensor, h_b: torch.Tensor) -> torch.Tensor:
        """Exact symmetric undirected logit: 0.5 * (f_theta(h_A, h_B) + f_theta(h_B, h_A))."""
        n = int(h_a.shape[0])
        if n == 0:
            return h_a.new_zeros((0,), dtype=torch.float32)
        chunks: List[torch.Tensor] = []
        for start in range(0, n, self.pair_chunk_size):
            ha = h_a[start : start + self.pair_chunk_size]
            hb = h_b[start : start + self.pair_chunk_size]
            z_ab = build_pair_features(ha, hb, self.pair_representation)
            z_ba = build_pair_features(hb, ha, self.pair_representation)
            s_ab = self.pair_head(z_ab).squeeze(-1)
            s_ba = self.pair_head(z_ba).squeeze(-1)
            chunks.append(0.5 * (s_ab + s_ba))
        return torch.cat(chunks, dim=0)


class ESLWindowDataset(Dataset):
    def __init__(self, window_items: Sequence[Dict[str, object]]) -> None:
        self.items = [w for w in window_items if len(w["pair_labels"]) > 0]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return self.items[idx]


def make_esl_collate_fn(pad_token_id: int):
    def _collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        max_len = max(len(x["input_ids"]) for x in batch)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for bi, x in enumerate(batch):
            seq = x["input_ids"]
            input_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[bi, : len(seq)] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "mention_subword_indices": [x["mention_subword_indices"] for x in batch],
            "pair_src_idx": [torch.tensor(x["pair_src_idx"], dtype=torch.long) for x in batch],
            "pair_tgt_idx": [torch.tensor(x["pair_tgt_idx"], dtype=torch.long) for x in batch],
            "pair_labels": [torch.tensor(x["pair_labels"], dtype=torch.float32) for x in batch],
            "pair_meta": [x["pair_meta"] for x in batch],
            "window_ids": [x["window_id"] for x in batch],
        }

    return _collate


@dataclass
class ESLCachedWindow:
    window_id: str
    mention_repr: torch.Tensor  # (M, H) float32 CPU
    pair_src_idx: torch.Tensor
    pair_tgt_idx: torch.Tensor
    pair_labels: torch.Tensor
    pair_meta: List[Dict[str, object]]


@torch.no_grad()
def build_esl_frozen_cache(
    model: ESLSymmetricRelationalClassifier,
    dataset: ESLWindowDataset,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 8,
    fp16: bool = True,
) -> List[ESLCachedWindow]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=make_esl_collate_fn(pad_token_id))
    use_amp = bool(fp16 and device.type == "cuda")
    cache: List[ESLCachedWindow] = []
    for batch in loader:
        inp = batch["input_ids"].to(device, non_blocking=True)
        att = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pooled_list = model.encode_and_pool_mentions(inp, att, batch["mention_subword_indices"])
        for bi, mrepr in enumerate(pooled_list):
            cache.append(
                ESLCachedWindow(
                    window_id=batch["window_ids"][bi],
                    mention_repr=mrepr.float().cpu(),
                    pair_src_idx=batch["pair_src_idx"][bi],
                    pair_tgt_idx=batch["pair_tgt_idx"][bi],
                    pair_labels=batch["pair_labels"][bi],
                    pair_meta=batch["pair_meta"][bi],
                )
            )
    return cache


def evaluate_esl_predictions(
    preds: Sequence[Dict[str, object]],
    gold_records: Sequence[Dict[str, object]],
    threshold: float,
) -> Dict[str, object]:
    """Compute exact End-to-End (counting unreachable gold pairs as FN) and Candidate-Restricted ESL metrics."""
    unreachable_total = sum(1 for g in gold_records if not g["reachable"])
    unreachable_intra = sum(1 for g in gold_records if (not g["reachable"]) and g["is_intra_sentence"])
    unreachable_cross = sum(1 for g in gold_records if (not g["reachable"]) and (not g["is_intra_sentence"]))

    def _metrics(subset: Sequence[Dict[str, object]], unreach_fn: int) -> Dict[str, float | int]:
        tp = fp = fn_cand = tn = 0
        probs: List[float] = []
        ys: List[int] = []
        for p in subset:
            prob = float(p["prob"])
            y = int(p["label"])
            probs.append(prob)
            ys.append(y)
            pred = 1 if prob >= threshold else 0
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 1 and y == 0:
                fp += 1
            elif pred == 0 and y == 1:
                fn_cand += 1
            else:
                tn += 1
        fn_e2e = fn_cand + unreach_fn
        p_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_c = tp / (tp + fn_cand) if (tp + fn_cand) > 0 else 0.0
        f1_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        ap_c = float(compute_average_precision(probs, ys)) if sum(ys) > 0 else 0.0

        total_gold = tp + fn_e2e
        r_e = tp / total_gold if total_gold > 0 else 0.0
        f1_e = (2.0 * p_c * r_e / (p_c + r_e)) if (p_c + r_e) > 0 else 0.0
        # End-to-end AP scales candidate AP by reachable positive fraction (unreachable positives have 0 recall gain)
        reach_pos = tp + fn_cand
        ap_e = ap_c * (reach_pos / total_gold) if total_gold > 0 else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn_cand": fn_cand,
            "fn_e2e": fn_e2e,
            "tn": tn,
            "unreachable_fn": unreach_fn,
            "cand_precision": p_c,
            "cand_recall": r_c,
            "cand_f1": f1_c,
            "cand_ap": ap_c,
            "e2e_precision": p_c,
            "e2e_recall": r_e,
            "e2e_f1": f1_e,
            "e2e_ap": ap_e,
        }

    overall = _metrics(preds, unreachable_total)
    intra = _metrics([p for p in preds if p["is_intra_sentence"]], unreachable_intra)
    cross = _metrics([p for p in preds if not p["is_intra_sentence"]], unreachable_cross)

    # Participant-matched subset (Group 2: both endpoints participate in some gold causal relation in doc)
    pm_sub = [p for p in preds if int(p["participant_group"]) == 2]
    pm_probs = [float(p["prob"]) for p in pm_sub]
    pm_ys = [int(p["label"]) for p in pm_sub]
    pm_ap = float(compute_average_precision(pm_probs, pm_ys)) if sum(pm_ys) > 0 else 0.0

    # Group 0/1/2 negative FPRs
    grp_fprs = {}
    for g in (0, 1, 2):
        negs = [p for p in preds if int(p["label"]) == 0 and int(p["participant_group"]) == g]
        grp_fprs[f"group{g}_fpr"] = (
            sum(1 for p in negs if float(p["prob"]) >= threshold) / max(1, len(negs))
        )

    # Relation-type recalls (end-to-end)
    rel_recalls = {}
    for rt in ("PRECONDITION", "FALLING_ACTION"):
        tot_rt = sum(1 for g in gold_records if g["rel_type"] == rt)
        tp_rt = sum(1 for p in preds if p["rel_type"] == rt and int(p["label"]) == 1 and float(p["prob"]) >= threshold)
        rel_recalls[f"{rt.lower()}_recall"] = tp_rt / max(1, tot_rt)

    # Distance-bin recalls (end-to-end: 0-15w, 16-60w, 61+w)
    dist_bins = [("dist_near_0_15_recall", 0, 15), ("dist_mid_16_60_recall", 16, 60), ("dist_far_61_plus_recall", 61, 10**9)]
    dist_recalls = {}
    for k, lo, hi in dist_bins:
        tot_d = sum(1 for g in gold_records if lo <= int(g["word_distance"]) <= hi)
        tp_d = sum(1 for p in preds if int(p["label"]) == 1 and lo <= int(p["word_distance"]) <= hi and float(p["prob"]) >= threshold)
        dist_recalls[k] = tp_d / max(1, tot_d)

    return {
        "threshold": float(threshold),
        **overall,
        "intra_e2e_f1": float(intra["e2e_f1"]),
        "intra_e2e_ap": float(intra["e2e_ap"]),
        "intra_cand_f1": float(intra["cand_f1"]),
        "intra_cand_ap": float(intra["cand_ap"]),
        "intra_e2e_precision": float(intra["e2e_precision"]),
        "intra_e2e_recall": float(intra["e2e_recall"]),
        "cross_e2e_f1": float(cross["e2e_f1"]),
        "cross_e2e_ap": float(cross["e2e_ap"]),
        "cross_cand_f1": float(cross["cand_f1"]),
        "cross_cand_ap": float(cross["cand_ap"]),
        "cross_e2e_precision": float(cross["e2e_precision"]),
        "cross_e2e_recall": float(cross["e2e_recall"]),
        "participant_matched_ap": pm_ap,
        **grp_fprs,
        **rel_recalls,
        **dist_recalls,
    }


def select_best_esl_threshold_on_dev(
    dev_preds: Sequence[Dict[str, object]],
    dev_gold: Sequence[Dict[str, object]],
    step: float = 0.02,
) -> Tuple[float, Dict[str, object]]:
    """Select decision threshold strictly on dev topics (37, 41) maximizing End-to-End F1 (vectorized)."""
    unreach = sum(1 for g in dev_gold if not g["reachable"])
    probs = np.array([float(p["prob"]) for p in dev_preds], dtype=np.float64)
    ys = np.array([int(p["label"]) for p in dev_preds], dtype=np.int64)
    total_gold = int(ys.sum()) + unreach

    best_thr = 0.50
    best_f1 = -1.0
    grid = [round(x, 4) for x in np.arange(0.10, 0.96, step).tolist()]
    for thr in grid:
        pred = probs >= thr
        tp = int((pred & (ys == 1)).sum())
        fp = int((pred & (ys == 0)).sum())
        denom = 2 * tp + fp + (total_gold - tp)
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 + 1e-9:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, evaluate_esl_predictions(dev_preds, dev_gold, threshold=best_thr)


@torch.no_grad()
def _predict_from_esl_cache(
    model: ESLSymmetricRelationalClassifier,
    cache: Sequence[ESLCachedWindow],
    device: torch.device,
    batch_size: int = 16,
) -> List[Dict[str, object]]:
    model.eval()
    preds: List[Dict[str, object]] = []
    for start in range(0, len(cache), batch_size):
        chunk = cache[start : start + batch_size]
        hs_l, ht_l, metas = [], [], []
        for item in chunk:
            if item.pair_src_idx.numel() == 0:
                continue
            hs_l.append(item.mention_repr[item.pair_src_idx])
            ht_l.append(item.mention_repr[item.pair_tgt_idx])
            metas.extend(item.pair_meta)
        if not hs_l:
            continue
        logits = model.score_symmetric_pairs(
            torch.cat(hs_l, dim=0).to(device), torch.cat(ht_l, dim=0).to(device)
        ).float().cpu()
        probs = torch.sigmoid(logits).tolist()
        for lg, pr, meta in zip(logits.tolist(), probs, metas):
            preds.append({**meta, "logit": round(float(lg), 6), "prob": round(float(pr), 6)})
    return preds


@torch.no_grad()
def _predict_end_to_end_esl(
    model: ESLSymmetricRelationalClassifier,
    dataset: ESLWindowDataset,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 8,
    fp16: bool = True,
) -> List[Dict[str, object]]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=make_esl_collate_fn(pad_token_id))
    use_amp = bool(fp16 and device.type == "cuda")
    preds: List[Dict[str, object]] = []
    for batch in loader:
        inp = batch["input_ids"].to(device, non_blocking=True)
        att = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            pooled_list = model.encode_and_pool_mentions(inp, att, batch["mention_subword_indices"])
            hs_l, ht_l, metas = [], [], []
            for bi, mrepr in enumerate(pooled_list):
                if batch["pair_src_idx"][bi].numel() == 0:
                    continue
                hs_l.append(mrepr[batch["pair_src_idx"][bi].to(device)])
                ht_l.append(mrepr[batch["pair_tgt_idx"][bi].to(device)])
                metas.extend(batch["pair_meta"][bi])
            if not hs_l:
                continue
            logits = model.score_symmetric_pairs(torch.cat(hs_l, dim=0), torch.cat(ht_l, dim=0)).float().cpu()
        probs = torch.sigmoid(logits).tolist()
        for lg, pr, meta in zip(logits.tolist(), probs, metas):
            preds.append({**meta, "logit": round(float(lg), 6), "prob": round(float(pr), 6)})
    return preds


def _compute_fold_pos_weight(train_windows: Sequence[Dict[str, object]], mode: str, cap: float) -> float:
    n_pos = sum(sum(int(y) for y in w["pair_labels"]) for w in train_windows)
    n_tot = sum(len(w["pair_labels"]) for w in train_windows)
    n_neg = n_tot - n_pos
    raw_ratio = float(n_neg) / max(1.0, float(n_pos))
    if mode == "fold_train_ratio_capped":
        return min(float(cap), raw_ratio)
    if mode == "fold_train_sqrt":
        return math.sqrt(raw_ratio)
    return float(cap)


def resolve_stage12_encoder_checkpoints(cfg: Dict, repo_root: Path) -> Dict[str, Dict[int, Dict[str, object]]]:
    """Resolve all Stage 12 imported encoder paths & expected SHA-256s without touching held_out_eval."""
    import csv

    seeds = [int(s) for s in cfg["conditions"]["seeds"]]
    out: Dict[str, Dict[int, Dict[str, object]]] = {}

    # M0 (base distilroberta-base)
    out["M0"] = {
        s: {"checkpoint": str(cfg["model"]["base_checkpoint"]), "source_stage": "base", "expected_sha256": None, "check_no_aux": False}
        for s in seeds
    }

    # Stage 11 encoders: M2-S11, M7, M8
    s11_csv = repo_root / cfg["inputs"]["stage11_mlm_results_csv"]
    s11_sha: Dict[Tuple[str, int], str] = {}
    with s11_csv.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            s11_sha[(str(r["condition"]), int(r["seed"]))] = str(r["encoder_state_sha256"])

    for label, s11_cond in [("M2-S11", "M2"), ("M7", "M7"), ("M8", "M8")]:
        out[label] = {}
        for s in seeds:
            cpath = repo_root / "checkpoints/stage11/mlm" / s11_cond / f"seed{s}"
            out[label][s] = {
                "checkpoint": str(cpath),
                "source_stage": "stage11",
                "expected_sha256": s11_sha[(s11_cond, s)],
                "check_no_aux": True,
            }

    # Stage 9B dedicated 500-update encoders: M2-S9B, M3, M4, M5, M6
    s9b_man = json.loads((repo_root / cfg["inputs"]["stage9b_manifest_json"]).read_text(encoding="utf-8"))
    s9b_mlm = s9b_man["mlm_checkpoints"]
    for label, s9b_cond in [("M2-S9B", "M2"), ("M3", "M3"), ("M4", "M4"), ("M5", "M5"), ("M6", "M6")]:
        out[label] = {}
        for s in seeds:
            ent = s9b_mlm[f"{s9b_cond}_s{s}"]
            cdir = Path(str(ent["checkpoint_dir"]))
            if not cdir.is_absolute():
                cdir = repo_root / cdir
            out[label][s] = {
                "checkpoint": str(cdir),
                "source_stage": "stage9b",
                "expected_sha256": str(ent["encoder_state_sha256"]),
                "check_no_aux": True,
            }
    return out


def verify_all_stage12_imported_checkpoints(
    encoder_map: Dict[str, Dict[int, Dict[str, object]]],
    conditions_to_verify: Sequence[str],
) -> Dict[str, object]:
    """Verify SHA-256 integrity and absence of aux_head keys for all imported Stage 12 encoders."""
    results = []
    all_ok = True
    for cond in conditions_to_verify:
        for seed, info in sorted(encoder_map[cond].items()):
            cpath = str(info["checkpoint"])
            if cond == "M0":
                m = AutoModel.from_pretrained(cpath)
                sha = compute_state_dict_sha256(m)
                del m
                results.append(
                    {
                        "condition": cond,
                        "seed": seed,
                        "source_stage": info["source_stage"],
                        "checkpoint": cpath,
                        "encoder_state_sha256": sha,
                        "expected_sha256": None,
                        "sha256_match": True,
                        "aux_head_keys_found": 0,
                        "verified": True,
                    }
                )
                continue

            p = Path(cpath)
            exists = (p / "model.safetensors").exists() or (p / "pytorch_model.bin").exists()
            if not exists:
                all_ok = False
                results.append({"condition": cond, "seed": seed, "checkpoint": cpath, "verified": False, "error": "missing"})
                continue
            m = AutoModelForMaskedLM.from_pretrained(str(p))
            aux_keys = [k for k in m.state_dict().keys() if "aux" in k.lower()]
            sha = compute_state_dict_sha256(m.base_model)
            del m
            sha_ok = (info["expected_sha256"] is None) or (sha == info["expected_sha256"])
            ok = bool(sha_ok and len(aux_keys) == 0)
            if not ok:
                all_ok = False
            results.append(
                {
                    "condition": cond,
                    "seed": seed,
                    "source_stage": info["source_stage"],
                    "checkpoint": cpath,
                    "encoder_state_sha256": sha,
                    "expected_sha256": info["expected_sha256"],
                    "sha256_match": sha_ok,
                    "aux_head_keys_found": len(aux_keys),
                    "verified": ok,
                }
            )
    return {
        "num_entries_checked": len(results),
        "all_verified": all_ok,
        "entries": results,
    }


def run_single_esl_fold(
    condition: str,
    mode: str,
    seed: int,
    fold_id: int,
    encoder_checkpoint: str,
    train_windows: Sequence[Dict[str, object]],
    dev_windows: Sequence[Dict[str, object]],
    dev_gold: Sequence[Dict[str, object]],
    test_windows: Sequence[Dict[str, object]],
    test_gold: Sequence[Dict[str, object]],
    pad_token_id: int,
    cfg: Dict,
    device: torch.device,
    pred_out_path: Path,
    ckpt_out_dir: Optional[Path] = None,
    save_checkpoint_weights: bool = False,
    evaluate_test: bool = True,
) -> Dict[str, object]:
    """Train one (mode, condition, seed, fold) ESL downstream classifier and evaluate strictly once on test fold."""
    t0 = time.perf_counter()
    ds_cfg = cfg["downstream"]
    m_cfg = ds_cfg["frozen"] if mode == "frozen" else ds_cfg["finetuned"]
    mod_cfg = cfg["model"]

    # Deterministic paired seed per (seed, fold) so all conditions share exact head init & data order!
    pair_seed = int(seed) * 100 + int(fold_id)
    set_all_seeds(pair_seed)

    pos_weight = _compute_fold_pos_weight(
        train_windows,
        mode=str(ds_cfg["pos_weight_mode"]),
        cap=float(ds_cfg["pos_weight_cap"]),
    )
    pw_tensor = torch.tensor([pos_weight], device=device, dtype=torch.float32)

    train_ds = ESLWindowDataset(train_windows)
    dev_ds = ESLWindowDataset(dev_windows)
    test_ds = ESLWindowDataset(test_windows) if evaluate_test else None

    model = ESLSymmetricRelationalClassifier(
        encoder_checkpoint=encoder_checkpoint,
        mlp_hidden_size=int(mod_cfg["mlp_hidden_size"]),
        mlp_dropout=float(mod_cfg["mlp_dropout"]),
        freeze_encoder=(mode == "frozen"),
        pair_chunk_size=int(mod_cfg["pair_chunk_size"]),
        pair_representation=str(mod_cfg["pair_representation"]),
    ).to(device)

    init_pair_head_sha = compute_state_dict_sha256(model.pair_head)
    enc_sha_before = compute_state_dict_sha256(model.encoder) if mode == "frozen" else None

    epochs = int(m_cfg["epochs"])
    patience = int(m_cfg["early_stopping_patience"])
    thr_step = float(ds_cfg.get("threshold_grid_step", 0.02))
    use_amp = bool(m_cfg.get("fp16", True) and device.type == "cuda")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_dev_f1 = -1.0
    best_epoch = 0
    best_thr = float(ds_cfg["default_threshold"])
    best_dev_ev: Dict[str, object] = {}
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, object]] = []
    no_improve = 0
    nonfinite_skips = 0

    if mode == "frozen":
        bsz = int(m_cfg["batch_size"])
        tr_cache = build_esl_frozen_cache(model, train_ds, pad_token_id, device, batch_size=bsz, fp16=use_amp)
        dv_cache = build_esl_frozen_cache(model, dev_ds, pad_token_id, device, batch_size=bsz, fp16=use_amp)
        te_cache = (
            build_esl_frozen_cache(model, test_ds, pad_token_id, device, batch_size=bsz, fp16=use_amp)
            if (evaluate_test and test_ds is not None)
            else None
        )

        # Optimizer updates pair_head ONLY
        no_decay = ("bias", "LayerNorm.weight")
        pg = [
            {"params": [p for n, p in model.pair_head.named_parameters() if not any(nd in n for nd in no_decay)], "lr": float(m_cfg["lr_head"]), "weight_decay": float(m_cfg["weight_decay"])},
            {"params": [p for n, p in model.pair_head.named_parameters() if any(nd in n for nd in no_decay)], "lr": float(m_cfg["lr_head"]), "weight_decay": 0.0},
        ]
        steps_per_ep = math.ceil(len(tr_cache) / bsz)
        total_steps = max(1, steps_per_ep * epochs)
        optimizer = torch.optim.AdamW(pg)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(round(total_steps * float(m_cfg["warmup_ratio"]))), total_steps)

        for ep in range(1, epochs + 1):
            model.train()
            rng = random.Random(pair_seed * 100003 + ep * 9973)
            order = list(range(len(tr_cache)))
            rng.shuffle(order)

            loss_sum_ep = 0.0
            pairs_ep = 0
            for start in range(0, len(order), bsz):
                idxs = order[start : start + bsz]
                hs_l, ht_l, ys_l = [], [], []
                for idx in idxs:
                    it = tr_cache[idx]
                    if it.pair_src_idx.numel() == 0:
                        continue
                    hs_l.append(it.mention_repr[it.pair_src_idx])
                    ht_l.append(it.mention_repr[it.pair_tgt_idx])
                    ys_l.append(it.pair_labels)
                if not hs_l:
                    continue
                hs = torch.cat(hs_l, dim=0).to(device)
                ht = torch.cat(ht_l, dim=0).to(device)
                ys = torch.cat(ys_l, dim=0).to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model.score_symmetric_pairs(hs, ht).float()
                lsum = F.binary_cross_entropy_with_logits(logits, ys, pos_weight=pw_tensor, reduction="sum")
                loss = lsum / float(ys.numel())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.pair_head.parameters(), float(m_cfg["max_grad_norm"]))
                optimizer.step()
                scheduler.step()
                loss_sum_ep += float(lsum.item())
                pairs_ep += int(ys.numel())

            dev_preds = _predict_from_esl_cache(model, dv_cache, device=device)
            thr, dev_ev = select_best_esl_threshold_on_dev(dev_preds, dev_gold, step=thr_step)
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(loss_sum_ep / max(1, pairs_ep), 6),
                    "dev_e2e_f1": round(float(dev_ev["e2e_f1"]), 6),
                    "dev_e2e_ap": round(float(dev_ev["e2e_ap"]), 6),
                    "dev_thr": thr,
                }
            )
            if float(dev_ev["e2e_f1"]) > best_dev_f1 + 1e-6:
                best_dev_f1 = float(dev_ev["e2e_f1"])
                best_epoch = ep
                best_thr = thr
                best_dev_ev = dev_ev
                best_state = {k: v.detach().cpu().clone() for k, v in model.pair_head.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        assert best_state is not None
        model.pair_head.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        enc_sha_after = compute_state_dict_sha256(model.encoder)
        frozen_immutable = (enc_sha_before == enc_sha_after)
        assert frozen_immutable, "Frozen encoder weights changed!"

        test_preds = (
            _predict_from_esl_cache(model, te_cache, device=device)
            if (evaluate_test and te_cache is not None)
            else []
        )
        del tr_cache, dv_cache, te_cache
    else:
        mbsz = int(m_cfg["microbatch_size"])
        gaccum = int(m_cfg["grad_accum_steps"])
        eval_bsz = int(m_cfg["eval_batch_size"])
        no_decay = ("bias", "LayerNorm.weight")
        pg = [
            {"params": [p for n, p in model.encoder.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "lr": float(m_cfg["lr_encoder"]), "weight_decay": float(m_cfg["weight_decay"])},
            {"params": [p for n, p in model.encoder.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "lr": float(m_cfg["lr_encoder"]), "weight_decay": 0.0},
            {"params": [p for n, p in model.pair_head.named_parameters() if p.requires_grad and not any(nd in n for nd in no_decay)], "lr": float(m_cfg["lr_head"]), "weight_decay": float(m_cfg["weight_decay"])},
            {"params": [p for n, p in model.pair_head.named_parameters() if p.requires_grad and any(nd in n for nd in no_decay)], "lr": float(m_cfg["lr_head"]), "weight_decay": 0.0},
        ]
        mbs_per_ep = math.ceil(len(train_ds) / mbsz)
        opt_per_ep = math.ceil(mbs_per_ep / gaccum)
        total_steps = max(1, opt_per_ep * epochs)
        optimizer = torch.optim.AdamW(pg)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(round(total_steps * float(m_cfg["warmup_ratio"]))), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        collate_fn = make_esl_collate_fn(pad_token_id)

        for ep in range(1, epochs + 1):
            model.train()
            rng = random.Random(pair_seed * 100003 + ep * 9973)
            order = list(range(len(train_ds)))
            rng.shuffle(order)

            loss_sum_ep = 0.0
            pairs_ep = 0
            batches = [collate_fn([train_ds[i] for i in order[s : s + mbsz]]) for s in range(0, len(order), mbsz)]

            for gstart in range(0, len(batches), gaccum):
                group = batches[gstart : gstart + gaccum]
                v_total = sum(sum(int(t.numel()) for t in b["pair_labels"]) for b in group)
                if v_total <= 0:
                    continue
                optimizer.zero_grad(set_to_none=True)
                aborted = False
                for b in group:
                    inp = b["input_ids"].to(device, non_blocking=True)
                    att = b["attention_mask"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        pooled = model.encode_and_pool_mentions(inp, att, b["mention_subword_indices"])
                        hs_l, ht_l, ys_l = [], [], []
                        for bi, mrepr in enumerate(pooled):
                            if b["pair_src_idx"][bi].numel() == 0:
                                continue
                            hs_l.append(mrepr[b["pair_src_idx"][bi].to(device)])
                            ht_l.append(mrepr[b["pair_tgt_idx"][bi].to(device)])
                            ys_l.append(b["pair_labels"][bi].to(device))
                        if not hs_l:
                            continue
                        logits = model.score_symmetric_pairs(torch.cat(hs_l, dim=0), torch.cat(ht_l, dim=0)).float()
                        ys = torch.cat(ys_l, dim=0)
                        lsum = F.binary_cross_entropy_with_logits(logits, ys, pos_weight=pw_tensor, reduction="sum")
                        scaled = lsum / float(v_total)
                    if not torch.isfinite(scaled):
                        nonfinite_skips += 1
                        optimizer.zero_grad(set_to_none=True)
                        aborted = True
                        break
                    scaler.scale(scaled).backward()
                    loss_sum_ep += float(lsum.item())
                    pairs_ep += int(ys.numel())

                if not aborted:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(m_cfg["max_grad_norm"]))
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= prev_scale:
                        scheduler.step()

            dev_preds = _predict_end_to_end_esl(model, dev_ds, pad_token_id, device, batch_size=eval_bsz, fp16=use_amp)
            thr, dev_ev = select_best_esl_threshold_on_dev(dev_preds, dev_gold, step=thr_step)
            history.append(
                {
                    "epoch": ep,
                    "train_loss": round(loss_sum_ep / max(1, pairs_ep), 6),
                    "dev_e2e_f1": round(float(dev_ev["e2e_f1"]), 6),
                    "dev_e2e_ap": round(float(dev_ev["e2e_ap"]), 6),
                    "dev_thr": thr,
                }
            )
            if float(dev_ev["e2e_f1"]) > best_dev_f1 + 1e-6:
                best_dev_f1 = float(dev_ev["e2e_f1"])
                best_epoch = ep
                best_thr = thr
                best_dev_ev = dev_ev
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        frozen_immutable = None
        test_preds = (
            _predict_end_to_end_esl(model, test_ds, pad_token_id, device, batch_size=eval_bsz, fp16=use_amp)
            if (evaluate_test and test_ds is not None)
            else []
        )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    # Optionally persist model weights (always save lightweight pair_head for frozen; full weights only if requested)
    if ckpt_out_dir is not None:
        ckpt_out_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if save_checkpoint_weights or mode == "frozen":
            torch.save(best_state, ckpt_out_dir / ("pair_head.pt" if mode == "frozen" else "model_state.pt"))

    # Save out-of-fold test predictions atomically
    test_ev: Dict[str, object] = {}
    if evaluate_test:
        pred_out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = pred_out_path.with_suffix(".jsonl.tmp")
        with tmp_p.open("w", encoding="utf-8") as fh:
            for row in test_preds:
                fh.write(json.dumps(row) + "\n")
        tmp_p.replace(pred_out_path)
        test_ev = evaluate_esl_predictions(test_preds, test_gold, threshold=best_thr)

    elapsed = round(time.perf_counter() - t0, 3)
    del model, best_state
    _cleanup_cuda(device)

    return {
        "mode": mode,
        "condition": condition,
        "seed": int(seed),
        "fold": int(fold_id),
        "pos_weight": round(pos_weight, 4),
        "best_epoch": int(best_epoch),
        "dev_selected_threshold": float(best_thr),
        "dev_e2e_f1": round(float(best_dev_ev.get("e2e_f1", 0.0)), 6),
        "dev_e2e_ap": round(float(best_dev_ev.get("e2e_ap", 0.0)), 6),
        "init_pair_head_sha256": init_pair_head_sha,
        "frozen_encoder_immutable": frozen_immutable,
        "nonfinite_skips": int(nonfinite_skips),
        "peak_vram_mb": peak_vram_mb,
        "wall_seconds": elapsed,
        "num_test_predictions": len(test_preds),
        "predictions_path": str(pred_out_path) if evaluate_test else None,
        "history": history,
        **({f"test_{k}": v for k, v in test_ev.items()} if evaluate_test else {}),
    }
