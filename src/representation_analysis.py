"""Stage 7 contextual representation analysis before and after downstream fine-tuning.

Extracts hidden states from all 7 layers (layer 0 = embedding output, layers 1..6 =
DistilRoBERTa Transformer blocks) on identical unmasked windows in eval() mode (FP32),
mean-pools complete trigger spans using EventCausalityClassifier.pool_mentions, and
computes paired cosine similarity, relative L2 distance, and Linear CKA across token/mention
groups for M0-M4 pre- and post-fine-tuning.
"""

from __future__ import annotations

import gc
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoModelForMaskedLM, PreTrainedTokenizerBase

from src.dataset import ParsedDocument, load_parsed_documents
from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import DownstreamCausalityDataset, load_downstream_jsonl_items
from src.downstream_model import EventCausalityClassifier


def linear_cka(x: np.ndarray, y: np.ndarray, max_samples: int = 3000, seed: int = 42) -> float:
    """Compute unbiased-scale Linear Centered Kernel Alignment (Kornblith et al., 2019).

    Uses the O(N * D^2) Gram-free identity:
        HSIC_linear(X_c, Y_c) = ||X_c^T Y_c||_F^2
        CKA(X, Y) = ||X_c^T Y_c||_F^2 / (||X_c^T X_c||_F * ||Y_c^T Y_c||_F)
    which is exact and fast even for large N without constructing N x N matrices.
    """
    n = x.shape[0]
    if n < 2:
        return float("nan")
    if max_samples > 0 and n > max_samples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_samples, replace=False))
        x = x[idx]
        y = y[idx]

    xc = x.astype(np.float64) - x.mean(axis=0, keepdims=True, dtype=np.float64)
    yc = y.astype(np.float64) - y.mean(axis=0, keepdims=True, dtype=np.float64)

    xty = xc.T @ yc
    xtx = xc.T @ xc
    yty = yc.T @ yc
    num = float(np.sum(xty * xty))
    denom = float(np.sqrt(np.sum(xtx * xtx) * np.sum(yty * yty)))
    if denom <= 1e-18:
        return 0.0
    return float(max(0.0, min(1.0, num / denom)))


def paired_representation_metrics(
    x: np.ndarray,
    y: np.ndarray,
    cka_max_samples: int = 3000,
    seed: int = 42,
) -> Dict[str, float | int]:
    """Compute paired cosine similarity, relative L2 distance, and Linear CKA between X and Y."""
    assert x.shape == y.shape, f"Shape mismatch: {x.shape} vs {y.shape}"
    n = int(x.shape[0])
    if n == 0:
        return {
            "n_samples": 0,
            "cosine_mean": float("nan"),
            "cosine_std": float("nan"),
            "cosine_median": float("nan"),
            "cosine_p10": float("nan"),
            "rel_l2_mean": float("nan"),
            "rel_l2_std": float("nan"),
            "rel_l2_median": float("nan"),
            "linear_cka": float("nan"),
        }
    xf = x.astype(np.float64)
    yf = y.astype(np.float64)
    nx = np.linalg.norm(xf, axis=1)
    ny = np.linalg.norm(yf, axis=1)
    dot = np.sum(xf * yf, axis=1)
    cos = dot / np.maximum(1e-12, nx * ny)
    cos = np.clip(cos, -1.0, 1.0)
    diff_norm = np.linalg.norm(xf - yf, axis=1)
    rel_l2 = diff_norm / np.maximum(1e-12, ny)

    return {
        "n_samples": n,
        "cosine_mean": float(np.mean(cos)),
        "cosine_std": float(np.std(cos)),
        "cosine_median": float(np.median(cos)),
        "cosine_p10": float(np.percentile(cos, 10)),
        "rel_l2_mean": float(np.mean(rel_l2)),
        "rel_l2_std": float(np.std(rel_l2)),
        "rel_l2_median": float(np.median(rel_l2)),
        "linear_cka": linear_cka(xf, yf, max_samples=cka_max_samples, seed=seed),
    }


@dataclass
class PreparedEvalWindows:
    """Fixed unmasked windows plus mention and non-event token metadata for representation extraction."""

    split_name: str
    items: List[Dict]
    mention_groups: Dict[str, np.ndarray]  # group_name -> boolean mask over flat mentions
    non_event_positions_per_window: List[List[int]]
    num_mentions: int
    num_non_event_tokens: int


def prepare_unmasked_windows_for_repr(
    split_name: str,
    windows_jsonl: Path,
    parsed_jsonl: Path,
    max_windows: Optional[int] = None,
    non_event_tokens_per_window: int = 16,
    seed: int = 42,
) -> PreparedEvalWindows:
    """Prepare fixed unmasked windows and boolean masks for every mention/token category."""
    items = load_downstream_jsonl_items(windows_jsonl, labels_path=None)
    if max_windows is not None and len(items) > max_windows:
        rng = random.Random(seed)
        chosen_idx = sorted(rng.sample(range(len(items)), max_windows))
        items = [items[i] for i in chosen_idx]

    docs = load_parsed_documents(parsed_jsonl)
    doc_by_id = {d.doc_id: d for d in docs}

    is_causal_list: List[bool] = []
    is_cause_list: List[bool] = []
    is_precond_list: List[bool] = []
    role_list: List[str] = []
    non_ev_per_win: List[List[int]] = []

    rng_ne = random.Random(seed + 101)
    for item in items:
        doc = doc_by_id[item["doc_id"]]
        ev_pos_set = set()
        for span, eid in zip(item["mention_spans"], item["mention_event_ids"]):
            s, e = int(span[0]), int(span[1])
            for p in range(s, e):
                ev_pos_set.add(p)
            ev = doc.events[eid]
            is_causal_list.append(bool(ev.is_causal_participant))
            is_cause_list.append(bool(ev.participates_in_cause))
            is_precond_list.append(bool(ev.participates_in_precondition))
            role_list.append(str(ev.causal_role))

        seq_len = len(item["input_ids"])
        # Eligible non-event positions strictly exclude <s> (0), </s> (seq_len - 1), and all event spans
        ne_pool = [p for p in range(1, seq_len - 1) if p not in ev_pos_set]
        if len(ne_pool) > non_event_tokens_per_window:
            ne_sel = sorted(rng_ne.sample(ne_pool, non_event_tokens_per_window))
        else:
            ne_sel = ne_pool
        non_ev_per_win.append(ne_sel)

    is_c = np.array(is_causal_list, dtype=bool)
    is_cause = np.array(is_cause_list, dtype=bool)
    is_pre = np.array(is_precond_list, dtype=bool)
    roles = np.array(role_list)

    mention_groups = {
        "all_event_trigger": np.ones(len(is_c), dtype=bool),
        "true_causal_trigger": is_c,
        "other_event_trigger": ~is_c,
        "cause_participant": is_cause,
        "precondition_participant": is_pre,
        "source_only": roles == "source",
        "target_only": roles == "target",
        "both_roles": roles == "both",
    }
    return PreparedEvalWindows(
        split_name=split_name,
        items=items,
        mention_groups=mention_groups,
        non_event_positions_per_window=non_ev_per_win,
        num_mentions=int(len(is_c)),
        num_non_event_tokens=sum(len(x) for x in non_ev_per_win),
    )


def _load_encoder_only(ckpt_path: str, ckpt_kind: str, device: torch.device) -> torch.nn.Module:
    """Load encoder module cleanly in eval() mode (FP32) from either MLM or downstream checkpoint."""
    if ckpt_kind == "mlm":
        mlm = AutoModelForMaskedLM.from_pretrained(ckpt_path)
        enc = mlm.roberta
    elif ckpt_kind == "finetuned":
        clf, _ = EventCausalityClassifier.load_checkpoint(Path(ckpt_path), device="cpu")
        enc = clf.encoder
    else:
        raise ValueError(f"Unsupported ckpt_kind={ckpt_kind!r}")
    enc.eval()
    enc.to(device)
    return enc


@torch.no_grad()
def extract_all_layer_representations(
    encoder: torch.nn.Module,
    prepared: PreparedEvalWindows,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Extract all 7 layer hidden states (0..6) for mentions (mean-pooled) & non-event tokens in FP32."""
    encoder.eval()
    ds = DownstreamCausalityDataset(prepared.items, include_labels=False)
    collator = DownstreamCausalityCollator(
        pad_token_id=pad_token_id,
        include_labels=False,
        record_metadata=True,
        return_metadata=False,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    mention_chunks: Dict[int, List[np.ndarray]] = {}
    nonev_chunks: Dict[int, List[np.ndarray]] = {}

    win_cursor = 0
    for raw_batch in loader:
        meta = collator.last_batch_metadata
        assert meta is not None
        bsz = len(meta.window_ids)
        input_ids = raw_batch["input_ids"].to(device, non_blocking=True)
        attention_mask = raw_batch["attention_mask"].to(device, non_blocking=True)
        mention_spans = raw_batch["mention_spans"].to(device, non_blocking=True)
        mention_mask = raw_batch["mention_mask"].to(device, non_blocking=True)

        # Strictly FP32 eval forward pass for exact numerical reproducibility
        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        all_h = outputs.hidden_states  # tuple of 7 tensors: layer 0 (emb) + layers 1..6

        for layer_idx, h_layer in enumerate(all_h):
            h_f32 = h_layer.float()
            pooled = EventCausalityClassifier.pool_mentions(h_f32, mention_spans, mention_mask)
            pooled_cpu = pooled.cpu().numpy()
            h_cpu = h_f32.cpu().numpy()

            m_list: List[np.ndarray] = []
            ne_list: List[np.ndarray] = []
            for bi in range(bsz):
                nm = meta.num_mentions[bi]
                if nm > 0:
                    m_list.append(pooled_cpu[bi, :nm])
                ne_pos = prepared.non_event_positions_per_window[win_cursor + bi]
                if ne_pos:
                    ne_list.append(h_cpu[bi, ne_pos])
            if m_list:
                mention_chunks.setdefault(layer_idx, []).append(np.concatenate(m_list, axis=0))
            if ne_list:
                nonev_chunks.setdefault(layer_idx, []).append(np.concatenate(ne_list, axis=0))

        win_cursor += bsz

    mention_by_layer = {k: np.concatenate(v, axis=0) for k, v in sorted(mention_chunks.items())}
    nonev_by_layer = {k: np.concatenate(v, axis=0) for k, v in sorted(nonev_chunks.items())}
    return mention_by_layer, nonev_by_layer


def run_representation_analysis(
    mlm_ckpt_map: Dict[str, str],
    finetuned_ckpt_map: Dict[str, str],
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = 16,
    train_sample_windows: int = 322,
    non_event_tokens_per_window: int = 16,
    cka_max_samples: int = 3000,
    seed: int = 42,
) -> Dict[str, object]:
    """Run full Sections 9 & 10 representation similarity analysis across all layers & groups."""
    pad_id = int(tokenizer.pad_token_id)

    # Check if any intermediate downstream epoch checkpoints exist (Section 10)
    epoch_ckpts_found = []
    for cond, path_str in finetuned_ckpt_map.items():
        parent = Path(path_str).parent
        for p in parent.glob("*epoch*"):
            epoch_ckpts_found.append(str(p))

    dev_prep = prepare_unmasked_windows_for_repr(
        split_name="internal_dev",
        windows_jsonl=downstream_dir / "internal_dev_windows.jsonl",
        parsed_jsonl=dev_parsed_jsonl,
        max_windows=None,  # FULL internal_dev (322 windows)
        non_event_tokens_per_window=non_event_tokens_per_window,
        seed=seed,
    )
    train_prep = prepare_unmasked_windows_for_repr(
        split_name="train_sample",
        windows_jsonl=downstream_dir / "train_windows.jsonl",
        parsed_jsonl=train_parsed_jsonl,
        max_windows=train_sample_windows,
        non_event_tokens_per_window=non_event_tokens_per_window,
        seed=seed,
    )

    conds = ["M0", "M1", "M2", "M3", "M4"]
    dev_pre_m: Dict[str, Dict[int, np.ndarray]] = {}
    dev_pre_ne: Dict[str, Dict[int, np.ndarray]] = {}
    dev_post_m: Dict[str, Dict[int, np.ndarray]] = {}
    dev_post_ne: Dict[str, Dict[int, np.ndarray]] = {}
    tr_pre_m: Dict[str, Dict[int, np.ndarray]] = {}
    tr_pre_ne: Dict[str, Dict[int, np.ndarray]] = {}

    for c in conds:
        enc = _load_encoder_only(mlm_ckpt_map[c], ckpt_kind="mlm", device=device)
        dev_pre_m[c], dev_pre_ne[c] = extract_all_layer_representations(
            enc, dev_prep, pad_id, device, batch_size=batch_size
        )
        tr_pre_m[c], tr_pre_ne[c] = extract_all_layer_representations(
            enc, train_prep, pad_id, device, batch_size=batch_size
        )
        del enc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for c in conds:
        enc = _load_encoder_only(finetuned_ckpt_map[c], ckpt_kind="finetuned", device=device)
        dev_post_m[c], dev_post_ne[c] = extract_all_layer_representations(
            enc, dev_prep, pad_id, device, batch_size=batch_size
        )
        del enc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    layers = sorted(dev_pre_m["M0"].keys())  # 0..6
    rows: List[Dict[str, object]] = []

    def _compare_pair(
        split: str,
        stage_family: str,
        model_a: str,
        model_b: str,
        m_a: Dict[int, np.ndarray],
        m_b: Dict[int, np.ndarray],
        ne_a: Dict[int, np.ndarray],
        ne_b: Dict[int, np.ndarray],
        prep: PreparedEvalWindows,
        groups_to_run: Sequence[str],
    ) -> None:
        for layer in layers:
            for grp in groups_to_run:
                if grp == "non_event_token":
                    xa, xb = ne_a[layer], ne_b[layer]
                else:
                    mask = prep.mention_groups[grp]
                    xa, xb = m_a[layer][mask], m_b[layer][mask]
                met = paired_representation_metrics(
                    xa, xb, cka_max_samples=cka_max_samples, seed=seed
                )
                rows.append(
                    {
                        "split": split,
                        "comparison_family": stage_family,
                        "model_a": model_a,
                        "model_b": model_b,
                        "layer": layer,
                        "group": grp,
                        "n_samples": met["n_samples"],
                        "cosine_mean": round(float(met["cosine_mean"]), 6),
                        "cosine_std": round(float(met["cosine_std"]), 6),
                        "cosine_median": round(float(met["cosine_median"]), 6),
                        "cosine_p10": round(float(met["cosine_p10"]), 6),
                        "rel_l2_mean": round(float(met["rel_l2_mean"]), 6),
                        "rel_l2_std": round(float(met["rel_l2_std"]), 6),
                        "rel_l2_median": round(float(met["rel_l2_median"]), 6),
                        "linear_cka": round(float(met["linear_cka"]), 6),
                    }
                )

    all_groups = [
        "all_event_trigger",
        "true_causal_trigger",
        "other_event_trigger",
        "non_event_token",
        "cause_participant",
        "precondition_participant",
        "source_only",
        "target_only",
        "both_roles",
    ]
    core_groups = [
        "all_event_trigger",
        "true_causal_trigger",
        "other_event_trigger",
        "non_event_token",
    ]

    # 1. Pre-FT on full internal_dev
    for c in ("M1", "M2", "M3", "M4"):
        _compare_pair(
            "internal_dev", "pre_ft_vs_m0", c, "M0",
            dev_pre_m[c], dev_pre_m["M0"], dev_pre_ne[c], dev_pre_ne["M0"],
            dev_prep, all_groups,
        )
    for ca, cb in [("M3", "M2"), ("M3", "M4"), ("M2", "M4"), ("M2", "M1"), ("M3", "M1")]:
        _compare_pair(
            "internal_dev", "pre_ft_pairwise", ca, cb,
            dev_pre_m[ca], dev_pre_m[cb], dev_pre_ne[ca], dev_pre_ne[cb],
            dev_prep, all_groups,
        )

    # 2. Pre-FT on train_sample (core groups to verify seen-train vs unseen-dev consistency)
    for ca, cb in [("M3", "M0"), ("M2", "M0"), ("M3", "M2"), ("M3", "M4"), ("M2", "M4")]:
        _compare_pair(
            "train_sample", "pre_ft_train_check", ca, cb,
            tr_pre_m[ca], tr_pre_m[cb], tr_pre_ne[ca], tr_pre_ne[cb],
            train_prep, core_groups,
        )

    # 3. Post-FT on full internal_dev
    for c in ("M1", "M2", "M3", "M4"):
        _compare_pair(
            "internal_dev", "post_ft_vs_ft_m0", f"FT_{c}", "FT_M0",
            dev_post_m[c], dev_post_m["M0"], dev_post_ne[c], dev_post_ne["M0"],
            dev_prep, core_groups,
        )
    for ca, cb in [("M3", "M2"), ("M3", "M4"), ("M2", "M4"), ("M2", "M1"), ("M3", "M1")]:
        _compare_pair(
            "internal_dev", "post_ft_pairwise", f"FT_{ca}", f"FT_{cb}",
            dev_post_m[ca], dev_post_m[cb], dev_post_ne[ca], dev_post_ne[cb],
            dev_prep, all_groups,
        )

    # 4. Pre- vs Post-FT own drift on full internal_dev
    for c in conds:
        _compare_pair(
            "internal_dev", "ft_drift_from_init", f"FT_{c}", c,
            dev_post_m[c], dev_pre_m[c], dev_post_ne[c], dev_pre_ne[c],
            dev_prep, all_groups,
        )

    # Free large arrays explicitly
    del dev_pre_m, dev_pre_ne, dev_post_m, dev_post_ne, tr_pre_m, tr_pre_ne
    gc.collect()

    return {
        "dev_num_windows": len(dev_prep.items),
        "dev_num_mentions": dev_prep.num_mentions,
        "dev_num_non_event_tokens": dev_prep.num_non_event_tokens,
        "dev_group_counts": {k: int(v.sum()) for k, v in dev_prep.mention_groups.items()},
        "train_sample_num_windows": len(train_prep.items),
        "train_sample_num_mentions": train_prep.num_mentions,
        "intermediate_epoch_checkpoints_available": len(epoch_ckpts_found) > 0,
        "intermediate_epoch_checkpoints_found": epoch_ckpts_found,
        "representation_similarity_rows": rows,
    }
