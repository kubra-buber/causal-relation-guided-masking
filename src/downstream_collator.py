"""PyTorch dynamic-padding collator for window-level directional event causality classification.

Designed for the simple Stage 4 architecture:
  1. DistilRoBERTa-base encodes each unmasked window ONCE.
  2. Mean-pool hidden states over each complete trigger subword span (mention_spans).
  3. Concatenate ordered pair representations [h_src; h_tgt] using pair_src_idx & pair_tgt_idx.
  4. Score pairs with a small shared MLP, masking out padded pairs via pair_mask / label=-100.

No causal participation labels, relation types, event IDs as features, or shuffled labels
are ever included in model-facing batch tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch


@dataclass
class DownstreamBatchMetadata:
    """Out-of-band batch identifiers for offline evaluation & event-level aggregation."""

    window_ids: List[str]
    doc_ids: List[str]
    num_mentions: List[int]
    num_pairs: List[int]
    pair_ids: List[List[str]]
    pair_src_event_ids: List[List[str]]
    pair_tgt_event_ids: List[List[str]]


class DownstreamCausalityCollator:
    """Dynamic-padding collator for variable-length windows, mentions, and ordered pairs.

    Model-facing batch keys (strictly tensor-only):
      - ``input_ids``: LongTensor ``(B, L_max)`` padded with ``pad_token_id``
      - ``attention_mask``: LongTensor ``(B, L_max)`` padded with ``0``
      - ``mention_spans``: LongTensor ``(B, M_max, 2)`` padded with ``[0, 0]``
      - ``mention_mask``: BoolTensor ``(B, M_max)`` (``True`` for real mentions)
      - ``pair_src_idx``: LongTensor ``(B, P_max)`` padded with ``0``
      - ``pair_tgt_idx``: LongTensor ``(B, P_max)`` padded with ``0``
      - ``pair_mask``: BoolTensor ``(B, P_max)`` (``True`` for real ordered pairs)
      - ``pair_labels``: LongTensor ``(B, P_max)`` padded with ``-100`` (only if labels present
        and ``include_labels=True``)

    When a batch contains windows with 0 mentions or 0 pairs (even an all-empty batch),
    ``M_max`` and ``P_max`` are floored at ``1`` with all-False masks and ``-100`` labels
    so downstream tensor gather/MLP operations never fail on zero-size dimensions while
    padded entries are strictly excluded from loss and evaluation.
    """

    def __init__(
        self,
        pad_token_id: int,
        include_labels: bool = True,
        pad_to_multiple_of: Optional[int] = None,
        record_metadata: bool = True,
        return_metadata: bool = False,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.include_labels = bool(include_labels)
        self.pad_to_multiple_of = pad_to_multiple_of
        self.record_metadata = bool(record_metadata)
        self.return_metadata = bool(return_metadata)
        self.last_batch_metadata: Optional[DownstreamBatchMetadata] = None

    def _pad_len(self, max_len: int) -> int:
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                return max_len + (self.pad_to_multiple_of - rem)
        return max_len

    def __call__(self, features: Sequence[Dict]) -> Dict[str, object]:
        if not features:
            raise ValueError("Cannot collate an empty downstream batch.")

        bsz = len(features)
        max_seq_len = self._pad_len(max(len(f["input_ids"]) for f in features))
        max_mentions = max(1, max(len(f["mention_spans"]) for f in features))
        max_pairs = max(1, max(len(f["pair_src_idx"]) for f in features))

        input_ids = torch.full((bsz, max_seq_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_seq_len), dtype=torch.long)
        mention_spans = torch.zeros((bsz, max_mentions, 2), dtype=torch.long)
        mention_mask = torch.zeros((bsz, max_mentions), dtype=torch.bool)
        pair_src_idx = torch.zeros((bsz, max_pairs), dtype=torch.long)
        pair_tgt_idx = torch.zeros((bsz, max_pairs), dtype=torch.long)
        pair_mask = torch.zeros((bsz, max_pairs), dtype=torch.bool)

        has_labels = self.include_labels and all("pair_labels" in f for f in features)
        pair_labels = (
            torch.full((bsz, max_pairs), -100, dtype=torch.long) if has_labels else None
        )

        win_ids: List[str] = []
        doc_ids: List[str] = []
        n_mentions_list: List[int] = []
        n_pairs_list: List[int] = []
        pair_ids_list: List[List[str]] = []
        pair_src_eids: List[List[str]] = []
        pair_tgt_eids: List[List[str]] = []

        for i, f in enumerate(features):
            ids = f["input_ids"]
            attn = f["attention_mask"]
            seq_len = len(ids)
            input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :seq_len] = torch.tensor(attn, dtype=torch.long)

            mspans = f["mention_spans"]
            nm = len(mspans)
            if nm > 0:
                mention_spans[i, :nm, :] = torch.tensor(mspans, dtype=torch.long)
                mention_mask[i, :nm] = True

            psrc = f["pair_src_idx"]
            ptgt = f["pair_tgt_idx"]
            npairs = len(psrc)
            if npairs > 0:
                pair_src_idx[i, :npairs] = torch.tensor(psrc, dtype=torch.long)
                pair_tgt_idx[i, :npairs] = torch.tensor(ptgt, dtype=torch.long)
                pair_mask[i, :npairs] = True
                if pair_labels is not None:
                    pair_labels[i, :npairs] = torch.tensor(f["pair_labels"], dtype=torch.long)

            if self.record_metadata or self.return_metadata:
                win_ids.append(str(f["window_id"]))
                doc_ids.append(str(f["doc_id"]))
                n_mentions_list.append(nm)
                n_pairs_list.append(npairs)
                pair_ids_list.append(list(f["pair_ids"]))
                pair_src_eids.append(list(f["pair_src_event_ids"]))
                pair_tgt_eids.append(list(f["pair_tgt_event_ids"]))

        batch: Dict[str, object] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mention_spans": mention_spans,
            "mention_mask": mention_mask,
            "pair_src_idx": pair_src_idx,
            "pair_tgt_idx": pair_tgt_idx,
            "pair_mask": pair_mask,
        }
        if pair_labels is not None:
            batch["pair_labels"] = pair_labels

        if self.record_metadata or self.return_metadata:
            meta = DownstreamBatchMetadata(
                window_ids=win_ids,
                doc_ids=doc_ids,
                num_mentions=n_mentions_list,
                num_pairs=n_pairs_list,
                pair_ids=pair_ids_list,
                pair_src_event_ids=pair_src_eids,
                pair_tgt_event_ids=pair_tgt_eids,
            )
            self.last_batch_metadata = meta
            if self.return_metadata:
                batch["metadata"] = meta

        return batch


def estimate_pair_representation_memory_mb(
    num_pairs_in_batch: int,
    hidden_size: int = 768,
    mlp_hidden_size: int = 768,
    dtype_bytes: int = 4,
    include_backward_factor: float = 2.0,
) -> Dict[str, float]:
    """Estimate memory (MB) for concatenated pair representations [h_A; h_B] + MLP activations.

    Note: This estimates ONLY the pair-head tensors (not Transformer self-attention
    activations, which will be profiled directly on GPU in Stage 4).
    """
    concat_dim = 2 * hidden_size  # [h_A; h_B]
    pair_feat_bytes = num_pairs_in_batch * concat_dim * dtype_bytes
    mlp_act_bytes = num_pairs_in_batch * mlp_hidden_size * dtype_bytes
    forward_mb = (pair_feat_bytes + mlp_act_bytes) / (1024 * 1024)
    train_est_mb = forward_mb * include_backward_factor
    return {
        "num_pairs_in_batch": int(num_pairs_in_batch),
        "concat_dim": concat_dim,
        "dtype_bytes": dtype_bytes,
        "forward_pair_tensors_mb": round(forward_mb, 3),
        "train_pair_tensors_est_mb": round(train_est_mb, 3),
    }
