"""PyTorch / Hugging Face compatible dynamic MLM data collator for M1-M4 and fixed eval masks.

Policy selection logic lives strictly in ``src/masking.py``. This module handles:
- Dynamic batch padding of variable-length input windows.
- Invocation of the configured masking strategy (M1-M4) and shared 80/10/10 corruption.
- Clean separation of model-facing tensors (input_ids, attention_mask, labels) from
  optional out-of-band diagnostic metadata.
- Construction and collation of a common, fixed internal-development MLM evaluation
  mask set reusable across M0-M4.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.masking import (
    ALL_SUPPORTED_METHODS,
    CorruptionResult,
    MaskSelectionResult,
    WindowMaskInput,
    apply_mlm_corruption,
    get_valid_random_vocab_ids,
    normalize_window_input,
    select_targets_for_window,
)
from src.windowing import DocumentWindow


class MLMWindowDataset(Dataset):
    """Minimal PyTorch Dataset wrapping normalized WindowMaskInput records."""

    def __init__(self, windows: Sequence[WindowMaskInput | DocumentWindow | Dict]) -> None:
        self.windows: List[WindowMaskInput] = [normalize_window_input(w) for w in windows]

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> WindowMaskInput:
        return self.windows[idx]


@dataclass
class BatchDiagnostics:
    """Out-of-band diagnostic record for one collated batch (never passed to the model)."""

    method: str
    base_seed: int
    exposure_id: int
    batch_size: int
    padded_seq_len: int
    selections: List[MaskSelectionResult]
    corruptions: List[CorruptionResult]


class CausalGuidedMLMCollator:
    """Dynamic-padding MLM data collator supporting M1, M2, M3, and M4.

    Model-facing output strictly contains:
      - ``input_ids``: ``torch.LongTensor`` of shape ``(batch_size, padded_seq_len)``
      - ``attention_mask``: ``torch.LongTensor`` of shape ``(batch_size, padded_seq_len)``
      - ``labels``: ``torch.LongTensor`` of shape ``(batch_size, padded_seq_len)``,
        with ``-100`` at all unselected and padded positions.

    Causal annotations, event IDs, and diagnostic statistics are NEVER added to the
    model-facing batch dictionary unless ``return_diagnostics=True`` is explicitly requested
    for offline inspection. Out-of-band diagnostics are always accessible via
    ``self.last_batch_diagnostics`` when ``record_diagnostics=True``.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        method: str = "M3",
        mlm_rate: float = 0.15,
        event_budget_cap: float = 0.25,
        base_seed: int = 42,
        exposure_id: int = 0,
        shuffled_causal_map: Optional[Dict[str, Set[str]]] = None,
        share_non_event_samples: bool = True,
        mask_prob: float = 0.80,
        random_prob: float = 0.10,
        keep_prob: float = 0.10,
        pad_to_multiple_of: Optional[int] = None,
        record_diagnostics: bool = False,
        return_diagnostics: bool = False,
    ) -> None:
        if method not in ALL_SUPPORTED_METHODS:
            raise ValueError(f"Unsupported method {method!r}; expected one of {ALL_SUPPORTED_METHODS}")
        if method == "M4" and shuffled_causal_map is None:
            raise ValueError("M4 requires a document-level shuffled_causal_map.")

        self.tokenizer = tokenizer
        self.method = method
        self.mlm_rate = float(mlm_rate)
        self.event_budget_cap = float(event_budget_cap)
        self.base_seed = int(base_seed)
        self.exposure_id = int(exposure_id)
        self.shuffled_causal_map = shuffled_causal_map or {}
        self.share_non_event_samples = bool(share_non_event_samples)
        self.mask_prob = float(mask_prob)
        self.random_prob = float(random_prob)
        self.keep_prob = float(keep_prob)
        self.pad_to_multiple_of = pad_to_multiple_of
        self.record_diagnostics = bool(record_diagnostics)
        self.return_diagnostics = bool(return_diagnostics)

        if tokenizer.pad_token_id is None or tokenizer.mask_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id and mask_token_id.")
        self.pad_token_id = int(tokenizer.pad_token_id)
        self.mask_token_id = int(tokenizer.mask_token_id)
        self.valid_random_token_ids = get_valid_random_vocab_ids(
            vocab_size=int(tokenizer.vocab_size),
            special_token_ids=tokenizer.all_special_ids,
        )
        self.last_batch_diagnostics: Optional[BatchDiagnostics] = None

    def set_epoch(self, epoch: int) -> None:
        """Update the exposure identifier for dynamic masking across training epochs."""
        self.exposure_id = int(epoch)

    def _compute_padded_len(self, max_len: int) -> int:
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                return max_len + (self.pad_to_multiple_of - rem)
        return max_len

    def __call__(
        self, features: Sequence[WindowMaskInput | DocumentWindow | Dict]
    ) -> Dict[str, object]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        normalized: List[Tuple[WindowMaskInput, int]] = []
        for item in features:
            item_exposure = self.exposure_id
            if isinstance(item, dict) and "exposure_id" in item:
                item_exposure = int(item["exposure_id"])
            normalized.append((normalize_window_input(item), item_exposure))

        corrupted_seqs: List[List[int]] = []
        attn_seqs: List[List[int]] = []
        label_seqs: List[List[int]] = []
        selections: List[MaskSelectionResult] = []
        corruptions: List[CorruptionResult] = []

        for w, exp_id in normalized:
            shuf_eids = self.shuffled_causal_map.get(w.doc_id, set()) if self.method == "M4" else None
            sel = select_targets_for_window(
                window=w,
                method=self.method,
                base_seed=self.base_seed,
                exposure_id=exp_id,
                mlm_rate=self.mlm_rate,
                event_budget_cap=self.event_budget_cap,
                shuffled_causal_event_ids=shuf_eids,
                share_non_event_samples=self.share_non_event_samples,
            )
            corr = apply_mlm_corruption(
                input_ids=w.input_ids,
                selected_positions=sel.selected_positions,
                mask_token_id=self.mask_token_id,
                valid_random_token_ids=self.valid_random_token_ids,
                base_seed=self.base_seed,
                window_id=w.window_id,
                exposure_id=exp_id,
                mask_prob=self.mask_prob,
                random_prob=self.random_prob,
                keep_prob=self.keep_prob,
            )
            corrupted_seqs.append(corr.corrupted_input_ids)
            attn_seqs.append(list(w.attention_mask))
            label_seqs.append(corr.labels)
            if self.record_diagnostics or self.return_diagnostics:
                selections.append(sel)
                corruptions.append(corr)

        max_len = max(len(seq) for seq in corrupted_seqs)
        padded_len = self._compute_padded_len(max_len)

        padded_input_ids: List[List[int]] = []
        padded_attention_mask: List[List[int]] = []
        padded_labels: List[List[int]] = []

        for ids, attn, lbls in zip(corrupted_seqs, attn_seqs, label_seqs):
            pad_n = padded_len - len(ids)
            if pad_n > 0:
                padded_input_ids.append(ids + [self.pad_token_id] * pad_n)
                padded_attention_mask.append(attn + [0] * pad_n)
                padded_labels.append(lbls + [-100] * pad_n)
            else:
                padded_input_ids.append(ids)
                padded_attention_mask.append(attn)
                padded_labels.append(lbls)

        batch: Dict[str, object] = {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }

        if self.record_diagnostics or self.return_diagnostics:
            diag = BatchDiagnostics(
                method=self.method,
                base_seed=self.base_seed,
                exposure_id=self.exposure_id,
                batch_size=len(features),
                padded_seq_len=padded_len,
                selections=selections,
                corruptions=corruptions,
            )
            self.last_batch_diagnostics = diag
            if self.return_diagnostics:
                batch["diagnostics"] = diag

        return batch


def build_fixed_eval_mlm_masks(
    windows: Sequence[WindowMaskInput | DocumentWindow | Dict],
    tokenizer: PreTrainedTokenizerBase,
    mlm_rate: float = 0.15,
    eval_seed: int = 999,
    mask_prob: float = 0.80,
    random_prob: float = 0.10,
    keep_prob: float = 0.10,
) -> List[Dict]:
    """Generate a single fixed, annotation-independent MLM evaluation mask set (for internal_dev).

    Reused identically across M0, M1, M2, M3, and M4 to compare MLM validation loss
    without masking-noise variance.
    """
    valid_vocab = get_valid_random_vocab_ids(
        vocab_size=int(tokenizer.vocab_size),
        special_token_ids=tokenizer.all_special_ids,
    )
    mask_token_id = int(tokenizer.mask_token_id)

    records: List[Dict] = []
    for raw_w in windows:
        w = normalize_window_input(raw_w)
        sel = select_targets_for_window(
            window=w,
            method="M1",
            base_seed=eval_seed,
            exposure_id=0,
            mlm_rate=mlm_rate,
            event_budget_cap=0.0,
        )
        corr = apply_mlm_corruption(
            input_ids=w.input_ids,
            selected_positions=sel.selected_positions,
            mask_token_id=mask_token_id,
            valid_random_token_ids=valid_vocab,
            base_seed=eval_seed,
            window_id=w.window_id,
            exposure_id=0,
            mask_prob=mask_prob,
            random_prob=random_prob,
            keep_prob=keep_prob,
        )
        records.append(
            {
                "window_id": w.window_id,
                "doc_id": w.doc_id,
                "eval_seed": eval_seed,
                "mlm_rate": mlm_rate,
                "input_ids": corr.corrupted_input_ids,
                "attention_mask": w.attention_mask,
                "labels": corr.labels,
                "selected_positions": list(sel.selected_positions),
                "num_eligible": sel.num_eligible,
                "num_targets": len(sel.selected_positions),
            }
        )
    return records


def save_fixed_eval_mlm_masks(records: Sequence[Dict], path: Path) -> None:
    """Persist fixed internal-dev MLM evaluation masks to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def load_fixed_eval_mlm_masks(path: Path) -> List[Dict]:
    """Load fixed internal-dev MLM evaluation masks from JSONL."""
    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


class FixedEvalMLMCollator:
    """Dynamic-padding collator for pre-generated fixed internal-dev MLM evaluation masks."""

    def __init__(self, pad_token_id: int, pad_to_multiple_of: Optional[int] = None) -> None:
        self.pad_token_id = int(pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if not features:
            raise ValueError("Cannot collate an empty eval batch.")
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        input_ids: List[List[int]] = []
        attention_mask: List[List[int]] = []
        labels: List[List[int]] = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_n)
            attention_mask.append(list(f["attention_mask"]) + [0] * pad_n)
            labels.append(list(f["labels"]) + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
