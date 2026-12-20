"""Unit tests for DownstreamCausalityCollator dynamic padding, empty windows, and zero leakage."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from src.downstream_collator import (
    DownstreamCausalityCollator,
    estimate_pair_representation_memory_mb,
)
from src.downstream_dataset import DownstreamCausalityDataset


def _make_item(
    wid: str,
    doc_id: str,
    seq_len: int,
    mentions: list[list[int]],
    pairs: list[tuple[int, int, int]],
    include_labels: bool = True,
) -> dict:
    d = {
        "window_id": wid,
        "doc_id": doc_id,
        "split": "train",
        "input_ids": [0] + [100 + i for i in range(seq_len - 2)] + [2],
        "attention_mask": [1] * seq_len,
        "mention_spans": mentions,
        "mention_ids": [f"{wid}_m{i}" for i in range(len(mentions))],
        "mention_event_ids": [f"E{i}" for i in range(len(mentions))],
        "pair_ids": [f"{wid}::m{s}::m{t}" for s, t, _ in pairs],
        "pair_src_idx": [s for s, _, _ in pairs],
        "pair_tgt_idx": [t for _, t, _ in pairs],
        "pair_src_event_ids": [f"E{s}" for s, _, _ in pairs],
        "pair_tgt_event_ids": [f"E{t}" for _, t, _ in pairs],
    }
    if include_labels:
        d["pair_labels"] = [lbl for _, _, lbl in pairs]
    return d


def test_dynamic_padding_variable_mentions_pairs_and_empty_window():
    # Window 0: 3 mentions, 6 pairs
    # Window 1: 0 mentions, 0 pairs (empty!)
    # Window 2: 2 mentions, 2 pairs
    items = [
        _make_item("w0", "d0", 20, [[2, 3], [5, 7], [10, 11]], [(0, 1, 1), (1, 0, 0), (0, 2, 0), (2, 0, 0), (1, 2, 1), (2, 1, 0)]),
        _make_item("w1", "d1", 12, [], []),
        _make_item("w2", "d2", 31, [[3, 4], [15, 16]], [(0, 1, 0), (1, 0, 1)]),
    ]
    ds = DownstreamCausalityDataset(items, include_labels=True)
    collator = DownstreamCausalityCollator(pad_token_id=1, include_labels=True, pad_to_multiple_of=8)
    batch = collator([ds[0], ds[1], ds[2]])

    # Model-facing keys strictly tensor-only; no metadata leaked
    expected_keys = {
        "input_ids",
        "attention_mask",
        "mention_spans",
        "mention_mask",
        "pair_src_idx",
        "pair_tgt_idx",
        "pair_mask",
        "pair_labels",
    }
    assert set(batch.keys()) == expected_keys
    # Dynamic sequence length padded to multiple of 8: max=31 -> 32
    assert batch["input_ids"].shape == (3, 32)
    assert batch["attention_mask"].shape == (3, 32)
    assert batch["mention_spans"].shape == (3, 3, 2)
    assert batch["mention_mask"].shape == (3, 3)
    assert batch["pair_src_idx"].shape == (3, 6)
    assert batch["pair_tgt_idx"].shape == (3, 6)
    assert batch["pair_mask"].shape == (3, 6)
    assert batch["pair_labels"].shape == (3, 6)

    # Window 1 (empty) must have all-False masks and all -100 labels!
    assert batch["mention_mask"][1].sum().item() == 0
    assert batch["pair_mask"][1].sum().item() == 0
    assert torch.all(batch["pair_labels"][1] == -100)

    # Window 2 has 2 valid pairs; positions 2..5 must be False and -100
    assert batch["pair_mask"][2, :2].all().item() is True
    assert batch["pair_mask"][2, 2:].any().item() is False
    assert torch.all(batch["pair_labels"][2, 2:] == -100)
    assert batch["pair_labels"][2, :2].tolist() == [0, 1]

    # Out-of-band metadata recorded cleanly
    assert collator.last_batch_metadata is not None
    assert collator.last_batch_metadata.num_pairs == [6, 0, 2]


def test_all_empty_pair_batch_and_inference_mode_no_labels():
    items = [
        _make_item("w_e0", "d0", 14, [[2, 3]], [], include_labels=False),
        _make_item("w_e1", "d1", 10, [], [], include_labels=False),
    ]
    ds = DownstreamCausalityDataset(items, include_labels=False)
    collator = DownstreamCausalityCollator(pad_token_id=1, include_labels=False)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collator)
    batch = next(iter(loader))

    assert "pair_labels" not in batch
    assert batch["pair_mask"].shape == (2, 1)
    assert batch["pair_mask"].sum().item() == 0
    assert batch["mention_mask"].shape == (2, 1)
    assert batch["mention_mask"].tolist() == [[True], [False]]


def test_pair_memory_estimator_sanity():
    est = estimate_pair_representation_memory_mb(num_pairs_in_batch=1024, hidden_size=768, dtype_bytes=2)
    assert est["concat_dim"] == 1536
    assert est["forward_pair_tensors_mb"] > 0
    assert est["train_pair_tensors_est_mb"] == pytest.approx(2.0 * est["forward_pair_tensors_mb"], rel=1e-2)
