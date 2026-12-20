"""Unit and integration tests for PyTorch CausalGuidedMLMCollator and FixedEvalMLMCollator."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader
import pytest

from src.collator import (
    CausalGuidedMLMCollator,
    FixedEvalMLMCollator,
    MLMWindowDataset,
    build_fixed_eval_mlm_masks,
    load_fixed_eval_mlm_masks,
    save_fixed_eval_mlm_masks,
)
from src.masking import MAIN_METHODS, MentionSpec, WindowMaskInput
from src.tokenization import load_distilroberta_tokenizer


@pytest.fixture(scope="module")
def tokenizer():
    return load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)


def _make_varlen_windows() -> list[WindowMaskInput]:
    lengths = [20, 45, 73, 110]
    wins = []
    for idx, n_elig in enumerate(lengths):
        input_ids = [0] + [100 + i for i in range(n_elig)] + [2]
        attn = [1] * len(input_ids)
        spec = [1] + [0] * n_elig + [1]
        mentions = [
            MentionSpec(f"m{idx}_0", f"E{idx}_0", (3, 4), (3,), is_true_causal=True),
            MentionSpec(f"m{idx}_1", f"E{idx}_1", (6, 8), (6, 7), is_true_causal=False),
            MentionSpec(f"m{idx}_2", f"E{idx}_2", (10, 11), (10,), is_true_causal=True),
            MentionSpec(f"m{idx}_3", f"E{idx}_3", (14, 15), (14,), is_true_causal=False),
        ]
        all_ev = {p for m in mentions for p in m.positions}
        c_ev = {p for m in mentions if m.is_true_causal for p in m.positions}
        wins.append(
            WindowMaskInput(
                window_id=f"doc{idx}__W000",
                doc_id=f"doc{idx}",
                input_ids=input_ids,
                attention_mask=attn,
                special_tokens_mask=spec,
                eligible_positions=tuple(range(1, n_elig + 1)),
                all_event_positions=tuple(sorted(all_ev)),
                causal_event_positions=tuple(sorted(c_ev)),
                other_event_positions=tuple(sorted(all_ev - c_ev)),
                partial_event_positions=(),
                complete_mentions=tuple(mentions),
            )
        )
    return wins


def test_collator_dynamic_padding_shapes_and_no_label_leakage(tokenizer):
    wins = _make_varlen_windows()
    shuf_map = {f"doc{i}": {f"E{i}_1", f"E{i}_3"} for i in range(len(wins))}

    for m in MAIN_METHODS:
        collator = CausalGuidedMLMCollator(
            tokenizer=tokenizer,
            method=m,
            base_seed=42,
            exposure_id=0,
            shuffled_causal_map=shuf_map if m == "M4" else None,
            record_diagnostics=True,
            return_diagnostics=False,
        )
        batch = collator(wins)
        # Strictly model-facing keys only!
        assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
        assert batch["input_ids"].dtype == torch.long
        assert batch["attention_mask"].dtype == torch.long
        assert batch["labels"].dtype == torch.long

        expected_max_len = max(len(w.input_ids) for w in wins)
        assert batch["input_ids"].shape == (4, expected_max_len)
        assert batch["attention_mask"].shape == (4, expected_max_len)
        assert batch["labels"].shape == (4, expected_max_len)

        # Verify padding positions have pad_token_id, attention_mask=0, labels=-100
        for row_idx, w in enumerate(wins):
            orig_len = len(w.input_ids)
            assert torch.all(batch["attention_mask"][row_idx, :orig_len] == 1)
            assert torch.all(batch["attention_mask"][row_idx, orig_len:] == 0)
            assert torch.all(batch["input_ids"][row_idx, orig_len:] == tokenizer.pad_token_id)
            assert torch.all(batch["labels"][row_idx, orig_len:] == -100)
            # Special tokens <s> at 0 and </s> at orig_len-1 MUST have label -100
            assert batch["labels"][row_idx, 0].item() == -100
            assert batch["labels"][row_idx, orig_len - 1].item() == -100

        assert collator.last_batch_diagnostics is not None
        assert len(collator.last_batch_diagnostics.selections) == 4


def test_collator_pad_to_multiple_and_epoch_dynamic_masking(tokenizer):
    wins = _make_varlen_windows()
    collator = CausalGuidedMLMCollator(
        tokenizer=tokenizer,
        method="M3",
        base_seed=42,
        exposure_id=0,
        pad_to_multiple_of=8,
    )
    b_ep0_a = collator(wins)
    assert b_ep0_a["input_ids"].shape[1] % 8 == 0

    # Re-calling same epoch is identical (deterministic)
    b_ep0_b = collator(wins)
    assert torch.equal(b_ep0_a["input_ids"], b_ep0_b["input_ids"])
    assert torch.equal(b_ep0_a["labels"], b_ep0_b["labels"])

    # Advancing epoch produces dynamic masks
    collator.set_epoch(1)
    b_ep1 = collator(wins)
    assert not torch.equal(b_ep0_a["labels"], b_ep1["labels"])

    # Order-invariance: reversing batch order produces identical per-example masks!
    collator.set_epoch(0)
    b_rev = collator(list(reversed(wins)))
    # Row 0 of b_rev corresponds to row 3 (longest window) of b_ep0_a
    assert torch.equal(b_rev["labels"][0], b_ep0_a["labels"][3])
    assert torch.equal(b_rev["input_ids"][0], b_ep0_a["input_ids"][3])


def test_collator_with_pytorch_dataloader_and_fixed_eval_masks(tokenizer, tmp_path):
    wins = _make_varlen_windows()
    ds = MLMWindowDataset(wins)
    collator = CausalGuidedMLMCollator(tokenizer=tokenizer, method="M2", base_seed=42)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collator)
    batches = list(loader)
    assert len(batches) == 2
    # Dynamic padding: batch 0 has max len 47, batch 1 has max len 112
    assert batches[0]["input_ids"].shape == (2, 47)
    assert batches[1]["input_ids"].shape == (2, 112)

    # Fixed internal-dev eval masks round-trip and collate cleanly
    fixed_records = build_fixed_eval_mlm_masks(wins, tokenizer, mlm_rate=0.15, eval_seed=999)
    out_file = tmp_path / "fixed_eval.jsonl"
    save_fixed_eval_mlm_masks(fixed_records, out_file)
    reloaded = load_fixed_eval_mlm_masks(out_file)
    assert len(reloaded) == len(wins)

    eval_collator = FixedEvalMLMCollator(pad_token_id=tokenizer.pad_token_id)
    ebatch = eval_collator(reloaded)
    assert set(ebatch.keys()) == {"input_ids", "attention_mask", "labels"}
    assert ebatch["input_ids"].shape == (4, 112)
