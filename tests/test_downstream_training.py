"""Unit and integration tests for Stage 4 training correctness, grad accumulation, caching, and overfit."""

from __future__ import annotations

import pytest
import torch

from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import DownstreamCausalityDataset
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    LengthGroupedBatchSampler,
    build_frozen_mention_cache,
    predict_from_mention_cache,
    predict_on_dataset,
    set_all_seeds,
)


def _make_varied_pair_items() -> list[dict]:
    # 4 windows with wildly varying pair counts: 12, 0, 2, 6 (total = 20 pairs)
    return [
        {
            "window_id": "w0",
            "doc_id": "d0",
            "split": "train",
            "input_ids": [0, 101, 102, 103, 104, 105, 106, 107, 108, 109, 2],
            "attention_mask": [1] * 11,
            "mention_spans": [[1, 2], [3, 4], [5, 7], [8, 9]],
            "mention_ids": ["m0", "m1", "m2", "m3"],
            "mention_event_ids": ["E0", "E1", "E2", "E3"],
            "pair_ids": [f"w0_p{k}" for k in range(12)],
            "pair_src_idx": [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
            "pair_tgt_idx": [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2],
            "pair_src_event_ids": ["E0", "E0", "E0", "E1", "E1", "E1", "E2", "E2", "E2", "E3", "E3", "E3"],
            "pair_tgt_event_ids": ["E1", "E2", "E3", "E0", "E2", "E3", "E0", "E1", "E3", "E0", "E1", "E2"],
            "pair_labels": [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        },
        {
            "window_id": "w1_empty",
            "doc_id": "d1",
            "split": "train",
            "input_ids": [0, 201, 202, 203, 2],
            "attention_mask": [1] * 5,
            "mention_spans": [[1, 2]],
            "mention_ids": ["m10"],
            "mention_event_ids": ["E10"],
            "pair_ids": [],
            "pair_src_idx": [],
            "pair_tgt_idx": [],
            "pair_src_event_ids": [],
            "pair_tgt_event_ids": [],
            "pair_labels": [],
        },
        {
            "window_id": "w2",
            "doc_id": "d2",
            "split": "train",
            "input_ids": [0, 301, 302, 303, 304, 305, 2],
            "attention_mask": [1] * 7,
            "mention_spans": [[1, 2], [4, 5]],
            "mention_ids": ["m20", "m21"],
            "mention_event_ids": ["E20", "E21"],
            "pair_ids": ["w2_p0", "w2_p1"],
            "pair_src_idx": [0, 1],
            "pair_tgt_idx": [1, 0],
            "pair_src_event_ids": ["E20", "E21"],
            "pair_tgt_event_ids": ["E21", "E20"],
            "pair_labels": [1, 0],
        },
        {
            "window_id": "w3",
            "doc_id": "d3",
            "split": "train",
            "input_ids": [0, 401, 402, 403, 404, 405, 406, 407, 2],
            "attention_mask": [1] * 9,
            "mention_spans": [[1, 2], [3, 4], [5, 7]],
            "mention_ids": ["m30", "m31", "m32"],
            "mention_event_ids": ["E30", "E31", "E32"],
            "pair_ids": [f"w3_p{k}" for k in range(6)],
            "pair_src_idx": [0, 0, 1, 1, 2, 2],
            "pair_tgt_idx": [1, 2, 0, 2, 0, 1],
            "pair_src_event_ids": ["E30", "E30", "E31", "E31", "E32", "E32"],
            "pair_tgt_event_ids": ["E31", "E32", "E30", "E32", "E30", "E31"],
            "pair_labels": [1, 0, 0, 1, 0, 0],
        },
    ]


def test_exact_pair_weighted_gradient_accumulation_equivalence():
    items = _make_varied_pair_items()
    ds = DownstreamCausalityDataset(items, include_labels=True)
    collator = DownstreamCausalityCollator(pad_token_id=1, include_labels=True)

    set_all_seeds(42)
    m_single = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_dropout=0.0,
        freeze_encoder=False,
        pretrained=False,
    )
    m_accum = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_dropout=0.0,
        freeze_encoder=False,
        pretrained=False,
    )
    m_accum.load_state_dict(m_single.state_dict())
    # Disable encoder dropout so deterministic exact equivalence holds
    m_single.eval()
    m_accum.eval()

    # 1. Single effective batch of all 4 windows (20 valid pairs)
    full_batch = collator([ds[0], ds[1], ds[2], ds[3]])
    out_full = m_single(**full_batch, pos_weight=5.0)
    assert out_full["num_valid_pairs"] == 20
    out_full["loss_mean"].backward()

    # 2. Microbatch=1 x grad_accum=4 with V_total scaling!
    microbatches = [collator([ds[i]]) for i in range(4)]
    v_total = sum(int(mb["pair_mask"].sum().item()) for mb in microbatches)
    assert v_total == 20
    for mb in microbatches:
        if int(mb["pair_mask"].sum().item()) == 0:
            continue
        out_m = m_accum(**mb, pos_weight=5.0)
        (out_m["loss_sum"] / float(v_total)).backward()

    # Gradients across BOTH encoder and MLP head must match closely!
    for (n1, p1), (n2, p2) in zip(m_single.named_parameters(), m_accum.named_parameters()):
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-3), f"Grad mismatch in {n1}"


def test_cached_frozen_mentions_and_batch_size_invariance():
    items = _make_varied_pair_items()
    ds = DownstreamCausalityDataset(items, include_labels=True)
    device = torch.device("cpu")

    set_all_seeds(42)
    model = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_dropout=0.0,
        freeze_encoder=True,
        pretrained=False,
    ).to(device)

    preds_bs1, _ = predict_on_dataset(model, ds, pad_token_id=1, device=device, batch_size=1, fp16=False)
    preds_bs4, _ = predict_on_dataset(model, ds, pad_token_id=1, device=device, batch_size=4, fp16=False)
    assert len(preds_bs1) == len(preds_bs4) == 20
    for p1, p4 in zip(preds_bs1, preds_bs4):
        assert p1.pair_id == p4.pair_id
        assert p1.logit == pytest.approx(p4.logit, abs=1e-4)

    cache, _ = build_frozen_mention_cache(model, ds, pad_token_id=1, device=device, batch_size=2, fp16=False)
    preds_cached, _ = predict_from_mention_cache(model, cache, device=device, batch_size=4)
    assert len(preds_cached) == 20
    for p1, pc in zip(preds_bs1, preds_cached):
        assert p1.pair_id == pc.pair_id
        assert p1.logit == pytest.approx(pc.logit, abs=1e-4)


def test_length_grouped_sampler_deterministic():
    lengths = [50, 300, 120, 480, 90, 510, 210, 60, 400, 150]
    s1 = LengthGroupedBatchSampler(lengths, batch_size=2, seed=42)
    s2 = LengthGroupedBatchSampler(lengths, batch_size=2, seed=42)
    s1.set_epoch(1)
    s2.set_epoch(1)
    b1 = list(s1)
    b2 = list(s2)
    assert b1 == b2
    assert sorted(i for b in b1 for i in b) == list(range(len(lengths)))

    s1.set_epoch(2)
    assert list(s1) != b1


def test_small_subset_overfit_sanity_and_amp_stability():
    # Verify the model + training loop can cleanly overfit 20 pairs (sanity check ONLY, not generalization!)
    items = _make_varied_pair_items()
    ds = DownstreamCausalityDataset(items, include_labels=True)
    batch = DownstreamCausalityCollator(pad_token_id=1, include_labels=True)([ds[0], ds[2], ds[3]])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_all_seeds(42)
    model = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_hidden_size=128,
        mlp_dropout=0.0,
        freeze_encoder=False,
        pretrained=True,
    ).to(device)
    batch_dev = {k: v.to(device) for k, v in batch.items()}
    opt = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": 5e-5},
            {"params": model.pair_head.parameters(), "lr": 1e-3},
        ]
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    losses = []
    for _ in range(40):
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(**batch_dev, pos_weight=2.0)
        loss = out["loss_mean"]
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.25, f"Expected overfit loss drop: {losses[0]:.4f} -> {losses[-1]:.4f}"
    model.eval()
    with torch.no_grad():
        out_final = model(**batch_dev)
    preds = (torch.sigmoid(out_final["valid_logits"]) >= 0.5).long()
    acc = (preds == out_final["valid_labels"]).float().mean().item()
    assert acc >= 0.95, f"Expected >=95% subset overfit accuracy, got {acc:.3f}"
