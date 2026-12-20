"""Unit tests for EventCausalityClassifier: pooling, ordering, chunking, gradients, and checkpoints."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import DownstreamCausalityDataset
from src.downstream_model import EventCausalityClassifier


def _make_tiny_batch():
    items = [
        {
            "window_id": "w0",
            "doc_id": "d0",
            "split": "train",
            "input_ids": [0, 100, 200, 300, 400, 500, 600, 2],
            "attention_mask": [1] * 8,
            "mention_spans": [[1, 2], [3, 5], [6, 7]],
            "mention_ids": ["m0", "m1", "m2"],
            "mention_event_ids": ["E0", "E1", "E2"],
            "pair_ids": ["p0", "p1", "p2", "p3", "p4", "p5"],
            "pair_src_idx": [0, 1, 0, 2, 1, 2],
            "pair_tgt_idx": [1, 0, 2, 0, 2, 1],
            "pair_src_event_ids": ["E0", "E1", "E0", "E2", "E1", "E2"],
            "pair_tgt_event_ids": ["E1", "E0", "E2", "E0", "E2", "E1"],
            "pair_labels": [1, 0, 0, 0, 1, 0],
        },
        {
            "window_id": "w1_empty",
            "doc_id": "d1",
            "split": "train",
            "input_ids": [0, 150, 250, 2],
            "attention_mask": [1] * 4,
            "mention_spans": [],
            "mention_ids": [],
            "mention_event_ids": [],
            "pair_ids": [],
            "pair_src_idx": [],
            "pair_tgt_idx": [],
            "pair_src_event_ids": [],
            "pair_tgt_event_ids": [],
            "pair_labels": [],
        },
    ]
    ds = DownstreamCausalityDataset(items, include_labels=True)
    collator = DownstreamCausalityCollator(pad_token_id=1, include_labels=True)
    return collator([ds[0], ds[1]])


def test_mean_pooling_exact_values_and_padded_mention_zeroing():
    # B=1, L=6, H=2
    hidden = torch.tensor(
        [[[0.0, 0.0], [1.0, 2.0], [3.0, 6.0], [10.0, 20.0], [30.0, 40.0], [99.0, 99.0]]]
    )
    # Mention 0: [1, 3) -> mean([1,2], [3,6]) = [2.0, 4.0]
    # Mention 1: [3, 4) -> [10.0, 20.0]
    # Mention 2: padded [0, 0) mask=False -> [0.0, 0.0]
    spans = torch.tensor([[[1, 3], [3, 4], [0, 0]]])
    mask = torch.tensor([[True, True, False]])

    pooled = EventCausalityClassifier.pool_mentions(hidden, spans, mask)
    assert torch.allclose(pooled[0, 0], torch.tensor([2.0, 4.0]))
    assert torch.allclose(pooled[0, 1], torch.tensor([10.0, 20.0]))
    assert torch.allclose(pooled[0, 2], torch.tensor([0.0, 0.0]))


def test_pair_ordering_chunk_equivalence_loss_and_checkpoint_reload(tmp_path):
    torch.manual_seed(42)
    batch = _make_tiny_batch()
    model = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_hidden_size=256,
        mlp_dropout=0.0,  # disable dropout for exact numerical equivalence checks
        freeze_encoder=False,
        pair_chunk_size=2048,
        pretrained=False,
    )
    assert model.model_config.hidden_size == 768
    model.eval()

    out_full = model(**batch, pos_weight=5.0, chunk_size=0)
    out_chunk = model(**batch, pos_weight=5.0, chunk_size=2)

    assert out_full["num_valid_pairs"] == 6
    assert torch.allclose(out_full["valid_logits"], out_chunk["valid_logits"], atol=1e-5)

    # Ordering distinguishes A->B (slot 0: E0->E1) from B->A (slot 1: E1->E0)
    assert not torch.isclose(out_full["valid_logits"][0], out_full["valid_logits"][1])

    # Exact manual loss verification
    expected_sum = F.binary_cross_entropy_with_logits(
        out_full["valid_logits"].float(),
        torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        pos_weight=torch.tensor([5.0]),
        reduction="sum",
    )
    assert torch.allclose(out_full["loss_sum"], expected_sum, atol=1e-5)
    assert torch.allclose(out_full["loss_mean"], expected_sum / 6.0, atol=1e-5)

    # Checkpoint save/reload produces exact identical logits
    ckpt_dir = tmp_path / "ckpt_e2e"
    model.save_checkpoint(ckpt_dir, extra_metadata={"best_threshold": 0.62})
    reloaded, extra = EventCausalityClassifier.load_checkpoint(ckpt_dir, device="cpu")
    reloaded.eval()
    out_rel = reloaded(**batch)
    assert extra["best_threshold"] == pytest.approx(0.62)
    assert torch.allclose(out_full["valid_logits"], out_rel["valid_logits"], atol=1e-6)


def test_gradient_flow_frozen_vs_finetune_and_grad_checkpointing():
    batch = _make_tiny_batch()

    # 1. Frozen encoder: encoder stays eval(), ZERO encoder grads, non-zero head grads
    torch.manual_seed(42)
    m_frozen = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_dropout=0.1,
        freeze_encoder=True,
        pretrained=False,
    )
    m_frozen.train()
    assert m_frozen.encoder.training is False
    out_f = m_frozen(**batch, pos_weight=10.0)
    out_f["loss_mean"].backward()
    assert all(p.grad is None for p in m_frozen.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_frozen.pair_head.parameters())

    # 2. End-to-end fine-tuning: BOTH encoder and head receive finite non-zero grads,
    #    and pair_head_grad_checkpoint=True matches uncheckpointed grads!
    torch.manual_seed(42)
    m_a = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_dropout=0.0,
        freeze_encoder=False,
        pair_chunk_size=2,
        pair_head_grad_checkpoint=False,
        pretrained=False,
    )
    torch.manual_seed(42)
    m_b = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_dropout=0.0,
        freeze_encoder=False,
        pair_chunk_size=2,
        pair_head_grad_checkpoint=True,
        pretrained=False,
    )
    m_b.load_state_dict(m_a.state_dict())
    m_a.eval()
    m_b.eval()
    # Enable training mode only for grad_checkpoint check (dropout=0.0 so deterministic)
    m_a.train()
    m_b.train()
    m_a.encoder.eval()  # disable encoder dropout so exact comparison holds
    m_b.encoder.eval()

    out_a = m_a(**batch, pos_weight=5.0)
    out_a["loss_mean"].backward()
    out_b = m_b(**batch, pos_weight=5.0)
    out_b["loss_mean"].backward()

    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_a.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m_a.pair_head.parameters())
    for (na, pa), (nb, pb) in zip(m_a.pair_head.named_parameters(), m_b.pair_head.named_parameters()):
        assert torch.allclose(pa.grad, pb.grad, atol=1e-5), f"Grad mismatch in {na}"


def test_empty_pair_batch_safe_forward():
    items = [
        {
            "window_id": "w_empty",
            "doc_id": "d_empty",
            "split": "train",
            "input_ids": [0, 100, 200, 2],
            "attention_mask": [1, 1, 1, 1],
            "mention_spans": [],
            "mention_ids": [],
            "mention_event_ids": [],
            "pair_ids": [],
            "pair_src_idx": [],
            "pair_tgt_idx": [],
            "pair_src_event_ids": [],
            "pair_tgt_event_ids": [],
            "pair_labels": [],
        }
    ]
    ds = DownstreamCausalityDataset(items, include_labels=True)
    batch = DownstreamCausalityCollator(pad_token_id=1, include_labels=True)([ds[0]])
    model = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base", freeze_encoder=True, pretrained=False
    )
    out = model(**batch, pos_weight=10.0)
    assert out["num_valid_pairs"] == 0
    assert out["valid_logits"].shape == (0,)
    assert out["loss_sum"].item() == 0.0
