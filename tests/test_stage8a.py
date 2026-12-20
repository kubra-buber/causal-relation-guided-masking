"""Automated unit and verification tests for Stage 8A (supervision subsets & relational readout)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.dataset import load_parsed_documents
from src.downstream_dataset import load_downstream_jsonl_items, load_gold_event_pairs
from src.downstream_model import EventCausalityClassifier
from src.mlm_trainer import compute_state_dict_sha256
from src.relational_readout import (
    build_pair_features,
    compute_pair_feature_dim,
    count_pair_head_parameters,
)
from src.stage8a_analysis import compute_readout_gain_and_interactions
from src.supervision_ablation import construct_nested_supervision_subsets

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_relational_pair_features_math_ordering_and_dims() -> None:
    h_a = torch.tensor([[1.0, 2.0, -3.0], [4.0, 0.5, 2.0]])
    h_b = torch.tensor([[0.5, -1.0, 2.0], [1.0, 1.5, -1.0]])

    z_concat = build_pair_features(h_a, h_b, "concat")
    assert z_concat.shape == (2, 6)
    assert compute_pair_feature_dim(768, "concat") == 1536

    z_rel_ab = build_pair_features(h_a, h_b, "relational")
    z_rel_ba = build_pair_features(h_b, h_a, "relational")
    assert z_rel_ab.shape == (2, 12)
    assert compute_pair_feature_dim(768, "relational") == 3072

    # Exact component checks: [h_A; h_B; h_A - h_B; h_A * h_B]
    assert torch.allclose(z_rel_ab[:, 0:3], h_a)
    assert torch.allclose(z_rel_ab[:, 3:6], h_b)
    assert torch.allclose(z_rel_ab[:, 6:9], h_a - h_b)
    assert torch.allclose(z_rel_ab[:, 9:12], h_a * h_b)
    # Directional subtraction flips sign while element-wise product is symmetric
    assert torch.allclose(z_rel_ab[:, 6:9], -z_rel_ba[:, 6:9])
    assert torch.allclose(z_rel_ab[:, 9:12], z_rel_ba[:, 9:12])


def test_parameter_matched_head_counts_exact() -> None:
    orig = count_pair_head_parameters(768, 256, "concat")
    rel_128 = count_pair_head_parameters(768, 128, "relational")
    rel_256 = count_pair_head_parameters(768, 256, "relational")

    assert orig["input_dim"] == 1536
    assert orig["total_pair_head_params"] == 393_729
    assert rel_128["input_dim"] == 3072
    assert rel_128["total_pair_head_params"] == 393_473
    # Parameter-matched within 0.1%
    assert abs(rel_128["total_pair_head_params"] - orig["total_pair_head_params"]) == 256
    assert rel_256["total_pair_head_params"] == 786_945


def test_relational_classifier_forward_backward_chunking_and_reload(tmp_path: Path) -> None:
    torch.manual_seed(42)
    # Default concat model vs relational param-matched model (pretrained=False for fast unit test)
    m_rel = EventCausalityClassifier(
        encoder_checkpoint="distilroberta-base",
        mlp_hidden_size=128,
        mlp_dropout=0.0,
        freeze_encoder=False,
        pair_chunk_size=2,
        pretrained=False,
        pair_representation="relational",
    )
    assert sum(p.numel() for p in m_rel.pair_head.parameters()) == 393_473
    assert m_rel.model_config.pair_representation == "relational"

    input_ids = torch.tensor([[0, 10, 20, 30, 40, 2]])
    attn = torch.ones_like(input_ids)
    spans = torch.tensor([[[1, 2], [2, 4], [4, 5]]])
    m_mask = torch.tensor([[True, True, True]])
    p_src = torch.tensor([[0, 1, 0, 2, 1, 2]])
    p_tgt = torch.tensor([[1, 0, 2, 0, 2, 1]])
    p_mask = torch.tensor([[True, True, True, True, True, False]])
    p_lbl = torch.tensor([[1, 0, 0, 1, 0, -100]])

    m_rel.eval()
    with torch.no_grad():
        out_chunked = m_rel(input_ids, attn, spans, m_mask, p_src, p_tgt, p_mask, p_lbl, pos_weight=10.0, chunk_size=2)
        out_full = m_rel(input_ids, attn, spans, m_mask, p_src, p_tgt, p_mask, p_lbl, pos_weight=10.0, chunk_size=0)
    assert out_chunked["num_valid_pairs"] == 5
    assert torch.allclose(out_chunked["valid_logits"], out_full["valid_logits"], atol=1e-6)
    # Directional asymmetry: logit(0->1) != logit(1->0)
    assert abs(float(out_full["valid_logits"][0] - out_full["valid_logits"][1])) > 1e-6

    # Gradient flow in fine-tuning mode
    m_rel.train()
    out_tr = m_rel(input_ids, attn, spans, m_mask, p_src, p_tgt, p_mask, p_lbl, pos_weight=10.0)
    assert torch.isfinite(out_tr["loss_mean"])
    out_tr["loss_mean"].backward()
    assert all(p.grad is not None and p.grad.norm().item() > 0 for p in m_rel.pair_head.parameters())
    assert any(p.grad is not None and p.grad.norm().item() > 0 for p in m_rel.encoder.parameters())

    # Exact checkpoint save & reload
    ckpt_dir = tmp_path / "rel_ckpt"
    m_rel.save_checkpoint(ckpt_dir)
    reloaded, _ = EventCausalityClassifier.load_checkpoint(ckpt_dir, device="cpu")
    assert reloaded.model_config.pair_representation == "relational"
    assert compute_state_dict_sha256(m_rel) == compute_state_dict_sha256(reloaded)


def test_historical_stage4_checkpoint_loads_with_default_concat() -> None:
    ckpt_dir = REPO_ROOT / "checkpoints/stage4/M0/frozen_seed42"
    if not ckpt_dir.exists():
        pytest.skip("Stage 4 M0 checkpoint not present.")
    m, _ = EventCausalityClassifier.load_checkpoint(ckpt_dir, device="cpu")
    assert m.model_config.pair_representation == "concat"
    assert sum(p.numel() for p in m.pair_head.parameters()) == 393_729


def test_nested_supervision_subsets_strict_nesting_and_disjointness() -> None:
    split_manifest = json.loads((REPO_ROOT / "data/splits/split_manifest.json").read_text(encoding="utf-8"))
    forbidden = set(split_manifest["splits"]["internal_dev"]) | set(split_manifest["splits"]["held_out_eval"])
    train_docs = load_parsed_documents(REPO_ROOT / "data/processed/train_parsed.jsonl")
    ds_dir = REPO_ROOT / "data/processed/downstream"
    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    train_gold = load_gold_event_pairs(ds_dir / "train_gold_event_pairs.jsonl")

    m1 = construct_nested_supervision_subsets(
        train_docs, train_items, train_gold,
        fractions=(0.10, 0.25, 1.00), draw_seeds=(101, 202, 303), forbidden_doc_ids=forbidden,
    )
    m2 = construct_nested_supervision_subsets(
        train_docs, train_items, train_gold,
        fractions=(0.10, 0.25, 1.00), draw_seeds=(101, 202, 303), forbidden_doc_ids=forbidden,
    )
    assert m1["strict_nesting_verified"] is True
    for dkey in ("draw_0", "draw_1", "draw_2"):
        s10 = set(m1["draws"][dkey]["subsets"]["10pct"]["doc_ids"])
        s25 = set(m1["draws"][dkey]["subsets"]["25pct"]["doc_ids"])
        assert len(s10) == 262
        assert len(s25) == 656
        assert s10.issubset(s25)
        assert s25.isdisjoint(forbidden)
        assert m1["draws"][dkey]["subsets"]["10pct"]["doc_ids_sha256"] == m2["draws"][dkey]["subsets"]["10pct"]["doc_ids_sha256"]


def test_readout_gain_and_interaction_math() -> None:
    orig = {
        "M2": {"e2e_f1": 0.36, "e2e_ap": 0.28},
        "M3": {"e2e_f1": 0.365, "e2e_ap": 0.285},
        "M4": {"e2e_f1": 0.362, "e2e_ap": 0.288},
    }
    rel = {
        "M2": {"e2e_f1": 0.38, "e2e_ap": 0.30},
        "M3": {"e2e_f1": 0.395, "e2e_ap": 0.315},
        "M4": {"e2e_f1": 0.382, "e2e_ap": 0.308},
    }
    rows, inter = compute_readout_gain_and_interactions(orig, rel, conditions=("M2", "M3", "M4"))
    by_c = {r["condition"]: r for r in rows}
    assert abs(by_c["M2"]["delta_f1_pp"] - 2.0) < 1e-6
    assert abs(by_c["M3"]["delta_f1_pp"] - 3.0) < 1e-6
    assert abs(inter["interaction_M2_f1_pp"] - 1.0) < 1e-6
    assert abs(inter["interaction_M4_f1_pp"] - 1.0) < 1e-6
    assert abs(inter["interaction_M2_ap_pp"] - 1.0) < 1e-6
