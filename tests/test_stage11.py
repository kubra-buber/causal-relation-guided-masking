"""Comprehensive unit and integration tests for Stage 11 (Section 15 verification checklist).

Covers:
  1. Directional pair construction and correct positive/negative labels.
  2. Exclusion of annotated bidirectional reversed positives from negatives.
  3. Constrained document-level relation shuffling (M8) & structural matching.
  4. Auxiliary gradient flow into the shared encoder.
  5. Exact loss normalization invariance to sampled pair count.
  6. Lambda-zero exact equivalence to MLM-only objective.
  7. MLM masking parity across M2, M7, and M8 (byte-identical masks/inputs/labels).
  8. Split leakage prevention (eval_split must be internal_dev; allowed_doc_ids isolates 25% aux).
  9. Independent downstream classifier initialization & strict aux_head discard on export.
  10. Checkpoint loading & resumable mid-run training equivalence.
  11. Reproducible pair sampling across repeated calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoModelForMaskedLM, AutoTokenizer

from src.dataset import CausalRelation, Event, EventMention, ParsedDocument
from src.downstream_model import EventCausalityClassifier
from src.masking import MentionSpec, WindowMaskInput
from src.mlm_trainer import compute_state_dict_sha256
from src.stage11_model import (
    JointMLMRelationalModel,
    compute_normalized_weighted_bce,
    measure_objective_gradient_norms,
)
from src.stage11_relational import (
    build_constrained_shuffled_relation_graphs,
    build_mention_sent_id_lookup,
    build_true_doc_relation_graphs,
    sample_relational_pairs_for_window,
)
from src.stage11_trainer import build_joint_microbatch, train_stage11_joint_mlm


def _make_synthetic_doc_and_window() -> Tuple[ParsedDocument, WindowMaskInput]:
    did = "syn_doc_0"
    # 6 events: E0->E1 (CAUSE), E1->E2 (PRECONDITION), E2->E3 (CAUSE), E3->E2 (bidirectional!), E4->E5 (PRECONDITION)
    m_specs = [
        ("M0", "E0", 0, (1, 2), (1, 2), True, (2, 3)),
        ("M1", "E1", 0, (4, 5), (4, 5), True, (5, 7)),
        ("M2", "E2", 1, (1, 2), (8, 9), True, (9, 10)),
        ("M3", "E3", 1, (4, 5), (11, 12), True, (12, 13)),
        ("M4", "E4", 2, (1, 2), (15, 16), True, (16, 17)),
        ("M5", "E5", 2, (4, 5), (18, 19), True, (19, 20)),
        ("M6", "E6", 2, (6, 7), (20, 21), False, (21, 22)),
    ]
    events = {}
    mentions = []
    w_mentions = []
    for mid, eid, sid, woff, doff, is_c, tok_span in m_specs:
        em = EventMention(did, eid, mid, "Evt", 1, sid, f"trig_{eid}", woff, doff, is_c, "both" if is_c else "neither", is_c, is_c)
        mentions.append(em)
        events[eid] = Event(did, eid, "Evt", 1, [em], is_c, "both" if is_c else "neither", is_c, is_c)
        w_mentions.append(
            MentionSpec(
                mention_id=mid,
                event_id=eid,
                window_subword_span=(tok_span[0], tok_span[1]),
                positions=tuple(range(tok_span[0], tok_span[1])),
                is_true_causal=is_c,
                causal_role="both" if is_c else "neither",
                event_type="Evt",
                trigger_word=f"trig_{eid}",
            )
        )
    rels = [
        CausalRelation(did, "CAUSE", "E0", "E1"),
        CausalRelation(did, "PRECONDITION", "E1", "E2"),
        CausalRelation(did, "CAUSE", "E2", "E3"),
        CausalRelation(did, "PRECONDITION", "E3", "E2"),  # Intentional bidirectional positive!
        CausalRelation(did, "PRECONDITION", "E4", "E5"),
    ]
    doc = ParsedDocument(
        doc_id=did,
        title="Synthetic",
        split="train",
        sentences_tokens=[["w"] * 7, ["w"] * 7, ["w"] * 8],
        sentences_text=["w " * 7] * 3,
        flat_words=["w"] * 22,
        sentence_word_offsets=[(0, 7), (7, 14), (14, 22)],
        events=events,
        mentions=mentions,
        causal_relations=rels,
    )
    input_ids = [0] + list(range(10, 34)) + [2]
    c_pos = tuple(sorted({p for m in w_mentions if m.is_true_causal for p in m.positions}))
    o_pos = tuple(sorted({p for m in w_mentions if not m.is_true_causal for p in m.positions}))
    all_ev = tuple(sorted(set(c_pos) | set(o_pos)))
    win = WindowMaskInput(
        window_id="syn_w0",
        doc_id=did,
        input_ids=list(input_ids),
        attention_mask=[1] * len(input_ids),
        special_tokens_mask=[1] + [0] * (len(input_ids) - 2) + [1],
        eligible_positions=tuple(range(1, len(input_ids) - 1)),
        all_event_positions=all_ev,
        causal_event_positions=c_pos,
        other_event_positions=o_pos,
        partial_event_positions=(),
        complete_mentions=tuple(w_mentions),
    )
    return doc, win


def test_directional_pairs_bidirectional_exclusion_and_reproducibility() -> None:
    doc, win = _make_synthetic_doc_and_window()
    tgraphs = build_true_doc_relation_graphs([doc])
    sent_lkp = build_mention_sent_id_lookup([doc])

    p1, st1 = sample_relational_pairs_for_window(
        win, tgraphs[doc.doc_id], mlm_selected_positions=set(), base_seed=42, exposure_id=0,
        visible_triggers_only=True, target_neg_per_pos=4, sent_id_by_mention_id=sent_lkp,
    )
    p2, _ = sample_relational_pairs_for_window(
        win, tgraphs[doc.doc_id], mlm_selected_positions=set(), base_seed=42, exposure_id=0,
        visible_triggers_only=True, target_neg_per_pos=4, sent_id_by_mention_id=sent_lkp,
    )
    assert p1 == p2  # Strict reproducibility
    assert len(p1) > 0

    # No self-event pairs; positive/negative labels match true graph exactly
    true_edges = tgraphs[doc.doc_id].edges
    for pr in p1:
        assert pr.src_event_id != pr.tgt_event_id
        if pr.label == 1:
            assert (pr.src_event_id, pr.tgt_event_id) in true_edges
        else:
            assert (pr.src_event_id, pr.tgt_event_id) not in true_edges

    # Bidirectional pair (E2, E3) and (E3, E2) must NEVER appear as negative (especially not rev_neg!)
    neg_keys = {(pr.src_event_id, pr.tgt_event_id) for pr in p1 if pr.label == 0}
    assert ("E2", "E3") not in neg_keys
    assert ("E3", "E2") not in neg_keys
    # Non-bidirectional positive E0->E1 SHOULD have E1->E0 as rev_neg
    rev_keys = {(pr.src_event_id, pr.tgt_event_id) for pr in p1 if pr.pool == "rev_neg"}
    assert ("E1", "E0") in rev_keys

    # Visibility filter excludes mentions overlapping MLM targets
    p_vis, st_vis = sample_relational_pairs_for_window(
        win, tgraphs[doc.doc_id], mlm_selected_positions={2}, base_seed=42, exposure_id=0,
        visible_triggers_only=True, sent_id_by_mention_id=sent_lkp,
    )
    assert st_vis["masked_excluded_mentions"] == 1
    for pr in p_vis:
        assert pr.src_event_id != "E0" and pr.tgt_event_id != "E0"


def test_constrained_shuffling_structural_matching_and_budget_isolation() -> None:
    doc, _ = _make_synthetic_doc_and_window()
    shuf_graphs, audit = build_constrained_shuffled_relation_graphs([doc], base_seed=42)
    tgraphs = build_true_doc_relation_graphs([doc])

    assert audit["edge_count_exact_match"] is True
    assert len(shuf_graphs[doc.doc_id].edges) == len(tgraphs[doc.doc_id].edges)
    # Must destroy true directed edges (zero overlap achievable on 6-node graph)
    assert audit["accidental_true_edge_overlap_count"] == 0

    # Allowed-doc isolation for 25% annotation-budget-matched regime
    t_isolated = build_true_doc_relation_graphs([doc], allowed_doc_ids={"other_doc"})
    s_isolated, _ = build_constrained_shuffled_relation_graphs([doc], base_seed=42, allowed_doc_ids={"other_doc"})
    assert len(t_isolated[doc.doc_id].edges) == 0
    assert len(s_isolated[doc.doc_id].edges) == 0


def test_loss_normalization_invariance_and_gradient_flow_and_lambda_zero() -> None:
    # 1. Exact normalization invariance to pair count (duplicating pairs gives identical normalized loss!)
    lg = torch.tensor([0.8, -0.5, 1.2, -1.0, 0.2], dtype=torch.float32)
    yb = torch.tensor([1, 0, 1, 0, 0], dtype=torch.long)
    s1, w1 = compute_normalized_weighted_bce(lg, yb, pos_weight=4.0)
    s2, w2 = compute_normalized_weighted_bce(torch.cat([lg, lg]), torch.cat([yb, yb]), pos_weight=4.0)
    assert abs(float(s1 / w1) - float(s2 / w2)) < 1e-6

    # At zero logits, normalized loss == ln(2) regardless of pos_weight
    s0, w0 = compute_normalized_weighted_bce(torch.zeros(5), yb, pos_weight=7.5)
    assert abs(float(s0 / w0) - float(np.log(2.0))) < 1e-6

    # 2. Auxiliary gradient flows into shared encoder AND lambda=0 reproduces MLM-only gradient identically
    tiny_cfg = AutoConfig.for_model(
        "roberta", vocab_size=128, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
    )
    mlm_m = AutoModelForMaskedLM.from_config(tiny_cfg)
    jm = JointMLMRelationalModel(mlm_m, aux_hidden_size=16, aux_dropout=0.1)

    batch = {
        "input_ids": torch.tensor([[0, 5, 6, 7, 8, 9, 10, 11, 2]], dtype=torch.long),
        "attention_mask": torch.ones((1, 9), dtype=torch.long),
        "mlm_labels": torch.tensor([[-100, -100, 6, -100, -100, -100, 10, -100, -100]], dtype=torch.long),
        "pair_batch_idx": torch.tensor([0, 0], dtype=torch.long),
        "src_starts": torch.tensor([1, 4], dtype=torch.long),
        "src_ends": torch.tensor([2, 5], dtype=torch.long),
        "tgt_starts": torch.tensor([4, 1], dtype=torch.long),
        "tgt_ends": torch.tensor([5, 2], dtype=torch.long),
        "pair_labels": torch.tensor([1, 0], dtype=torch.long),
    }
    gd_pos = measure_objective_gradient_norms(jm, batch, lambda_rel=0.5, aux_pos_weight=4.0, use_amp=False)
    assert gd_pos["enc_grad_norm_mlm"] > 0.0
    assert gd_pos["enc_grad_norm_rel_raw"] > 0.0
    assert gd_pos["enc_grad_norm_rel_scaled"] > 0.0

    gd_zero = measure_objective_gradient_norms(jm, batch, lambda_rel=0.0, aux_pos_weight=4.0, use_amp=False)
    assert gd_zero["enc_grad_norm_rel_scaled"] == 0.0
    assert abs(gd_zero["total_loss"] - gd_zero["mlm_loss"]) < 1e-6


def test_mlm_masking_parity_across_m2_m7_m8() -> None:
    doc, win = _make_synthetic_doc_and_window()
    tok = AutoTokenizer.from_pretrained("distilroberta-base")
    tgraphs = build_true_doc_relation_graphs([doc])
    sgraphs, _ = build_constrained_shuffled_relation_graphs([doc], base_seed=42)
    sent_lkp = build_mention_sent_id_lookup([doc])
    valid_ids = [10, 11, 12, 13, 14, 15]

    b_m2, m_m2 = build_joint_microbatch([win], tok, valid_ids, mlm_seed=42, rel_seed=100042, exposure_ids=[0], doc_graphs=None)
    b_m7, m_m7 = build_joint_microbatch([win], tok, valid_ids, mlm_seed=42, rel_seed=100042, exposure_ids=[0], doc_graphs=tgraphs, sent_id_by_mention_id=sent_lkp)
    b_m8, m_m8 = build_joint_microbatch([win], tok, valid_ids, mlm_seed=42, rel_seed=100042, exposure_ids=[0], doc_graphs=sgraphs, sent_id_by_mention_id=sent_lkp)

    assert torch.equal(b_m2["input_ids"], b_m7["input_ids"])
    assert torch.equal(b_m2["input_ids"], b_m8["input_ids"])
    assert torch.equal(b_m2["mlm_labels"], b_m7["mlm_labels"])
    assert torch.equal(b_m2["mlm_labels"], b_m8["mlm_labels"])
    assert m_m2["mask_pos_sig"] == m_m7["mask_pos_sig"] == m_m8["mask_pos_sig"]
    assert b_m2["pair_labels"].numel() == 0
    assert b_m7["pair_labels"].numel() > 0
    assert b_m8["pair_labels"].numel() > 0


def test_aux_head_discard_independent_downstream_and_resumable_training(tmp_path: Path) -> None:
    # Build tiny local MLM base model to test full training, resume, aux_head discard, & downstream reload
    base_dir = tmp_path / "tiny_base"
    tok = AutoTokenizer.from_pretrained("distilroberta-base")
    tiny_cfg = AutoConfig.for_model(
        "roberta",
        vocab_size=tok.vocab_size,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=66,
    )
    AutoModelForMaskedLM.from_config(tiny_cfg).save_pretrained(base_dir)
    tok.save_pretrained(base_dir)

    doc, win = _make_synthetic_doc_and_window()
    wins = [win] * 6
    tgraphs = build_true_doc_relation_graphs([doc])
    sent_lkp = build_mention_sent_id_lookup([doc])

    cfg = {
        "model": {"base_checkpoint": str(base_dir), "max_length": 64, "expected_hidden_size": 32, "aux_head_hidden_size": 16, "aux_head_dropout": 0.1, "gradient_checkpointing": False},
        "masking": {"mlm_rate": 0.15, "event_budget_cap": 0.25, "corruption": {"mask_prob": 0.8, "random_prob": 0.1, "keep_prob": 0.1}},
        "relational_aux": {"aux_pos_weight": 4.0, "target_neg_per_pos": 4, "max_pos_per_window": 12, "max_pairs_per_window": 64, "visible_triggers_only": True, "distance_match_tol_tokens": 15, "gradient_diag_steps": [1, 4], "divergence_diag_steps": []},
        "mlm_training": {"max_updates": 4, "resume_checkpoint_interval": 2, "eval_interval": 99, "log_interval": 2, "microbatch_size": 2, "grad_accum_steps": 1, "eval_batch_size": 2, "use_length_grouped_batching": False, "length_group_pool_multiplier": 2, "lr": 1e-4, "aux_head_lr": 2e-4, "weight_decay": 0.01, "warmup_ratio": 0.25, "max_grad_norm": 1.0, "fp16": False, "amp_init_scale": 1024.0, "max_skipped_updates_allowed": 5},
    }

    ckpt_full = tmp_path / "ckpt_m7_full"
    meta = train_stage11_joint_mlm(
        condition="M7", seed=42, lambda_rel=0.5, cfg=cfg, train_windows=wins, tokenizer=tok,
        fixed_eval_records=[], device=torch.device("cpu"), checkpoint_dir=ckpt_full,
        doc_graphs=tgraphs, sent_id_by_mention_id=sent_lkp,
    )
    assert meta["successful_updates"] == 4
    assert meta["aux_head_discarded"] is True
    assert len(meta["gradient_diagnostics"]) == 2
    assert not (ckpt_full / "resume_state").exists()

    # Exported HF checkpoint must NOT contain any aux_head parameters
    reloaded_mlm = AutoModelForMaskedLM.from_pretrained(str(ckpt_full))
    assert not any("aux_head" in k for k in reloaded_mlm.state_dict().keys())
    assert compute_state_dict_sha256(reloaded_mlm.roberta) == meta["encoder_state_sha256"]

    # Resumable training equivalence: stop at update 2 -> resume to update 4 == uninterrupted 4-update run
    ckpt_res = tmp_path / "ckpt_m7_resume"
    m_part = train_stage11_joint_mlm(
        condition="M7", seed=42, lambda_rel=0.5, cfg=cfg, train_windows=wins, tokenizer=tok,
        fixed_eval_records=[], device=torch.device("cpu"), checkpoint_dir=ckpt_res,
        doc_graphs=tgraphs, sent_id_by_mention_id=sent_lkp, stop_at_update=2,
    )
    assert m_part["successful_updates"] == 2
    assert (ckpt_res / "resume_state/training_state.pt").exists()
    m_fin = train_stage11_joint_mlm(
        condition="M7", seed=42, lambda_rel=0.5, cfg=cfg, train_windows=wins, tokenizer=tok,
        fixed_eval_records=[], device=torch.device("cpu"), checkpoint_dir=ckpt_res,
        doc_graphs=tgraphs, sent_id_by_mention_id=sent_lkp,
    )
    assert m_fin["successful_updates"] == 4
    assert m_fin["encoder_state_sha256"] == meta["encoder_state_sha256"]

    # Independent downstream classifier initialization on reloaded encoder
    torch.manual_seed(42)
    ds1 = EventCausalityClassifier(str(ckpt_full), mlp_hidden_size=16, freeze_encoder=True, pretrained=True, pair_representation="relational")
    torch.manual_seed(42)
    ds2 = EventCausalityClassifier(str(base_dir), mlp_hidden_size=16, freeze_encoder=True, pretrained=True, pair_representation="relational")
    assert compute_state_dict_sha256(ds1.pair_head) == compute_state_dict_sha256(ds2.pair_head)

    # Split leakage guard check: configs/stage11.yaml must strictly target internal_dev
    import yaml

    s11_cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/stage11.yaml").read_text(encoding="utf-8"))
    assert s11_cfg["downstream"]["eval_split"] == "internal_dev"
    assert "held_out" not in json.dumps(s11_cfg["inputs"]).lower()
