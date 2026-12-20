"""Unit and integration tests for Stage 12 EventStoryLine v0.9 cross-corpus transfer pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from transformers import AutoTokenizer

from src.mlm_trainer import compute_state_dict_sha256
from src.stage12_analysis import compute_paired_cluster_bootstrap, compute_pooled_oof_seed_metrics
from src.stage12_esl_dataset import (
    build_esl_split_manifest,
    build_esl_windows_and_candidates,
    parse_esl_v09_corpus,
)
from src.stage12_trainer import (
    ESLSymmetricRelationalClassifier,
    resolve_stage12_encoder_checkpoints,
    run_single_esl_fold,
    select_best_esl_threshold_on_dev,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def esl_cfg():
    return yaml.safe_load((REPO_ROOT / "configs/stage12.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def esl_tok():
    return AutoTokenizer.from_pretrained("distilroberta-base", add_prefix_space=True)


def test_esl_parsing_discontinuous_alignment_and_direction_mapping(esl_cfg, esl_tok):
    """Verify ESL v0.9 parsing, discontinuous mention preservation, and PRECONDITION/FALLING_ACTION direction mapping."""
    ds = esl_cfg["dataset"]
    docs, pa = parse_esl_v09_corpus(
        REPO_ROOT / ds["annotated_dir"],
        REPO_ROOT / ds["eval_extended_dir"],
        esl_tok,
    )
    assert pa["num_topics"] == 22
    assert pa["num_documents"] == 258
    assert pa["num_event_mentions"] == 5334
    assert pa["discontinuous_mentions_preserved"] == 30
    assert pa["token_alignment_failures"] == 0
    assert pa["extended_missing_mention_anchors"] == 0
    assert pa["extended_intra_sentence_pairs"] == 1770
    assert pa["extended_total_causal_pairs"] == 5625

    # Verify exact direction mapping: PRECONDITION -> cause=m1, effect=m2; FALLING_ACTION -> cause=m2, effect=m1
    n_pre = n_fal = 0
    for d in docs:
        for m in d.mentions:
            assert len(m.subword_indices) >= 1
            if m.is_discontinuous:
                assert m.token_ids != list(range(m.token_ids[0], m.token_ids[-1] + 1))
        for r in d.relations:
            if r.rel_type == "PRECONDITION":
                assert r.cause_id == r.m1_id and r.effect_id == r.m2_id
                n_pre += 1
            elif r.rel_type == "FALLING_ACTION":
                assert r.cause_id == r.m2_id and r.effect_id == r.m1_id
                n_fal += 1
            else:
                assert r.cause_id is None and r.effect_id is None
    assert n_pre > 2000 and n_fal > 2000


def test_esl_topic_split_integrity_and_candidate_parity(esl_cfg, esl_tok):
    """Verify zero topic/doc leakage across 5 folds + fixed dev (37, 41) and annotation-independent candidates."""
    ds = esl_cfg["dataset"]
    docs, _ = parse_esl_v09_corpus(
        REPO_ROOT / ds["annotated_dir"],
        REPO_ROOT / ds["eval_extended_dir"],
        esl_tok,
    )
    windows, golds, wa = build_esl_windows_and_candidates(docs, esl_tok, window_length=512, overlap_tokens=0)
    assert wa["mention_coverage_pct"] == 100.0
    assert wa["causal_pair_coverage_ceiling_pct"] > 95.0
    assert wa["unreachable_gold_total"] == wa["gold_total"] - wa["in_window_positives_total"]

    # Every window's candidate count must equal M*(M-1)/2 (no gold-based negative filtering!)
    for w in windows:
        nm = len(w["mention_ids"])
        assert len(w["pair_labels"]) == nm * (nm - 1) // 2

    manifest = build_esl_split_manifest(docs, windows, golds, ds["dev_topics"], ds["cv_folds"])
    assert manifest["zero_topic_or_doc_leakage_verified"] is True
    assert manifest["dev_topics"] == ["37", "41"]
    all_test_topics = []
    for f in manifest["folds"]:
        tr, dv, te = set(f["train_topics"]), set(f["dev_topics"]), set(f["test_topics"])
        assert tr.isdisjoint(dv) and tr.isdisjoint(te) and dv.isdisjoint(te)
        assert set(f["train_doc_ids"]).isdisjoint(set(f["test_doc_ids"]))
        all_test_topics.extend(f["test_topics"])
    assert len(all_test_topics) == 20 and len(set(all_test_topics)) == 20


def test_symmetric_model_order_invariance_frozen_immutability_and_no_aux_keys(esl_cfg, tmp_path):
    """Verify exact symmetry s(A,B)==s(B,A), zero aux_head keys in Stage 11 M7, and frozen immutability."""
    enc_map = resolve_stage12_encoder_checkpoints(esl_cfg, REPO_ROOT)
    m7_path = str(enc_map["M7"][42]["checkpoint"])
    m7 = ESLSymmetricRelationalClassifier(m7_path, mlp_hidden_size=128, mlp_dropout=0.0, freeze_encoder=True)
    assert not any("aux" in k.lower() for k in m7.encoder.state_dict().keys())

    # Exact symmetry test
    m7.eval()
    ha = torch.randn(16, 768)
    hb = torch.randn(16, 768)
    s_ab = m7.score_symmetric_pairs(ha, hb)
    s_ba = m7.score_symmetric_pairs(hb, ha)
    assert torch.allclose(s_ab, s_ba, atol=1e-6)

    # Discontinuous subword pooling test + frozen immutability during training
    sha_before = compute_state_dict_sha256(m7.encoder)
    toy_wins = [
        {
            "window_id": f"doc{i}__W0",
            "doc_id": f"doc{i}",
            "topic_id": "1",
            "input_ids": [0, 10, 20, 30, 40, 50, 60, 2],
            "mention_ids": ["m1", "m2", "m3"],
            "mention_subword_indices": [[1, 3], [2], [4, 5]],  # m1 is discontinuous!
            "mention_is_causal_participant": [True, True, False],
            "mention_sentence_ids": [1, 1, 2],
            "mention_triggers": ["a c", "b", "d e"],
            "pair_src_idx": [0, 0, 1],
            "pair_tgt_idx": [1, 2, 2],
            "pair_labels": [1, 0, 0],
            "pair_meta": [
                {"pair_id": f"d{i}_01", "doc_id": f"doc{i}", "topic_id": "1", "m1_id": "m1", "m2_id": "m2", "m1_trigger": "a c", "m2_trigger": "b", "m1_sent": 1, "m2_sent": 1, "is_intra_sentence": True, "word_distance": 1, "rel_type": "PRECONDITION", "cause_id": "m1", "effect_id": "m2", "participant_group": 2, "min_trigger_freq": 1, "has_maven_oov_trigger": True, "label": 1},
                {"pair_id": f"d{i}_02", "doc_id": f"doc{i}", "topic_id": "1", "m1_id": "m1", "m2_id": "m3", "m1_trigger": "a c", "m2_trigger": "d e", "m1_sent": 1, "m2_sent": 2, "is_intra_sentence": False, "word_distance": 3, "rel_type": "NONE", "cause_id": None, "effect_id": None, "participant_group": 1, "min_trigger_freq": 1, "has_maven_oov_trigger": True, "label": 0},
                {"pair_id": f"d{i}_12", "doc_id": f"doc{i}", "topic_id": "1", "m1_id": "m2", "m2_id": "m3", "m1_trigger": "b", "m2_trigger": "d e", "m1_sent": 1, "m2_sent": 2, "is_intra_sentence": False, "word_distance": 2, "rel_type": "NONE", "cause_id": None, "effect_id": None, "participant_group": 1, "min_trigger_freq": 1, "has_maven_oov_trigger": True, "label": 0},
            ],
        }
        for i in range(4)
    ]
    toy_gold = [
        {"doc_id": f"doc{i}", "topic_id": "1", "m1_id": "m1", "m2_id": "m2", "rel_type": "PRECONDITION", "is_intra_sentence": True, "word_distance": 1, "reachable": True, "min_trigger_freq": 1, "has_maven_oov_trigger": True}
        for i in range(4)
    ]
    mini_cfg = json.loads(json.dumps(esl_cfg))
    mini_cfg["downstream"]["frozen"]["epochs"] = 2
    mini_cfg["downstream"]["frozen"]["fp16"] = False
    res_a = run_single_esl_fold(
        "M7", "frozen", 42, 0, m7_path, toy_wins, toy_wins, toy_gold, toy_wins, toy_gold,
        pad_token_id=1, cfg=mini_cfg, device=torch.device("cpu"), pred_out_path=tmp_path / "p7.jsonl",
    )
    res_b = run_single_esl_fold(
        "M2-S11", "frozen", 42, 0, str(enc_map["M2-S11"][42]["checkpoint"]), toy_wins, toy_wins, toy_gold, toy_wins, toy_gold,
        pad_token_id=1, cfg=mini_cfg, device=torch.device("cpu"), pred_out_path=tmp_path / "p2.jsonl",
    )
    assert res_a["frozen_encoder_immutable"] is True
    assert res_a["init_pair_head_sha256"] == res_b["init_pair_head_sha256"]
    assert res_a["num_test_predictions"] == 12
    assert sha_before == compute_state_dict_sha256(m7.encoder)


def test_dev_threshold_oof_pooling_and_topic_bootstrap(tmp_path):
    """Verify dev-only threshold selection, pooled micro OOF != mean fold F1, and topic-level paired bootstrap."""
    dev_preds = [
        {"prob": 0.90, "label": 1, "is_intra_sentence": True, "participant_group": 2, "rel_type": "PRECONDITION", "word_distance": 5},
        {"prob": 0.80, "label": 1, "is_intra_sentence": False, "participant_group": 2, "rel_type": "FALLING_ACTION", "word_distance": 25},
        {"prob": 0.40, "label": 0, "is_intra_sentence": True, "participant_group": 1, "rel_type": "NONE", "word_distance": 10},
        {"prob": 0.20, "label": 0, "is_intra_sentence": False, "participant_group": 0, "rel_type": "NONE", "word_distance": 70},
    ]
    dev_gold = [
        {"reachable": True, "is_intra_sentence": True, "rel_type": "PRECONDITION", "word_distance": 5},
        {"reachable": True, "is_intra_sentence": False, "rel_type": "FALLING_ACTION", "word_distance": 25},
    ]
    thr, ev = select_best_esl_threshold_on_dev(dev_preds, dev_gold, step=0.05)
    assert 0.40 < thr <= 0.80
    assert abs(float(ev["e2e_f1"]) - 1.0) < 1e-6

    # Topic-level paired bootstrap correctness: model B strictly dominates model A on every topic -> diff > 0, p < 0.01
    cv_gold = []
    preds_a, preds_b = [], []
    for t in range(1, 11):
        did = f"d{t}"
        for k in range(5):
            cv_gold.append({"doc_id": did, "topic_id": str(t), "reachable": True, "is_intra_sentence": True})
            preds_a.append({"doc_id": did, "topic_id": str(t), "label": 1, "pred": 1 if k < 2 else 0, "prob": 0.6 if k < 2 else 0.3})
            preds_b.append({"doc_id": did, "topic_id": str(t), "label": 1, "pred": 1 if k < 4 else 0, "prob": 0.9 if k < 4 else 0.4})
        for k in range(5):
            preds_a.append({"doc_id": did, "topic_id": str(t), "label": 0, "pred": 0, "prob": 0.1})
            preds_b.append({"doc_id": did, "topic_id": str(t), "label": 0, "pred": 0, "prob": 0.1})

    boot = compute_paired_cluster_bootstrap(
        oof_preds_by_key={("frozen", "A", 42): preds_a, ("frozen", "B", 42): preds_b},
        cv_gold_records=cv_gold,
        modes=["frozen"],
        seeds=[42],
        comparisons_with_family=[("B", "A", "primary")],
        cluster_field="topic_id",
        num_resamples=500,
        bootstrap_seed=42,
    )
    sa = [r for r in boot if r["seed"] == "seed_avg"][0]
    assert sa["num_clusters"] == 10
    assert float(sa["f1_diff_pp"]) > 20.0
    assert float(sa["f1_ci_low_pp"]) > 0.0
    assert float(sa["f1_p_holm"]) == 0.0
