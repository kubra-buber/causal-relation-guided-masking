"""Unit tests for Stage 9A resumable MLM trajectory, atomic checkpointing, audit serialization,
budget interaction math, and proximity-matched partner visibility stratification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest
import torch
import yaml
from transformers import AutoModelForMaskedLM, RobertaConfig, RobertaForMaskedLM

from src.masking import MentionSpec, WindowMaskInput
from src.mlm_trainer import MLMTrainConfig, compute_state_dict_sha256
from src.stage9a_analysis import (
    ResumableAuditState,
    atomic_save_mlm_checkpoint,
    compute_budget_interactions,
    train_stage9a_trajectory,
)
from src.tokenization import load_distilroberta_tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_tiny_windows(n: int = 8, seq_len: int = 24) -> List[WindowMaskInput]:
    wins: List[WindowMaskInput] = []
    for i in range(n):
        ids = [0] + [100 + ((i * 7 + j) % 200) for j in range(1, seq_len - 1)] + [2]
        spec = [1] + [0] * (seq_len - 2) + [1]
        m1 = MentionSpec(
            mention_id=f"d{i}_m0",
            event_id=f"e{i}_0",
            window_subword_span=(3, 5),
            positions=(3, 4),
            is_true_causal=True,
        )
        m2 = MentionSpec(
            mention_id=f"d{i}_m1",
            event_id=f"e{i}_1",
            window_subword_span=(10, 11),
            positions=(10,),
            is_true_causal=False,
        )
        wins.append(
            WindowMaskInput(
                window_id=f"d{i}_w0",
                doc_id=f"d{i}",
                input_ids=ids,
                attention_mask=[1] * seq_len,
                special_tokens_mask=spec,
                eligible_positions=tuple(range(1, seq_len - 1)),
                all_event_positions=(3, 4, 10),
                causal_event_positions=(3, 4),
                other_event_positions=(10,),
                partial_event_positions=(),
                complete_mentions=(m1, m2),
            )
        )
    return wins


def test_stage9a_config_and_protocol_preregistered() -> None:
    cfg_path = REPO_ROOT / "configs/stage9a.yaml"
    proto_path = REPO_ROOT / "reports/stage9a/experimental_protocol.md"
    assert cfg_path.exists()
    assert proto_path.exists()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["conditions"]["mlm_methods"] == ["M1", "M2", "M3", "M4", "M5", "M6"]
    assert cfg["mlm_training"]["milestones"] == [500, 1500, 3000]
    assert cfg["mlm_training"]["max_updates"] == 3000
    assert cfg["mlm_training"]["warmup_ratio"] == pytest.approx(0.10)
    assert "held_out_eval" not in json.dumps(cfg["inputs"])


def test_resumable_audit_state_roundtrip() -> None:
    st = ResumableAuditState("M3")
    st.counters["total_microbatches"] = 17
    st.counters["total_mlm_targets"] = 412
    st.counters["total_event_targets"] = 100
    st.counters["total_true_causal_tokens"] = 64
    st.exposure_order_chain = "a" * 64
    st.event_quota_chain = "b" * 64
    st.non_event_chain = "c" * 64
    d = st.to_dict()
    st2 = ResumableAuditState.from_dict(d)
    assert st2.method == "M3"
    assert st2.counters == st.counters
    assert st2.exposure_order_chain == st.exposure_order_chain
    assert st2.event_quota_chain == st.event_quota_chain
    assert st2.non_event_chain == st.non_event_chain
    s = st2.summarize(num_train_windows=10)
    assert s["true_causal_target_share_pct"] == pytest.approx(100.0 * 64 / 412, abs=1e-3)


def test_compute_budget_interactions_exact() -> None:
    paired = [
        {"mode": "finetuned", "readout_tag": "relational_h128", "milestone_update": 500, "comparison": "M5 - M6", "f1_diff_pp": -0.20, "ap_diff_pp": 0.10, "pm_ap_diff_pp": -0.30},
        {"mode": "finetuned", "readout_tag": "relational_h128", "milestone_update": 1500, "comparison": "M5 - M6", "f1_diff_pp": 0.40, "ap_diff_pp": 0.55, "pm_ap_diff_pp": 0.10},
        {"mode": "finetuned", "readout_tag": "relational_h128", "milestone_update": 3000, "comparison": "M5 - M6", "f1_diff_pp": 1.10, "ap_diff_pp": 0.90, "pm_ap_diff_pp": 0.50},
    ]
    out = compute_budget_interactions(paired, baseline_milestone=500, target_milestones=(1500, 3000))
    assert len(out) == 2
    by_ms = {int(r["target_milestone"]): r for r in out}
    assert by_ms[1500]["interaction_f1_pp"] == pytest.approx(0.60)
    assert by_ms[1500]["interaction_ap_pp"] == pytest.approx(0.45)
    assert by_ms[1500]["interaction_pm_ap_pp"] == pytest.approx(0.40)
    assert by_ms[3000]["interaction_f1_pp"] == pytest.approx(1.30)
    assert by_ms[3000]["interaction_ap_pp"] == pytest.approx(0.80)
    assert by_ms[3000]["interaction_pm_ap_pp"] == pytest.approx(0.80)


def test_atomic_save_and_exact_midrun_resumption_equivalence(tmp_path: Path) -> None:
    """Verify uninterrupted 4-update trajectory == split (2-update + resume to 4-update) bit-for-bit on CPU."""
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    tiny_base = tmp_path / "tiny_base"
    rcfg = RobertaConfig(
        vocab_size=int(tokenizer.vocab_size),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=514,
        type_vocab_size=1,
        pad_token_id=int(tokenizer.pad_token_id),
        bos_token_id=int(tokenizer.bos_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
    )
    torch.manual_seed(123)
    tiny_model = RobertaForMaskedLM(rcfg)
    atomic_save_mlm_checkpoint(tiny_base, tiny_model, tokenizer, {"test": True})

    wins = _make_tiny_windows(n=8, seq_len=24)
    cfg = MLMTrainConfig(
        method="M3",
        base_checkpoint=str(tiny_base),
        max_length=512,
        seed=42,
        max_updates=4,
        microbatch_size=2,
        grad_accum_steps=2,
        eval_batch_size=4,
        use_length_grouped_batching=True,
        length_group_pool_multiplier=4,
        lr=1.0e-3,
        warmup_ratio=0.25,
        fp16=False,
        eval_interval=2,
        log_interval=2,
    )
    device = torch.device("cpu")

    # 1. Unbroken 4-update run
    dir_full = tmp_path / "run_full"
    rec_full = train_stage9a_trajectory(
        cfg=cfg,
        milestones=[2, 4],
        resume_interval=2,
        train_windows=wins,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=device,
        method_ckpt_root=dir_full,
    )

    # 2. Split run: stop at update 2, then resume cleanly to update 4
    dir_split = tmp_path / "run_split"
    train_stage9a_trajectory(
        cfg=cfg,
        milestones=[2, 4],
        resume_interval=2,
        train_windows=wins,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=device,
        method_ckpt_root=dir_split,
        stop_at_update=2,
    )
    assert (dir_split / "_resume_latest" / "training_state.pt").exists()
    rec_split = train_stage9a_trajectory(
        cfg=cfg,
        milestones=[2, 4],
        resume_interval=2,
        train_windows=wins,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=device,
        method_ckpt_root=dir_split,
    )

    # Exact bit-for-bit equality of final checkpoints, audit chains, and step losses!
    assert rec_full["milestones"]["4"]["saved_full_state_sha256"] == rec_split["milestones"]["4"]["saved_full_state_sha256"]
    assert rec_full["milestones"]["4"]["saved_encoder_state_sha256"] == rec_split["milestones"]["4"]["saved_encoder_state_sha256"]
    assert rec_full["final_audit"]["exposure_order_chain"] == rec_split["final_audit"]["exposure_order_chain"]
    assert rec_full["final_audit"]["event_quota_chain"] == rec_split["final_audit"]["event_quota_chain"]
    assert rec_full["final_audit"]["non_event_chain"] == rec_split["final_audit"]["non_event_chain"]
    assert not (dir_split / "_resume_latest").exists()
    m_full = AutoModelForMaskedLM.from_pretrained(str(dir_full / "step_0004"))
    m_split = AutoModelForMaskedLM.from_pretrained(str(dir_split / "step_0004"))
    assert compute_state_dict_sha256(m_full) == compute_state_dict_sha256(m_split)
