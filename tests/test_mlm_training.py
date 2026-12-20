"""Automated verification suite for Stage 5 matched-budget intermediate MLM pre-training."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
import yaml
from transformers import AutoModelForMaskedLM, RobertaConfig, RobertaForMaskedLM

from src.collator import CausalGuidedMLMCollator, load_fixed_eval_mlm_masks
from src.dataset import load_parsed_documents
from src.downstream_trainer import set_all_seeds
from src.masking import MAIN_METHODS, build_shuffled_map_from_parsed_docs, build_shuffled_map_from_windows
from src.mlm_trainer import (
    MLMTrainConfig,
    TrainingMaskingAuditAccumulator,
    build_dev_target_strata_lookup,
    build_matched_microbatch_stream,
    compute_mlm_loss_sum,
    compute_state_dict_sha256,
    evaluate_fixed_mlm_masks,
    load_train_windows_jsonl,
    train_intermediate_mlm,
    verify_checkpoint_and_downstream_transfer,
    verify_mlm_model_initialization,
)
from src.tokenization import load_distilroberta_tokenizer


def _make_tiny_roberta_mlm(vocab_size: int = 50265) -> RobertaForMaskedLM:
    """Fast tiny RobertaForMaskedLM sharing DistilRoBERTa's vocab/padding conventions."""
    cfg = RobertaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=514,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    return RobertaForMaskedLM(cfg)


@pytest.fixture(scope="module")
def tokenizer():
    return load_distilroberta_tokenizer("distilroberta-base")


@pytest.fixture(scope="module")
def real_train_subset():
    all_wins = load_train_windows_jsonl(Path("data/processed/train_windows_L512_O00.jsonl"))
    # Select 24 windows containing both causal and non-causal events for rich policy testing
    rich = [w for w in all_wins if len(w.causal_event_positions) >= 4 and len(w.other_event_positions) >= 4]
    return rich[:24]


def test_equal_starting_weights_and_model_init_verification(tokenizer):
    m_a = AutoModelForMaskedLM.from_pretrained("distilroberta-base")
    m_b = AutoModelForMaskedLM.from_pretrained("distilroberta-base")
    info_a = verify_mlm_model_initialization(m_a, tokenizer, max_length=512)
    info_b = verify_mlm_model_initialization(m_b, tokenizer, max_length=512)

    assert info_a["model_class"] == "RobertaForMaskedLM"
    assert info_a["vocab_size"] == 50265
    assert info_a["hidden_size"] == 768
    assert info_a["max_position_embeddings"] >= 514
    assert info_a["weights_tied_runtime"] is True
    assert info_a["full_state_sha256"] == info_b["full_state_sha256"]
    assert info_a["encoder_state_sha256"] == info_b["encoder_state_sha256"]


def test_target_count_aware_gradient_accumulation_equivalence(tokenizer, real_train_subset):
    """Exact target-weighted accumulation (sum/T_total) must match an unaccumulated full batch."""
    set_all_seeds(123)
    base = _make_tiny_roberta_mlm(vocab_size=tokenizer.vocab_size)
    m_full = copy.deepcopy(base)
    m_acc = copy.deepcopy(base)

    collator = CausalGuidedMLMCollator(
        tokenizer=tokenizer, method="M3", base_seed=42, exposure_id=0
    )
    # Build two microbatches with intentionally different sequence lengths / target counts
    wins_a = [real_train_subset[0], real_train_subset[1]]
    wins_b = [real_train_subset[2], real_train_subset[3], real_train_subset[4]]
    mb_a = collator(wins_a)
    mb_b = collator(wins_b)
    full_b = collator(wins_a + wins_b)

    t_a = int((mb_a["labels"] != -100).sum().item())
    t_b = int((mb_b["labels"] != -100).sum().item())
    t_full = int((full_b["labels"] != -100).sum().item())
    assert t_a > 0 and t_b > 0 and (t_a + t_b) == t_full
    assert t_a != t_b  # Ensure non-trivial unequal target counts!

    # Unaccumulated full batch
    m_full.zero_grad(set_to_none=True)
    loss_full_sum, n_f = compute_mlm_loss_sum(
        m_full, full_b["input_ids"], full_b["attention_mask"], full_b["labels"]
    )
    assert n_f == t_full
    (loss_full_sum / float(t_full)).backward()

    # Exact target-count-aware accumulation across microbatches A and B
    m_acc.zero_grad(set_to_none=True)
    t_total = t_a + t_b
    for mb in (mb_a, mb_b):
        ls, _ = compute_mlm_loss_sum(m_acc, mb["input_ids"], mb["attention_mask"], mb["labels"])
        (ls / float(t_total)).backward()

    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_acc.named_parameters()):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch in {n1}: max_diff={(p1.grad - p2.grad).abs().max().item()}"
        )


def test_training_time_fairness_data_order_event_parity_and_m4_shuffling(tokenizer, real_train_subset):
    """Verify exact data-order parity across M1-M4, event/non-event parity across M2-M4, and dynamic masks."""
    seq_lengths = [len(w.input_ids) for w in real_train_subset]
    # 24 windows, bs=4 -> 6 microbatches/epoch; 18 microbatches = 3 full exposures per window
    stream = build_matched_microbatch_stream(
        seq_lengths=seq_lengths,
        microbatch_size=4,
        seed=42,
        num_microbatches_needed=18,
        use_length_grouped=True,
    )
    m4_shuf = build_shuffled_map_from_windows(real_train_subset, base_seed=42)

    audits = {}
    for method in MAIN_METHODS:
        collator = CausalGuidedMLMCollator(
            tokenizer=tokenizer,
            method=method,
            mlm_rate=0.15,
            event_budget_cap=0.25,
            base_seed=42,
            shuffled_causal_map=(m4_shuf if method == "M4" else None),
            share_non_event_samples=True,
            record_diagnostics=True,
            return_diagnostics=False,
        )
        acc = TrainingMaskingAuditAccumulator(method=method)
        for ep, win_idxs in stream:
            mb_wins = [real_train_subset[i] for i in win_idxs]
            collator.set_epoch(ep)
            batch = collator(mb_wins)
            assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
            assert collator.last_batch_diagnostics is not None
            acc.record_microbatch(batch, collator.last_batch_diagnostics, mb_wins, exposure_epoch=ep)
        audits[method] = acc.summarize()

    # M1-M4 exact exposure & budget parity
    for m in MAIN_METHODS:
        assert audits[m]["exposure_order_sha256"] == audits["M1"]["exposure_order_sha256"]
        assert audits[m]["total_windows"] == audits["M1"]["total_windows"] == 72
        assert audits[m]["total_input_tokens"] == audits["M1"]["total_input_tokens"]
        assert audits[m]["total_eligible_tokens"] == audits["M1"]["total_eligible_tokens"]
        assert audits[m]["total_mlm_targets"] == audits["M1"]["total_mlm_targets"]
        assert audits[m]["special_token_violations"] == 0
        assert audits[m]["padding_violations"] == 0
        assert audits[m]["duplicate_position_violations"] == 0
        assert audits[m]["budget_violations"] == 0
        assert audits[m]["partial_trigger_violations"] == 0
        assert audits[m]["schema_leakage_violations"] == 0
        assert audits[m]["dynamic_mask_changed_pct"] > 90.0

    # M2-M4 exact event quota & shared non-event positions
    for m in ("M3", "M4"):
        assert audits[m]["total_event_targets"] == audits["M2"]["total_event_targets"]
        assert audits[m]["event_quota_sha256"] == audits["M2"]["event_quota_sha256"]
        assert audits[m]["non_event_positions_sha256"] == audits["M2"]["non_event_positions_sha256"]

    # M3 enriches true causal share; M4 enriches shuffled-designated share
    assert audits["M3"]["true_causal_target_share_pct"] > audits["M2"]["true_causal_target_share_pct"]
    assert audits["M3"]["true_causal_target_share_pct"] > audits["M4"]["true_causal_target_share_pct"]
    assert audits["M4"]["shuffled_participant_target_share_pct"] > audits["M1"]["true_causal_target_share_pct"]


def test_fixed_validation_eval_and_stratification(tokenizer):
    """Verify fixed internal_dev MLM evaluation is deterministic (dropout off) and strata sum cleanly."""
    fixed_records = load_fixed_eval_mlm_masks(
        Path("data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl")
    )[:12]
    strata_lookup = build_dev_target_strata_lookup(
        Path("data/processed/internal_dev_parsed.jsonl"), tokenizer, max_length=512
    )
    model = _make_tiny_roberta_mlm(vocab_size=tokenizer.vocab_size)
    model.train()  # Verify eval restores training state afterward

    r1 = evaluate_fixed_mlm_masks(
        model, fixed_records, pad_token_id=int(tokenizer.pad_token_id),
        device=torch.device("cpu"), batch_size=4, fp16=False, dev_strata_lookup=strata_lookup
    )
    assert model.training is True
    r2 = evaluate_fixed_mlm_masks(
        model, fixed_records, pad_token_id=int(tokenizer.pad_token_id),
        device=torch.device("cpu"), batch_size=4, fp16=False, dev_strata_lookup=strata_lookup
    )
    assert r1["mean_ce"] == pytest.approx(r2["mean_ce"], abs=1e-7)
    assert r1["accuracy"] == pytest.approx(r2["accuracy"], abs=1e-7)
    strata_sum = sum(v["num_targets"] for v in r1["stratified"].values())
    assert strata_sum == r1["num_targets"] > 0


def test_checkpoint_save_reload_and_encoder_transfer_to_downstream(tmp_path, tokenizer, real_train_subset):
    """Train real DistilRoBERTa-base for 2 updates, save checkpoint, and verify downstream transfer."""
    fixed_records = load_fixed_eval_mlm_masks(
        Path("data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl")
    )[:4]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = tmp_path / "M3_seed42"
    cfg = MLMTrainConfig(
        method="M3",
        base_checkpoint="distilroberta-base",
        seed=42,
        microbatch_size=2,
        grad_accum_steps=2,
        eval_batch_size=4,
        lr=5e-5,
        fp16=(device.type == "cuda"),
        max_updates=2,
        eval_interval=2,
        log_interval=2,
    )
    res = train_intermediate_mlm(
        cfg=cfg,
        train_windows=real_train_subset[:12],
        tokenizer=tokenizer,
        fixed_eval_records=fixed_records,
        device=device,
        checkpoint_dir=ckpt_dir,
    )
    assert res["compute_summary"]["successful_updates"] == 2
    assert res["compute_summary"]["skipped_updates"] == 0

    transfer = verify_checkpoint_and_downstream_transfer(
        checkpoint_dir=ckpt_dir,
        sample_records=fixed_records,
        pad_token_id=int(tokenizer.pad_token_id),
        device=device,
    )
    assert transfer["full_state_sha256_match"] is True
    assert transfer["encoder_state_sha256_match"] is True
    assert transfer["encoder_updated_from_m0"] is True
    assert transfer["downstream_has_lm_head"] is False
    assert transfer["downstream_pair_head_params"] == (1536 * 256 + 256 + 256 * 1 + 1)
    assert transfer["encoder_transfer_max_abs_hidden_diff"] < 1e-6


def test_checkpoint_resumption_exact_exposure_and_weights(tmp_path, tokenizer, real_train_subset):
    """Verify stopping at update 2 and resuming to update 4 matches continuous 4-update run."""
    fixed_records = load_fixed_eval_mlm_masks(
        Path("data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl")
    )[:4]
    # Use a local saved tiny RobertaForMaskedLM as base_checkpoint for fast deterministic CPU resume test
    tiny_base_dir = tmp_path / "tiny_base"
    set_all_seeds(77)
    tiny_base = _make_tiny_roberta_mlm(vocab_size=tokenizer.vocab_size)
    tiny_base.save_pretrained(tiny_base_dir)
    tokenizer.save_pretrained(tiny_base_dir)

    cfg = MLMTrainConfig(
        method="M2",
        base_checkpoint=str(tiny_base_dir),
        seed=42,
        microbatch_size=2,
        grad_accum_steps=2,
        eval_batch_size=4,
        lr=1e-3,
        fp16=False,
        max_updates=4,
        eval_interval=4,
        log_interval=4,
    )
    device = torch.device("cpu")

    # Continuous 4 updates
    cont_dir = tmp_path / "cont"
    res_cont = train_intermediate_mlm(
        cfg=cfg,
        train_windows=real_train_subset[:12],
        tokenizer=tokenizer,
        fixed_eval_records=fixed_records,
        device=device,
        checkpoint_dir=cont_dir,
    )

    # Split: 2 updates -> save -> resume -> 4 updates
    part_dir = tmp_path / "part"
    res_part = train_intermediate_mlm(
        cfg=cfg,
        train_windows=real_train_subset[:12],
        tokenizer=tokenizer,
        fixed_eval_records=fixed_records,
        device=device,
        checkpoint_dir=part_dir,
        stop_at_update=2,
    )
    assert res_part["compute_summary"]["successful_updates"] == 2
    assert res_part["compute_summary"]["microbatch_cursor"] == 4

    resumed_dir = tmp_path / "resumed"
    res_resumed = train_intermediate_mlm(
        cfg=cfg,
        train_windows=real_train_subset[:12],
        tokenizer=tokenizer,
        fixed_eval_records=fixed_records,
        device=device,
        checkpoint_dir=resumed_dir,
        resume_from_dir=part_dir,
    )
    assert res_resumed["compute_summary"]["successful_updates"] == 4
    assert res_resumed["compute_summary"]["microbatch_cursor"] == 8

    # Compare final weights between continuous and resumed runs
    m_c = AutoModelForMaskedLM.from_pretrained(str(cont_dir))
    m_r = AutoModelForMaskedLM.from_pretrained(str(resumed_dir))
    max_w_diff = max(
        (m_c.state_dict()[k] - m_r.state_dict()[k]).abs().max().item()
        for k in m_c.state_dict().keys()
    )
    assert max_w_diff < 1e-6, f"Resumed weights diverged from continuous run: max_diff={max_w_diff}"


def test_small_subset_mlm_overfit_sanity_and_amp_stability(tokenizer, real_train_subset):
    """Small-subset MLM overfit check (training correctness only, not generalization)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fixed_records = load_fixed_eval_mlm_masks(
        Path("data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl")
    )[:2]
    cfg = MLMTrainConfig(
        method="M3",
        base_checkpoint="distilroberta-base",
        seed=42,
        microbatch_size=4,
        grad_accum_steps=1,
        eval_batch_size=2,
        lr=1.5e-4,
        warmup_ratio=0.05,
        fp16=(device.type == "cuda"),
        max_updates=20,
        eval_interval=0,
        log_interval=20,
    )
    res = train_intermediate_mlm(
        cfg=cfg,
        train_windows=real_train_subset[:4],
        tokenizer=tokenizer,
        fixed_eval_records=fixed_records,
        device=device,
        checkpoint_dir=None,
    )
    hist = res["train_step_history"]
    assert res["compute_summary"]["skipped_updates"] == 0
    assert len(hist) == 20
    first_3 = sum(r["train_loss"] for r in hist[:3]) / 3.0
    last_3 = sum(r["train_loss"] for r in hist[-3:]) / 3.0
    assert last_3 < first_3 * 0.75, f"Expected MLM overfit loss drop; first3={first_3:.4f}, last3={last_3:.4f}"


def test_stage5_config_and_scripts_never_access_held_out_eval():
    cfg_raw = yaml.safe_load(Path("configs/stage5.yaml").read_text(encoding="utf-8"))
    for k, v in cfg_raw.get("inputs", {}).items():
        assert "held_out" not in str(k).lower()
        assert "held_out" not in str(v).lower()
    for script in ("scripts/profile_mlm_training.py", "scripts/train_mlm.py", "scripts/evaluate_mlm.py", "scripts/run_stage5.py"):
        text = Path(script).read_text(encoding="utf-8")
        assert "held_out_eval" not in text
