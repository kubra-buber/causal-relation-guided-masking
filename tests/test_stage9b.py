"""Unit tests for Stage 9B multi-seed config, seed-42 reuse verification, masking audit,
resumable 500-update MLM trainer (M3 & M5), seed-averaged paired bootstrap, and plotting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pytest
import torch
import yaml
from transformers import AutoModelForMaskedLM, RobertaConfig, RobertaForMaskedLM

from src.causal_pair_masking import build_corpus_window_causal_graphs
from src.dataset import CausalRelation, Event, EventMention, ParsedDocument
from src.downstream_dataset import GoldEventPair
from src.evaluation import MentionPairPrediction
from src.masking import MentionSpec, WindowMaskInput
from src.mlm_trainer import MLMTrainConfig, compute_state_dict_sha256
from src.stage9b_analysis import (
    aggregate_downstream_across_seeds,
    compute_paired_seed_differences,
    paired_bootstrap_seed_averaged_f1_and_ap,
    run_stage9b_masking_audit,
    train_stage9b_mlm_500,
)
from src.stage9b_plotting import (
    plot_fig1_downstream_f1_ap_multiseed,
    plot_fig2_paired_effects_multiseed,
    plot_fig3_frozen_vs_finetuned_multiseed,
    plot_fig4_relational_vs_concat_multiseed,
    plot_fig5_mlm_accuracy_vs_downstream,
    plot_fig6_pm_edge_and_directionality,
    plot_fig7_partner_visibility_multiseed,
)
from src.tokenization import load_distilroberta_tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_synthetic_corpus(n: int = 8, seq_len: int = 32):
    wins: List[WindowMaskInput] = []
    docs_by_id: Dict[str, ParsedDocument] = {}
    graphs_by_wid: Dict[str, WindowCausalGraph] = {}
    for i in range(n):
        ids = [0] + [100 + ((i * 11 + j) % 200) for j in range(1, seq_len - 1)] + [2]
        spec = [1] + [0] * (seq_len - 2) + [1]
        m0 = MentionSpec(f"d{i}_m0", f"e{i}_0", (3, 5), (3, 4), True)
        m1 = MentionSpec(f"d{i}_m1", f"e{i}_1", (9, 10), (9,), True)
        m2 = MentionSpec(f"d{i}_m2", f"e{i}_2", (15, 16), (15,), False)
        m3 = MentionSpec(f"d{i}_m3", f"e{i}_3", (21, 22), (21,), True)
        w = WindowMaskInput(
            window_id=f"d{i}_w0",
            doc_id=f"d{i}",
            input_ids=ids,
            attention_mask=[1] * seq_len,
            special_tokens_mask=spec,
            eligible_positions=tuple(range(1, seq_len - 1)),
            all_event_positions=(3, 4, 9, 15, 21),
            causal_event_positions=(3, 4, 9, 21),
            other_event_positions=(15,),
            partial_event_positions=(),
            complete_mentions=(m0, m1, m2, m3),
        )
        wins.append(w)
        em0 = EventMention(f"d{i}", f"e{i}_0", f"d{i}_m0", "T", 0, 0, "cause", (1, 2), (1, 2), True, "source", True, False)
        em1 = EventMention(f"d{i}", f"e{i}_1", f"d{i}_m1", "T", 0, 0, "eff", (5, 6), (5, 6), True, "target", True, False)
        em2 = EventMention(f"d{i}", f"e{i}_2", f"d{i}_m2", "T", 0, 0, "other", (8, 9), (8, 9), False, "neither", False, False)
        em3 = EventMention(f"d{i}", f"e{i}_3", f"d{i}_m3", "T", 0, 0, "c2", (11, 12), (11, 12), True, "source", True, False)
        docs_by_id[f"d{i}"] = ParsedDocument(
            doc_id=f"d{i}",
            title=f"Doc {i}",
            split="train",
            sentences_tokens=[["w"] * seq_len],
            sentences_text=[" ".join(["w"] * seq_len)],
            flat_words=["w"] * seq_len,
            sentence_word_offsets=[(0, seq_len)],
            events={
                f"e{i}_0": Event(f"d{i}", f"e{i}_0", "T", 0, [em0], True, "source", True, False),
                f"e{i}_1": Event(f"d{i}", f"e{i}_1", "T", 0, [em1], True, "target", True, False),
                f"e{i}_2": Event(f"d{i}", f"e{i}_2", "T", 0, [em2], False, "neither", False, False),
                f"e{i}_3": Event(f"d{i}", f"e{i}_3", "T", 0, [em3], True, "source", True, False),
            },
            mentions=[em0, em1, em2, em3],
            causal_relations=[CausalRelation(f"d{i}", "CAUSE", f"e{i}_0", f"e{i}_1")],
        )
    graphs_by_wid = build_corpus_window_causal_graphs(wins, docs_by_id)
    return wins, docs_by_id, graphs_by_wid


def test_stage9b_config_protocol_and_seed42_reuse_paths() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/stage9b.yaml").read_text(encoding="utf-8"))
    proto = REPO_ROOT / "reports/stage9b/experimental_protocol.md"
    assert proto.exists()
    assert cfg["seeds"]["all_seeds"] == [42, 137, 2026]
    assert cfg["seeds"]["new_seeds"] == [137, 2026]
    assert cfg["conditions"]["all_conditions"] == ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
    assert cfg["mlm_training"]["max_updates"] == 500
    assert cfg["mlm_training"]["warmup_ratio"] == pytest.approx(0.10)
    assert cfg["mlm_training"]["lr"] == pytest.approx(5e-5)
    assert cfg["downstream"]["pos_weight"] == pytest.approx(10.0)
    assert cfg["downstream"]["finetuned"]["lr_head"] == pytest.approx(1e-3)
    assert cfg["downstream"]["finetuned"]["early_stopping_patience"] == 2
    assert "held_out_eval" not in json.dumps(cfg["inputs"])

    for cond, rel in cfg["seed42_reuse"]["mlm"].items():
        assert (REPO_ROOT / rel / "mlm_checkpoint_meta.json").exists(), f"Missing {cond} MLM seed42"
    for grp, mapping in cfg["seed42_reuse"]["downstream"].items():
        for cond, entry in mapping.items():
            assert (REPO_ROOT / entry["checkpoint_dir"] / "model_state.pt").exists(), f"Missing {grp}/{cond}"
            assert (REPO_ROOT / entry["predictions_path"]).exists(), f"Missing preds {grp}/{cond}"


def test_stage9b_multiseed_masking_audit_parity() -> None:
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    wins, docs_by_id, graphs_by_wid = _make_synthetic_corpus(n=8, seq_len=32)
    res = run_stage9b_masking_audit(
        train_windows=wins,
        docs_by_id=docs_by_id,
        graphs_by_wid=graphs_by_wid,
        tokenizer=tokenizer,
        seeds=(42, 137, 2026),
        methods=("M1", "M2", "M3", "M4", "M5", "M6"),
        max_updates=2,
        microbatch_size=4,
        grad_accum_steps=1,
    )
    assert len(res["rows"]) == 18
    for s in (42, 137, 2026):
        p = res["parity_by_seed"][s]
        assert p["exposure_order_match_m1_m6"]
        assert p["event_quota_match_m2_m6"]
        assert p["non_event_match_m2_m6"]
        assert p["all_zero_violations"]


@pytest.mark.parametrize("method", ["M3", "M5"])
def test_stage9b_mlm_500_atomic_resume_equivalence(tmp_path: Path, method: str) -> None:
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    tiny_base = tmp_path / "tiny_base"
    rcfg = RobertaConfig(
        vocab_size=int(tokenizer.vocab_size),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        pad_token_id=int(tokenizer.pad_token_id),
        bos_token_id=int(tokenizer.bos_token_id),
        eos_token_id=int(tokenizer.eos_token_id),
    )
    RobertaForMaskedLM(rcfg).save_pretrained(tiny_base)
    tokenizer.save_pretrained(tiny_base)

    wins, _, graphs_by_wid = _make_synthetic_corpus(n=8, seq_len=32)
    cfg = MLMTrainConfig(
        method=method,
        base_checkpoint=str(tiny_base),
        seed=137,
        max_length=32,
        microbatch_size=2,
        grad_accum_steps=1,
        eval_batch_size=4,
        max_updates=4,
        eval_interval=2,
        log_interval=2,
        fp16=False,
        lr=1e-4,
        warmup_ratio=0.25,
    )
    full_dir = tmp_path / "full"
    res_full = train_stage9b_mlm_500(
        cfg=cfg,
        train_windows=wins,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=torch.device("cpu"),
        checkpoint_dir=full_dir,
        graphs_by_wid=graphs_by_wid,
        resume_checkpoint_interval=2,
    )
    res_dir = tmp_path / "split"
    train_stage9b_mlm_500(
        cfg=cfg,
        train_windows=wins,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=torch.device("cpu"),
        checkpoint_dir=res_dir,
        graphs_by_wid=graphs_by_wid,
        resume_checkpoint_interval=2,
        stop_at_update=2,
    )
    res_split = train_stage9b_mlm_500(
        cfg=cfg,
        train_windows=wins,
        tokenizer=tokenizer,
        fixed_eval_records=[],
        device=torch.device("cpu"),
        checkpoint_dir=res_dir,
        graphs_by_wid=graphs_by_wid,
        resume_checkpoint_interval=2,
    )
    m_full = AutoModelForMaskedLM.from_pretrained(str(full_dir))
    m_split = AutoModelForMaskedLM.from_pretrained(str(res_dir))
    assert compute_state_dict_sha256(m_full) == compute_state_dict_sha256(m_split)
    assert res_full["training_audit"]["exposure_order_chain"] == res_split["training_audit"]["exposure_order_chain"]
    assert res_full["training_audit"]["event_quota_chain"] == res_split["training_audit"]["event_quota_chain"]
    assert res_full["training_audit"]["non_event_chain"] == res_split["training_audit"]["non_event_chain"]


def test_seed_averaged_bootstrap_and_aggregation() -> None:
    gold = [
        GoldEventPair(f"doc{i}", "e0", "e1", ("CAUSE",), True, "reachable", 1, True, 0, 4, 1, 1, False)
        for i in range(6)
    ]
    preds_a = {}
    preds_b = {}
    thrs = {}
    for s in (42, 137, 2026):
        pa, pb = [], []
        for i in range(6):
            pa.append(MentionPairPrediction(f"doc{i}", "e0", "e1", -1.5, 1))
            pa.append(MentionPairPrediction(f"doc{i}", "e1", "e0", 1.5, 0))
            pb.append(MentionPairPrediction(f"doc{i}", "e0", "e1", 2.0, 1))
            pb.append(MentionPairPrediction(f"doc{i}", "e1", "e0", -2.0, 0))
        preds_a[s] = pa
        preds_b[s] = pb
        thrs[s] = 0.5
    res = paired_bootstrap_seed_averaged_f1_and_ap(
        preds_a, preds_b, gold, thrs, thrs, num_resamples=200, seed=42
    )
    assert res["obs_f1_diff_pp"] > 50.0
    assert res["obs_ap_diff_pp"] > 40.0
    assert res["f1_ci_low_pp"] <= res["obs_f1_diff_pp"] <= res["f1_ci_high_pp"]

    fake_rows = []
    for s, f1_m3, f1_m2 in [(42, 0.37, 0.36), (137, 0.35, 0.36), (2026, 0.38, 0.37)]:
        for cond, f1v in [("M2", f1_m2), ("M3", f1_m3)]:
            fake_rows.append(
                {
                    "mode": "finetuned",
                    "readout_tag": "relational_h128",
                    "condition": cond,
                    "seed": s,
                    "best_epoch": 6,
                    "threshold": 0.75,
                    "e2e_f1": f1v,
                    "e2e_ap": f1v - 0.06,
                    "e2e_precision": 0.31,
                    "e2e_recall": 0.45,
                    "e2e_f1_thr05": 0.31,
                    "cand_f1": f1v,
                    "cand_ap": f1v - 0.06,
                    "participant_matched_ap": 0.55,
                    "dir_rank_acc": 0.94,
                    "cause_recall": 0.68,
                    "precond_recall": 0.41,
                    "within_sent_recall": 0.60,
                    "cross_sent_recall": 0.39,
                }
            )
    agg = aggregate_downstream_across_seeds(fake_rows)
    assert len(agg) == 2
    paired = compute_paired_seed_differences(fake_rows, [["M3", "M2"]], seeds=(42, 137, 2026))
    assert len(paired) == 1
    assert paired[0]["f1_seeds_favoring_b"] == 2
    assert paired[0]["f1_mean_diff_pp"] == pytest.approx((1.0 - 1.0 + 1.0) / 3.0, abs=1e-3)


def test_stage9b_plotting_smoke(tmp_path: Path) -> None:
    ds_rows, agg_rows, mlm_rows, paired_rows, boot_rows = [], [], [], [], []
    for cond in ("M0", "M1", "M2", "M3", "M4", "M5", "M6"):
        if cond == "M0":
            mlm_rows.append({"condition": "M0", "seed": 0, "true_causal_acc": 0.52})
        for s in (42, 137, 2026):
            if cond != "M0":
                mlm_rows.append({"condition": cond, "seed": s, "true_causal_acc": 0.60})
            for rtag in ("relational_h128", "concat_h256"):
                for mode in ("frozen", "finetuned"):
                    ds_rows.append(
                        {
                            "mode": mode,
                            "readout_tag": rtag,
                            "condition": cond,
                            "seed": s,
                            "best_epoch": 7,
                            "threshold": 0.75,
                            "e2e_f1": 0.37,
                            "e2e_ap": 0.30,
                            "e2e_precision": 0.32,
                            "e2e_recall": 0.44,
                            "e2e_f1_thr05": 0.31,
                            "cand_f1": 0.37,
                            "cand_ap": 0.30,
                            "participant_matched_ap": 0.55,
                            "dir_rank_acc": 0.94,
                            "cause_recall": 0.68,
                            "precond_recall": 0.40,
                            "within_sent_recall": 0.60,
                            "cross_sent_recall": 0.39,
                        }
                    )
    agg_rows = aggregate_downstream_across_seeds(ds_rows)
    comps = [["M3", "M2"], ["M3", "M4"], ["M5", "M6"], ["M5", "M2"], ["M5", "M3"], ["M1", "M0"], ["M2", "M1"], ["M6", "M3"]]
    paired_rows = compute_paired_seed_differences(ds_rows, comps)
    for c_b, c_a in comps:
        boot_rows.append(
            {
                "mode": "finetuned",
                "readout_tag": "relational_h128",
                "comparison": f"{c_b} - {c_a}",
                "seed": "seed_avg",
                "obs_f1_diff_pp": 0.0,
                "f1_ci_low_pp": -0.3,
                "f1_ci_high_pp": 0.3,
                "obs_ap_diff_pp": 0.0,
                "ap_ci_low_pp": -0.3,
                "ap_ci_high_pp": 0.3,
            }
        )
    pv_res = [
        {"condition": c, "seed": s, "stratum": st, "partner_sensitivity_ce": 0.01}
        for c in ("M5", "M6") for s in (42, 137, 2026) for st in ("all_paired", "proximity_matched_common_support")
    ]
    pv_c = [
        {"stratum": st, "seed": sl, "m5_minus_m6_sensitivity_ce": 0.001, "ci_low": -0.01, "ci_high": 0.01}
        for st in ("all_paired", "proximity_matched_common_support") for sl in ("42", "137", "2026", "seed_avg")
    ]

    outs = [
        plot_fig1_downstream_f1_ap_multiseed(ds_rows, agg_rows, tmp_path),
        plot_fig2_paired_effects_multiseed(paired_rows, boot_rows, tmp_path),
        plot_fig3_frozen_vs_finetuned_multiseed(ds_rows, agg_rows, tmp_path),
        plot_fig4_relational_vs_concat_multiseed(ds_rows, agg_rows, tmp_path),
        plot_fig5_mlm_accuracy_vs_downstream(mlm_rows, ds_rows, tmp_path),
        plot_fig6_pm_edge_and_directionality(ds_rows, agg_rows, tmp_path),
        plot_fig7_partner_visibility_multiseed(pv_res, pv_c, tmp_path),
    ]
    for o in outs:
        assert Path(o["png"]).exists() and Path(o["png"]).stat().st_size > 1000
        assert Path(o["pdf"]).exists() and Path(o["pdf"]).stat().st_size > 1000
