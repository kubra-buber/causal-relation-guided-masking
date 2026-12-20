"""Unit and integration tests for Stage 10 locked held-out evaluation pipeline.

Strictly never reads held_out_eval content or gold labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
import torch
from transformers import AutoConfig, AutoModelForMaskedLM

from src.dataset import Event, EventMention, ParsedDocument
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    GoldEventPair,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import predict_on_dataset
from src.evaluation import (
    EventPairPrediction,
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    evaluate_event_level_predictions,
    sigmoid,
)
from src.stage6_analysis import paired_bootstrap_f1_and_ap
from src.stage9b_analysis import paired_bootstrap_seed_averaged_f1_and_ap
from src.stage10_evaluation import (
    compute_all_paired_bootstraps_fast,
    compute_shared_errors_and_examples,
    evaluate_locked_event_predictions,
    holm_bonferroni_adjust,
    load_event_predictions_gz,
    load_locked_checkpoint_registry,
    load_locked_stage10_checkpoint,
    resolve_encoder_checkpoint_path,
    run_locked_heldout_inference,
    save_event_predictions_gz,
    sha256_file,
)
from src.stage10_plotting import generate_all_stage10_figures

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_docs_and_gold() -> Tuple[List[ParsedDocument], List[GoldEventPair]]:
    docs: List[ParsedDocument] = []
    golds: List[GoldEventPair] = []
    for di in range(12):
        did = f"doc_{di:02d}"
        # 4 events per doc: E0 -> E1 (CAUSE, intra-sent), E1 -> E2 (PRECONDITION, cross-sent), E3 non-causal
        m0 = EventMention(did, "E0", "M0", "Attack", 1, 0, "strike", (1, 2), (1, 2), True, "source", True, False)
        m1 = EventMention(did, "E1", "M1", "Damage", 2, 0, "damage", (5, 6), (5, 6), True, "both", True, True)
        m2 = EventMention(did, "E2", "M2", "Evacuate", 3, 1, "evacuated", (3, 4), (25, 26), True, "target", False, True)
        m3 = EventMention(did, "E3", "M3", "Report", 4, 2, "reported", (1, 2), (90, 91), False, "neither", False, False)
        events = {
            "E0": Event(did, "E0", "Attack", 1, [m0], True, "source", True, False),
            "E1": Event(did, "E1", "Damage", 2, [m1], True, "both", True, True),
            "E2": Event(did, "E2", "Evacuate", 3, [m2], True, "target", False, True),
            "E3": Event(did, "E3", "Report", 4, [m3], False, "neither", False, False),
        }
        sents_tok = [
            ["The", "strike", "caused", "heavy", "city", "damage", "."],
            ["Residents", "were", "quickly", "evacuated", "nearby", "."],
            ["Officials", "reported", "updates", "."],
        ]
        sents_txt = [" ".join(s) for s in sents_tok]
        flat = [w for s in sents_tok for w in s]
        all_mentions = [m0, m1, m2, m3]
        if di == 0:
            m4 = EventMention(did, "E4", "M4", "Collapse", 5, 2, "collapsed", (2, 3), (95, 96), True, "target", True, False)
            events["E4"] = Event(did, "E4", "Collapse", 5, [m4], True, "target", True, False)
            all_mentions.append(m4)
        docs.append(
            ParsedDocument(
                doc_id=did,
                title=f"Doc {di}",
                split="synthetic",
                sentences_tokens=sents_tok,
                sentences_text=sents_txt,
                flat_words=flat,
                sentence_word_offsets=[(0, 7), (7, 13), (13, 17)],
                events=events,
                mentions=all_mentions,
                causal_relations=[],
            )
        )
        golds.append(
            GoldEventPair(
                doc_id=did,
                src_event_id="E0",
                tgt_event_id="E1",
                relation_types=("CAUSE",),
                is_reachable=True,
                unreachable_reason="reachable",
                num_candidate_mention_pairs=1,
                is_within_sentence=True,
                min_sentence_distance=0,
                min_subword_distance=3,
                src_num_mentions=1,
                tgt_num_mentions=1,
                is_multi_mention_pair=False,
            )
        )
        golds.append(
            GoldEventPair(
                doc_id=did,
                src_event_id="E1",
                tgt_event_id="E2",
                relation_types=("PRECONDITION",),
                is_reachable=True,
                unreachable_reason="reachable",
                num_candidate_mention_pairs=1,
                is_within_sentence=False,
                min_sentence_distance=1,
                min_subword_distance=20,
                src_num_mentions=1,
                tgt_num_mentions=1,
                is_multi_mention_pair=False,
            )
        )
        if di == 0:
            golds.append(
                GoldEventPair(
                    doc_id=did,
                    src_event_id="E2",
                    tgt_event_id="E4",
                    relation_types=("CAUSE",),
                    is_reachable=False,
                    unreachable_reason="cross_window_split",
                    num_candidate_mention_pairs=0,
                    is_within_sentence=False,
                    min_sentence_distance=1,
                    min_subword_distance=70,
                    src_num_mentions=1,
                    tgt_num_mentions=1,
                    is_multi_mention_pair=False,
                )
            )
    return docs, golds


def _make_synthetic_mention_preds(
    docs: List[ParsedDocument], golds: List[GoldEventPair], seed: int, shift: float = 0.0
) -> List[MentionPairPrediction]:
    rng = np.random.default_rng(seed)
    gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in golds}
    preds: List[MentionPairPrediction] = []
    for doc in docs:
        eids = ["E0", "E1", "E2", "E3"]
        for s in eids:
            for t in eids:
                if s == t:
                    continue
                is_pos = (doc.doc_id, s, t) in gold_keys
                base = 1.6 + shift if is_pos else -1.5 + 0.1 * shift
                lg = float(base + rng.normal(0.0, 0.9))
                preds.append(
                    MentionPairPrediction(
                        doc_id=doc.doc_id,
                        src_event_id=s,
                        tgt_event_id=t,
                        logit=lg,
                        pair_id=f"{doc.doc_id}_{s}_{t}",
                        gold_label=1 if is_pos else 0,
                    )
                )
    return preds


def test_split_integrity_disjointness() -> None:
    manifest = json.loads((REPO_ROOT / "data/splits/split_manifest.json").read_text(encoding="utf-8"))
    splits = manifest["splits"]
    s_tr = set(splits["train"])
    s_dv = set(splits["internal_dev"])
    s_ho = set(splits["held_out_eval"])
    assert len(s_tr) == 2622 and len(s_tr) == len(splits["train"])
    assert len(s_dv) == 291 and len(s_dv) == len(splits["internal_dev"])
    assert len(s_ho) == 710 and len(s_ho) == len(splits["held_out_eval"])
    assert len(s_tr & s_dv) == 0
    assert len(s_tr & s_ho) == 0
    assert len(s_dv & s_ho) == 0


def test_locked_registry_completeness_and_threshold_match() -> None:
    entries, mlm_man = load_locked_checkpoint_registry(
        repo_root=REPO_ROOT,
        stage9b_downstream_csv=REPO_ROOT / "reports/stage9b/downstream_results.csv",
        stage9b_manifest_json=REPO_ROOT / "reports/stage9b/checkpoint_manifest.json",
    )
    assert len(entries) == 84
    assert len(mlm_man) == 18
    keys = [e["run_key"] for e in entries]
    assert len(set(keys)) == 84
    # Spot-check exact float threshold agreement on checkpoints with non-0.05 rounded thresholds
    for e in entries:
        cfg = json.loads((REPO_ROOT / str(e["checkpoint_dir"]) / "model_config.json").read_text(encoding="utf-8"))
        assert abs(float(cfg["extra_metadata"]["best_threshold"]) - float(e["threshold"])) < 1e-12
        assert int(cfg["extra_metadata"]["best_epoch"]) == int(e["best_epoch"])


def test_resolve_encoder_checkpoint_path_remaps_remote_staging(tmp_path: Path) -> None:
    fake_enc = tmp_path / "checkpoints/stage9b/mlm/M5/seed137"
    fake_enc.mkdir(parents=True)
    remapped = resolve_encoder_checkpoint_path(
        "/dev/shm/cmpe586_kubra/checkpoints/stage9b/mlm/M5/seed137",
        repo_root=tmp_path,
        remote_staging_prefixes=["/dev/shm/cmpe586_kubra/"],
    )
    assert Path(remapped) == fake_enc.resolve()
    assert resolve_encoder_checkpoint_path("distilroberta-base", repo_root=tmp_path) == "distilroberta-base"


def test_locked_checkpoint_loader_hash_tamper_and_determinism(tmp_path: Path) -> None:
    # Build tiny local roberta encoder so test runs offline & fast on CPU
    enc_dir = tmp_path / "checkpoints/stage9b/mlm/M2/seed137"
    enc_dir.mkdir(parents=True)
    tiny_cfg = AutoConfig.for_model(
        "roberta",
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    tiny_mlm = AutoModelForMaskedLM.from_config(tiny_cfg)
    tiny_mlm.save_pretrained(enc_dir)

    ckpt_dir = tmp_path / "ckpt_frozen"
    model = EventCausalityClassifier(
        encoder_checkpoint=str(enc_dir),
        mlp_hidden_size=16,
        mlp_dropout=0.1,
        freeze_encoder=True,
        pretrained=True,
        pair_representation="relational",
    )
    # Simulate remote staging path in saved model_config.json
    model.model_config.encoder_checkpoint = "/dev/shm/cmpe586_kubra/checkpoints/stage9b/mlm/M2/seed137"
    model.save_checkpoint(ckpt_dir, extra_metadata={"best_epoch": 5, "best_threshold": 0.722233})

    st_sha = sha256_file(ckpt_dir / "model_state.pt")
    cfg_before = (ckpt_dir / "model_config.json").read_text(encoding="utf-8")

    # Wrong SHA must fail
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_locked_stage10_checkpoint(
            ckpt_dir, repo_root=tmp_path, expected_checkpoint_sha256="0" * 64
        )

    # Valid load remaps path in memory without modifying files on disk (including encoder SHA check)
    from src.mlm_trainer import compute_state_dict_sha256

    enc_sha = compute_state_dict_sha256(tiny_mlm.roberta)
    reloaded, extra, info = load_locked_stage10_checkpoint(
        ckpt_dir,
        repo_root=tmp_path,
        expected_checkpoint_sha256=st_sha,
        expected_encoder_sha256=enc_sha,
    )
    assert info["remapped"] is True
    assert Path(str(info["resolved_encoder_checkpoint"])) == enc_dir.resolve()
    assert abs(float(extra["best_threshold"]) - 0.722233) < 1e-12
    assert (ckpt_dir / "model_config.json").read_text(encoding="utf-8") == cfg_before

    # Deterministic inference repeatability check
    item = {
        "window_id": "w0",
        "doc_id": "d0",
        "input_ids": [0, 5, 6, 7, 8, 9, 2],
        "attention_mask": [1] * 7,
        "mention_spans": [[1, 2], [4, 5]],
        "mention_ids": ["m0", "m1"],
        "mention_event_ids": ["E0", "E1"],
        "pair_ids": ["p0", "p1"],
        "pair_src_idx": [0, 1],
        "pair_tgt_idx": [1, 0],
        "pair_src_event_ids": ["E0", "E1"],
        "pair_tgt_event_ids": ["E1", "E0"],
        "pair_labels": [1, 0],
    }
    ds = DownstreamCausalityDataset([item], include_labels=True)
    p1, _ = predict_on_dataset(reloaded, ds, pad_token_id=1, device=torch.device("cpu"), batch_size=2, fp16=False)
    p2, _ = predict_on_dataset(reloaded, ds, pad_token_id=1, device=torch.device("cpu"), batch_size=2, fp16=False)
    assert [x.logit for x in p1] == [x.logit for x in p2]


def test_locked_metrics_and_gz_roundtrip(tmp_path: Path) -> None:
    docs, golds = _make_synthetic_docs_and_gold()
    mpreds = _make_synthetic_mention_preds(docs, golds, seed=11)
    agg = aggregate_mention_predictions_to_event_pairs(mpreds, aggregation="mean_logit")
    gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in golds}

    # Save & reload compressed event predictions
    gz_path = tmp_path / "preds.jsonl.gz"
    save_event_predictions_gz(agg, gold_keys, threshold=0.63, out_path=gz_path)
    agg_reloaded = load_event_predictions_gz(gz_path)
    assert sorted(agg_reloaded.keys()) == sorted(agg.keys())
    for k in agg:
        assert abs(agg_reloaded[k].aggregated_logit - agg[k].aggregated_logit) < 1e-12

    # Compare evaluate_locked_event_predictions against src.evaluation.evaluate_event_level_predictions
    thr = 0.63
    ref = evaluate_event_level_predictions(mpreds, golds, threshold=thr, aggregation="mean_logit")
    got = evaluate_locked_event_predictions(agg_reloaded, golds, docs, threshold=thr)

    assert abs(got["e2e_f1"] - ref["end_to_end"]["f1"]) < 1e-12
    assert abs(got["e2e_ap"] - ref["end_to_end"]["pr_auc_ap"]) < 1e-12
    assert abs(got["cand_f1"] - ref["candidate_restricted"]["f1"]) < 1e-12
    assert abs(got["cand_ap"] - ref["candidate_restricted"]["pr_auc_ap"]) < 1e-12
    assert got["unreachable_fn"] == 1
    assert got["e2e_f1"] < got["cand_f1"]  # Unreachable FN lowers E2E vs candidate-restricted
    assert got["threshold"] == thr


def test_holm_bonferroni_and_fast_bootstrap_exact_equivalence() -> None:
    # Exact hand-checked Holm-Bonferroni
    adj = holm_bonferroni_adjust([0.04, 0.01, 0.20, 0.03])
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> max 0.09), 0.20 (*1=0.20)
    assert np.allclose(adj, [0.09, 0.04, 0.20, 0.09], atol=1e-12)

    docs, golds = _make_synthetic_docs_and_gold()
    seeds = [42, 137, 2026]
    mpreds_by_cs: Dict[Tuple[str, int], List[MentionPairPrediction]] = {}
    agg_by_key: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]] = {}
    thrs_by_key: Dict[str, float] = {}

    for ci, cond in enumerate(["M2", "M3", "M4", "M5", "M6"]):
        for s in seeds:
            mp = _make_synthetic_mention_preds(docs, golds, seed=s + 100 * ci, shift=0.15 * ci)
            mpreds_by_cs[(cond, s)] = mp
            rk = f"finetuned_relational_h128_{cond}_s{s}"
            agg_by_key[rk] = aggregate_mention_predictions_to_event_pairs(mp, aggregation="mean_logit")
            thrs_by_key[rk] = 0.55 + 0.02 * ci

    fast_rows = compute_all_paired_bootstraps_fast(
        agg_by_key=agg_by_key,
        thresholds_by_key=thrs_by_key,
        gold_event_pairs=golds,
        modes=["finetuned"],
        readouts=["relational_h128"],
        seeds=seeds,
        primary_comparisons=[["M3", "M2"], ["M3", "M4"], ["M5", "M2"], ["M5", "M6"]],
        secondary_comparisons=[["M5", "M3"]],
        num_resamples=300,
        confidence_level=0.95,
        bootstrap_seed=42,
        num_workers=1,
    )
    fast_map = {(r["comparison"], str(r["seed"])): r for r in fast_rows}

    # Check exact agreement with Stage 6 single-seed paired_bootstrap_f1_and_ap
    ref_s42 = paired_bootstrap_f1_and_ap(
        preds_model_a=mpreds_by_cs[("M2", 42)],
        preds_model_b=mpreds_by_cs[("M3", 42)],
        gold_event_pairs=golds,
        threshold_a=thrs_by_key["finetuned_relational_h128_M2_s42"],
        threshold_b=thrs_by_key["finetuned_relational_h128_M3_s42"],
        num_resamples=300,
        seed=42,
    )
    got_s42 = fast_map[("M3 - M2", "42")]
    assert abs(got_s42["f1_diff_pp"] - ref_s42["f1_diff_pp"]) < 1e-3
    assert abs(got_s42["f1_ci_low_pp"] - ref_s42["f1_ci_low_pp"]) < 1e-3
    assert abs(got_s42["f1_ci_high_pp"] - ref_s42["f1_ci_high_pp"]) < 1e-3
    assert abs(got_s42["ap_diff_pp"] - ref_s42["ap_diff_pp"]) < 1e-3
    assert abs(got_s42["ap_ci_low_pp"] - ref_s42["ap_ci_low_pp"]) < 1e-3
    assert abs(got_s42["ap_ci_high_pp"] - ref_s42["ap_ci_high_pp"]) < 1e-3

    # Check exact agreement with Stage 9B paired_bootstrap_seed_averaged_f1_and_ap
    ref_avg = paired_bootstrap_seed_averaged_f1_and_ap(
        preds_a_by_seed={s: mpreds_by_cs[("M6", s)] for s in seeds},
        preds_b_by_seed={s: mpreds_by_cs[("M5", s)] for s in seeds},
        gold_event_pairs=golds,
        thr_a_by_seed={s: thrs_by_key[f"finetuned_relational_h128_M6_s{s}"] for s in seeds},
        thr_b_by_seed={s: thrs_by_key[f"finetuned_relational_h128_M5_s{s}"] for s in seeds},
        num_resamples=300,
        seed=42,
    )
    got_avg = fast_map[("M5 - M6", "seed_avg")]
    assert abs(got_avg["f1_diff_pp"] - ref_avg["obs_f1_diff_pp"]) < 1e-3
    assert abs(got_avg["f1_ci_low_pp"] - ref_avg["f1_ci_low_pp"]) < 1e-3
    assert abs(got_avg["f1_ci_high_pp"] - ref_avg["f1_ci_high_pp"]) < 1e-3
    assert abs(got_avg["ap_diff_pp"] - ref_avg["obs_ap_diff_pp"]) < 1e-3
    assert abs(got_avg["ap_ci_low_pp"] - ref_avg["ap_ci_low_pp"]) < 1e-3
    assert abs(got_avg["ap_ci_high_pp"] - ref_avg["ap_ci_high_pp"]) < 1e-3

    # Primary family has Holm p-values; secondary does not
    assert got_avg["f1_p_holm"] is not None
    assert got_avg["f1_p_holm"] >= got_avg["f1_p_value"]
    assert fast_map[("M5 - M3", "seed_avg")]["f1_p_holm"] is None

    # Shared errors and qualitative example extractor works cleanly on ParsedDocument
    err_ex = compute_shared_errors_and_examples(
        agg_by_key=agg_by_key,
        thresholds_by_key=thrs_by_key,
        gold_event_pairs=golds,
        parsed_docs=docs,
        mode="finetuned",
        readout_tag="relational_h128",
        conditions=["M2", "M3", "M4", "M5", "M6"],
        seeds=seeds,
        max_per_category=2,
    )
    assert err_ex["total_gold"] == len(golds)
    assert err_ex["unreachable_gold"] == 1
    assert isinstance(err_ex["examples"], list)


def test_held_out_safety_guard() -> None:
    with pytest.raises(PermissionError, match="allow_held_out=True"):
        run_locked_heldout_inference({}, REPO_ROOT, device=torch.device("cpu"), allow_held_out=False)


def test_stage10_plotting_smoke(tmp_path: Path) -> None:
    conds = ["M0", "M1", "M2", "M3", "M4", "M5", "M6"]
    ds_rows, agg_rows, strat_rows, dev_vs_ho = [], [], [], []
    for mode in ("finetuned", "frozen"):
        for rtag in ("relational_h128", "concat_h256"):
            for i, c in enumerate(conds):
                base_f1 = 0.36 if mode == "finetuned" else 0.33
                base_ap = 0.30 if mode == "finetuned" else 0.26
                for s in (42, 137, 2026):
                    ds_rows.append(
                        {
                            "mode": mode,
                            "readout_tag": rtag,
                            "condition": c,
                            "seed": s,
                            "e2e_f1": base_f1 + 0.001 * i,
                            "e2e_ap": base_ap + 0.001 * i,
                        }
                    )
                agg_rows.append(
                    {
                        "mode": mode,
                        "readout_tag": rtag,
                        "condition": c,
                        "e2e_f1_mean_pct": (base_f1 + 0.001 * i) * 100.0,
                        "e2e_f1_std_pp": 0.25,
                        "e2e_ap_mean_pct": (base_ap + 0.001 * i) * 100.0,
                        "e2e_ap_std_pp": 0.30,
                        "participant_matched_ap_mean_pct": 54.0 + 0.1 * i,
                        "participant_matched_ap_std_pp": 0.4,
                        "dir_rank_acc_mean_pct": 94.0,
                        "dir_rank_acc_std_pp": 0.2,
                    }
                )
                if mode == "finetuned" and rtag == "relational_h128":
                    dev_vs_ho.append(
                        {
                            "row_type": "condition",
                            "mode": mode,
                            "readout_tag": rtag,
                            "label": c,
                            "dev_f1_mean": 37.0,
                            "dev_f1_std": 0.2,
                            "heldout_f1_mean": 36.5,
                            "heldout_f1_std": 0.2,
                            "dev_ap_mean": 30.5,
                            "dev_ap_std": 0.3,
                            "heldout_ap_mean": 30.0,
                            "heldout_ap_std": 0.3,
                        }
                    )
                    for sk in (
                        "cause_recall",
                        "precond_recall",
                        "within_sent_recall",
                        "cross_sent_recall",
                        "dist_near_0_15_recall",
                        "dist_mid_16_60_recall",
                        "dist_far_61_plus_recall",
                        "group0_fpr",
                        "group1_fpr",
                        "group2_fpr",
                        "reverse_fpr",
                    ):
                        strat_rows.append(
                            {
                                "mode": mode,
                                "readout_tag": rtag,
                                "condition": c,
                                "stratum": sk,
                                "mean_pct": 40.0 if "recall" in sk else 2.0,
                                "std_pp": 0.5,
                            }
                        )

    comps = ["M3 - M2", "M3 - M4", "M5 - M2", "M5 - M6", "M5 - M3", "M1 - M0", "M2 - M1", "M2 - M0"]
    boot_rows, paired_rows = [], []
    for ci, comp in enumerate(comps):
        fam = "primary" if ci < 4 else "secondary"
        boot_rows.append(
            {
                "mode": "finetuned",
                "readout_tag": "relational_h128",
                "seed": "seed_avg",
                "family": fam,
                "comparison": comp,
                "f1_diff_pp": 0.05,
                "f1_ci_low_pp": -0.35,
                "f1_ci_high_pp": 0.45,
                "f1_p_value": 0.80,
                "f1_p_holm": 1.0 if fam == "primary" else None,
                "ap_diff_pp": 0.10,
                "ap_ci_low_pp": -0.30,
                "ap_ci_high_pp": 0.50,
                "ap_p_value": 0.65,
                "ap_p_holm": 1.0 if fam == "primary" else None,
            }
        )
        paired_rows.append(
            {
                "mode": "finetuned",
                "readout_tag": "relational_h128",
                "comparison": comp,
                "f1_diff_seed42_pp": 0.05,
                "f1_diff_seed137_pp": -0.05,
                "f1_diff_seed2026_pp": 0.15,
                "ap_diff_seed42_pp": 0.1,
                "ap_diff_seed137_pp": 0.0,
                "ap_diff_seed2026_pp": 0.2,
            }
        )
        dev_vs_ho.append(
            {
                "row_type": "contrast",
                "mode": "finetuned",
                "readout_tag": "relational_h128",
                "label": comp,
                "dev_f1_mean": 0.05,
                "heldout_f1_mean": 0.04,
                "dev_ap_mean": 0.10,
                "heldout_ap_mean": 0.08,
            }
        )

    mlm_rows = [{"condition": "M0", "seed": 0, "true_causal_acc": 0.52}]
    for i, c in enumerate(conds[1:]):
        for s in (42, 137, 2026):
            mlm_rows.append({"condition": c, "seed": s, "true_causal_acc": 0.57 + 0.005 * i})

    fig_man = generate_all_stage10_figures(
        ds_rows, agg_rows, paired_rows, boot_rows, strat_rows, dev_vs_ho, mlm_rows, tmp_path / "figs"
    )
    assert len(fig_man) == 7
    for name, paths in fig_man.items():
        assert Path(paths["png"]).exists() and Path(paths["png"]).stat().st_size > 1000
        assert Path(paths["pdf"]).exists() and Path(paths["pdf"]).stat().st_size > 1000
