"""Run complete Stage 6 single-seed (seed=42) downstream comparison across M0-M4 (Frozen + End-to-End).

Preserves Stage 1-5 artifacts unchanged, verifies Stage 4 M0 comparability & Stage 5 checkpoint
provenance, enforces identical MLP head initialization and data order across M0-M4, runs
Experiment A (Frozen probes) and Experiment B (End-to-End fine-tuning) for M1-M4, verifies
checkpoint reload fidelity, saves fairness_audit.json & raw_run_records.json, and triggers
scripts/analyze_stage6.py.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_stage6 import run_stage6_analysis
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    DownstreamTrainConfig,
    LengthGroupedBatchSampler,
    build_frozen_mention_cache,
    load_predictions_jsonl,
    predict_from_mention_cache,
    predict_on_dataset,
    save_predictions_jsonl,
    set_all_seeds,
    train_end_to_end,
    train_frozen_probe_cached,
)
from src.mlm_trainer import compute_state_dict_sha256
from src.tokenization import load_distilroberta_tokenizer


def _hash_frozen_data_order(num_items: int, microbatch_size: int, seed: int, epochs: int) -> str:
    h = hashlib.sha256()
    for ep in range(1, epochs + 1):
        rng = random.Random(seed * 100003 + ep * 9973)
        order = list(range(num_items))
        rng.shuffle(order)
        h.update(f"ep={ep}:bs={microbatch_size}:{order}\n".encode("utf-8"))
    return h.hexdigest()


def _hash_e2e_data_order(seq_lengths: List[int], microbatch_size: int, seed: int, epochs: int) -> str:
    sampler = LengthGroupedBatchSampler(seq_lengths=seq_lengths, batch_size=microbatch_size, seed=seed)
    h = hashlib.sha256()
    for ep in range(1, epochs + 1):
        sampler.set_epoch(ep)
        batches = list(sampler)
        h.update(f"ep={ep}:bs={microbatch_size}:{batches}\n".encode("utf-8"))
    return h.hexdigest()


def _probe_initial_head_and_encoder_hashes(encoder_ckpt: str, seed: int, mlp_hidden: int, mlp_dropout: float) -> Dict[str, str]:
    """Verify exact initial MLP pair_head SHA-256 and loaded encoder weights SHA-256 (101 common tensors)."""
    set_all_seeds(seed)
    m = EventCausalityClassifier(
        encoder_checkpoint=encoder_ckpt,
        mlp_hidden_size=mlp_hidden,
        mlp_dropout=mlp_dropout,
        freeze_encoder=False,
        pretrained=True,
    )
    head_sha = compute_state_dict_sha256(m.pair_head)
    # Compute encoder SHA excluding unused pooler.dense.{weight,bias} to match Stage 5 roberta manifest
    h = hashlib.sha256()
    sd = m.encoder.state_dict()
    for name in sorted(sd.keys()):
        if name.startswith("pooler."):
            continue
        t = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    enc_sha = h.hexdigest()
    del m
    return {"init_pair_head_sha256": head_sha, "loaded_encoder_no_pooler_sha256": enc_sha}


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage 6 controlled single-seed M0-M4 downstream comparison.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage6.yaml")
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    s6_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    s4_cfg = yaml.safe_load((REPO_ROOT / s6_cfg["inputs"]["stage4_config"]).read_text(encoding="utf-8"))
    s4_summary = json.loads((REPO_ROOT / s6_cfg["inputs"]["stage4_summary_json"]).read_text(encoding="utf-8"))
    s5_manifest = json.loads((REPO_ROOT / s6_cfg["inputs"]["stage5_checkpoint_manifest"]).read_text(encoding="utf-8"))
    ds_manifest = json.loads((REPO_ROOT / s6_cfg["inputs"]["downstream_manifest"]).read_text(encoding="utf-8"))

    seed = int(s6_cfg["experiment"]["seed"])
    pos_weight = float(s6_cfg["experiment"]["pos_weight"])
    conds: List[str] = list(s6_cfg["conditions"]["order"])
    enc_map: Dict[str, str] = dict(s6_cfg["conditions"]["encoders"])

    report_dir = REPO_ROOT / s6_cfg["outputs"]["report_dir"]
    ckpt_root = REPO_ROOT / s6_cfg["outputs"]["checkpoints_dir"]
    preds_dir = report_dir / "mention_predictions"
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    pad_id = int(tokenizer.pad_token_id)

    ds_dir = REPO_ROOT / s6_cfg["inputs"]["downstream_dir"]
    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    train_ds = DownstreamCausalityDataset(train_items, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)

    # 1. Verify Stage 5 checkpoint provenance & exact initial MLP pair_head equality across M0-M4!
    print("[stage6] Step 1: Verifying Stage 5 encoder provenance & identical MLP initialization across M0-M4...")
    mlp_h = int(s4_cfg["model"]["mlp_hidden_size"])
    mlp_do = float(s4_cfg["model"]["mlp_dropout"])
    init_probes: Dict[str, Dict[str, str]] = {}
    provenance_checks: Dict[str, Dict] = {}

    for c in conds:
        enc_path = enc_map[c]
        probe = _probe_initial_head_and_encoder_hashes(enc_path, seed=seed, mlp_hidden=mlp_h, mlp_dropout=mlp_do)
        init_probes[c] = probe
        if c == "M0":
            expected_enc_sha = s5_manifest["starting_encoder_state_sha256"]
        else:
            expected_enc_sha = s5_manifest["checkpoints"][c]["transfer_verification"]["reloaded_encoder_state_sha256"]
        enc_match = bool(probe["loaded_encoder_no_pooler_sha256"] == expected_enc_sha)
        assert enc_match, f"Encoder SHA mismatch for {c}: got {probe['loaded_encoder_no_pooler_sha256']} != {expected_enc_sha}"
        provenance_checks[c] = {
            "encoder_checkpoint": enc_path,
            "expected_encoder_sha256": expected_enc_sha,
            "loaded_encoder_sha256": probe["loaded_encoder_no_pooler_sha256"],
            "encoder_sha256_match": enc_match,
            "init_pair_head_sha256": probe["init_pair_head_sha256"],
        }
    all_heads_identical = len({init_probes[c]["init_pair_head_sha256"] for c in conds}) == 1
    assert all_heads_identical, "Initial MLP pair_head weights differed across M0-M4!"
    print(
        f"[stage6] Provenance OK & initial pair_head IDENTICAL across M0-M4 "
        f"(sha256={init_probes['M0']['init_pair_head_sha256'][:16]})."
    )

    # 2. Verify Stage 4 M0 comparability (Section 10)
    current_ds_hashes = {
        sp: {fk: fv["sha256"] for fk, fv in ds_manifest["splits"][sp]["files"].items()}
        for sp in ("train", "internal_dev", "held_out_eval")
    }
    s4_ds_hashes_match = bool(s4_summary["dataset_manifest_sha256"] == current_ds_hashes)
    s4_frozen_cfg = s4_summary["frozen_m0"]["config"]
    s4_ft_cfg = s4_summary["finetuned_m0"]["config"]
    s4_config_match = (
        s4_frozen_cfg["seed"] == seed
        and s4_ft_cfg["seed"] == seed
        and float(s4_frozen_cfg["pos_weight"]) == pos_weight
        and float(s4_ft_cfg["pos_weight"]) == pos_weight
        and float(s4_ft_cfg["lr_encoder"]) == float(s4_cfg["finetuned_m0"]["lr_encoder"])
        and float(s4_ft_cfg["lr_head"]) == float(s4_cfg["finetuned_m0"]["lr_head"])
        and int(s4_ft_cfg["microbatch_size"]) == int(s4_cfg["finetuned_m0"]["microbatch_size"])
        and int(s4_ft_cfg["grad_accum_steps"]) == int(s4_cfg["finetuned_m0"]["grad_accum_steps"])
        and int(s4_ft_cfg["epochs"]) == int(s4_cfg["finetuned_m0"]["epochs"])
    )

    # Verify M0 finetuned checkpoint reload == saved Stage 4 predictions
    m0_ft_ckpt = REPO_ROOT / s6_cfg["inputs"]["stage4_m0_finetuned_ckpt"]
    m0_ft_preds_src = REPO_ROOT / s6_cfg["inputs"]["stage4_m0_finetuned_preds"]
    m0_ft_saved_preds = load_predictions_jsonl(m0_ft_preds_src)
    m0_ft_model, _ = EventCausalityClassifier.load_checkpoint(m0_ft_ckpt, device=device)
    m0_ft_rel_preds, m0_ft_rel_sec = predict_on_dataset(
        m0_ft_model, dev_ds, pad_token_id=pad_id, device=device, batch_size=8, fp16=True
    )
    m0_ft_reload_diff = max(abs(a.logit - b.logit) for a, b in zip(m0_ft_saved_preds, m0_ft_rel_preds))
    del m0_ft_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Verify M0 frozen checkpoint reload via cached mentions == saved Stage 4 frozen predictions
    m0_fr_ckpt = REPO_ROOT / s6_cfg["inputs"]["stage4_m0_frozen_ckpt"]
    m0_fr_preds_src = REPO_ROOT / s6_cfg["inputs"]["stage4_m0_frozen_preds"]
    m0_fr_saved_preds = load_predictions_jsonl(m0_fr_preds_src)
    m0_fr_model, _ = EventCausalityClassifier.load_checkpoint(m0_fr_ckpt, device=device)
    m0_dv_cache, _ = build_frozen_mention_cache(m0_fr_model, dev_ds, pad_id, device, batch_size=16, fp16=True)
    m0_fr_rel_preds, _ = predict_from_mention_cache(m0_fr_model, m0_dv_cache, device=device)
    m0_fr_reload_diff = max(abs(a.logit - b.logit) for a, b in zip(m0_fr_saved_preds, m0_fr_rel_preds))
    del m0_fr_model, m0_dv_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    can_reuse_m0 = bool(
        s6_cfg["experiment"].get("reuse_verified_stage4_m0", True)
        and s4_ds_hashes_match
        and s4_config_match
        and m0_ft_reload_diff < 1e-4
        and m0_fr_reload_diff < 1e-4
    )
    assert can_reuse_m0, (
        f"Stage 4 M0 reuse verification failed: ds={s4_ds_hashes_match}, cfg={s4_config_match}, "
        f"ft_diff={m0_ft_reload_diff}, fr_diff={m0_fr_reload_diff}"
    )
    print(
        f"[stage6] Verified Stage 4 M0 reuse: ds_hashes=OK, config=OK, "
        f"frozen_reload_diff={m0_fr_reload_diff:.2e}, finetuned_reload_diff={m0_ft_reload_diff:.2e}."
    )

    # Save reference manifest in checkpoints/stage6/M0/ without overwriting checkpoints/stage4/M0/
    m0_s6_dir = ckpt_root / "M0"
    m0_s6_dir.mkdir(parents=True, exist_ok=True)
    (m0_s6_dir / "stage4_reuse_manifest.json").write_text(
        json.dumps(
            {
                "reused_from_stage4": True,
                "frozen_checkpoint_dir": str(m0_fr_ckpt),
                "finetuned_checkpoint_dir": str(m0_ft_ckpt),
                "frozen_reload_max_abs_logit_diff": m0_fr_reload_diff,
                "finetuned_reload_max_abs_logit_diff": m0_ft_reload_diff,
                "init_pair_head_sha256": init_probes["M0"]["init_pair_head_sha256"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    seq_lengths = [len(item["input_ids"]) for item in train_ds.items]
    f_cfg = s4_cfg["frozen_m0"]
    e_cfg = s4_cfg["finetuned_m0"]
    frozen_data_order_sha = _hash_frozen_data_order(
        len(train_ds), int(f_cfg["batch_size"]), seed=seed, epochs=int(f_cfg["epochs"])
    )
    e2e_data_order_sha = _hash_e2e_data_order(
        seq_lengths, int(e_cfg["microbatch_size"]), seed=seed, epochs=int(e_cfg["epochs"])
    )

    runs_record: Dict[str, Dict[str, Dict]] = {"frozen": {}, "finetuned": {}}

    # Record verified Stage 4 M0 runs cleanly
    runs_record["frozen"]["M0"] = {
        "condition": "M0",
        "mode": "frozen",
        "reused_from_stage4": True,
        "encoder_checkpoint": enc_map["M0"],
        "checkpoint_dir": str(s6_cfg["inputs"]["stage4_m0_frozen_ckpt"]),
        "predictions_path": str(s6_cfg["inputs"]["stage4_m0_frozen_preds"]),
        "init_pair_head_sha256": init_probes["M0"]["init_pair_head_sha256"],
        "data_order_sha256": frozen_data_order_sha,
        "best_epoch": int(s4_summary["frozen_m0"]["best_epoch"]),
        "epochs_run": len(s4_summary["frozen_m0"]["history"]),
        "best_threshold": float(s4_summary["frozen_m0"]["best_threshold"]),
        "cache_seconds": round(
            float(s4_summary["frozen_mention_cache_verification"]["train_cache_seconds"])
            + float(s4_summary["frozen_mention_cache_verification"]["dev_cache_seconds"]),
            3,
        ),
        "total_train_seconds": float(s4_summary["frozen_m0"]["total_train_seconds"]),
        "total_including_cache_seconds": float(s4_summary["frozen_m0"]["total_including_cache_seconds"]),
        "online_vs_cached_max_abs_logit_diff": float(
            s4_summary["frozen_mention_cache_verification"]["online_vs_cached_max_abs_logit_diff"]
        ),
        "reload_max_abs_logit_diff": float(m0_fr_reload_diff),
        "history": s4_summary["frozen_m0"]["history"],
    }
    runs_record["finetuned"]["M0"] = {
        "condition": "M0",
        "mode": "finetuned",
        "reused_from_stage4": True,
        "encoder_checkpoint": enc_map["M0"],
        "checkpoint_dir": str(s6_cfg["inputs"]["stage4_m0_finetuned_ckpt"]),
        "predictions_path": str(s6_cfg["inputs"]["stage4_m0_finetuned_preds"]),
        "init_pair_head_sha256": init_probes["M0"]["init_pair_head_sha256"],
        "data_order_sha256": e2e_data_order_sha,
        "best_epoch": int(s4_summary["finetuned_m0"]["best_epoch"]),
        "epochs_run": len(s4_summary["finetuned_m0"]["history"]),
        "total_optimizer_steps": sum(h["optimizer_steps"] for h in s4_summary["finetuned_m0"]["history"]),
        "best_threshold": float(s4_summary["finetuned_m0"]["best_threshold"]),
        "total_train_seconds": float(s4_summary["finetuned_m0"]["total_train_seconds"]),
        "peak_allocated_mb": float(s4_summary["finetuned_m0"]["peak_allocated_mb"]),
        "peak_reserved_mb": float(s4_summary["finetuned_m0"]["peak_reserved_mb"]),
        "nonfinite_skips": int(s4_summary["finetuned_m0"]["nonfinite_skips"]),
        "reload_max_abs_logit_diff": float(m0_ft_reload_diff),
        "history": s4_summary["finetuned_m0"]["history"],
    }

    # =========================================================================
    # Experiment A — Frozen-Encoder Representation Probes (M1-M4, seed 42)
    # =========================================================================
    print("\n==================== EXPERIMENT A: FROZEN PROBES (M1-M4, seed=42) ====================")
    for c in ("M1", "M2", "M3", "M4"):
        enc_path = enc_map[c]
        print(f"\n[stage6:frozen:{c}] Extracting cached mentions from {enc_path}...")
        set_all_seeds(seed)
        enc_m = EventCausalityClassifier(
            encoder_checkpoint=enc_path,
            mlp_hidden_size=mlp_h,
            mlp_dropout=0.0,
            freeze_encoder=True,
            pretrained=True,
        ).to(device)
        tr_cache, tr_csec = build_frozen_mention_cache(enc_m, train_ds, pad_id, device, batch_size=16, fp16=True)
        dv_cache, dv_csec = build_frozen_mention_cache(enc_m, dev_ds, pad_id, device, batch_size=16, fp16=True)

        # Verify cache vs online equivalence on first 10 dev windows
        sub_dev_ds = DownstreamCausalityDataset(dev_items[:10], include_labels=True)
        on_p, _ = predict_on_dataset(enc_m, sub_dev_ds, pad_id, device, batch_size=4, fp16=True)
        ca_p, _ = predict_from_mention_cache(enc_m, dv_cache[:10], device, batch_size=10)
        cache_diff = max(abs(a.logit - b.logit) for a, b in zip(on_p, ca_p))
        assert cache_diff < 5e-3, f"Frozen cache mismatch for {c}: {cache_diff}"
        del enc_m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        tcfg_f = DownstreamTrainConfig(
            condition_name=f"{c}_frozen",
            encoder_checkpoint=enc_path,
            mode="frozen",
            seed=seed,
            mlp_hidden_size=mlp_h,
            mlp_dropout=mlp_do,
            pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
            microbatch_size=int(f_cfg["batch_size"]),
            lr_head=float(f_cfg["lr_head"]),
            weight_decay=float(f_cfg["weight_decay"]),
            warmup_ratio=float(f_cfg["warmup_ratio"]),
            max_grad_norm=float(f_cfg["max_grad_norm"]),
            pos_weight=pos_weight,
            epochs=int(f_cfg["epochs"]),
            early_stopping_patience=int(f_cfg["early_stopping_patience"]),
        )
        fr_ckpt_dir = ckpt_root / c / f"frozen_seed{seed}"
        f_res = train_frozen_probe_cached(
            tr_cache, dv_cache, dev_gold, tcfg_f, device, checkpoint_dir=fr_ckpt_dir
        )
        pred_rel_path = f"reports/stage6/mention_predictions/predictions_{c}_frozen_seed{seed}_dev.jsonl"
        save_predictions_jsonl(f_res["best_dev_predictions"], REPO_ROOT / pred_rel_path)

        # Verify reload via cached mentions
        f_res["model"] = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rel_m, _ = EventCausalityClassifier.load_checkpoint(fr_ckpt_dir, device=device)
        rel_p, _ = predict_from_mention_cache(rel_m, dv_cache, device=device)
        rel_diff = max(abs(a.logit - b.logit) for a, b in zip(f_res["best_dev_predictions"], rel_p))
        assert rel_diff < 1e-4, f"Frozen reload mismatch for {c}: {rel_diff}"
        del rel_m, tr_cache, dv_cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ev_t = f_res["best_eval_tuned"]["end_to_end"]
        print(
            f"[stage6:frozen:{c}] best_ep={f_res['best_epoch']}/{len(f_res['history'])} "
            f"thr={f_res['best_threshold']:.2f} | E2E F1={ev_t['f1']*100:.2f}% "
            f"(P={ev_t['precision']*100:.2f}%, R={ev_t['recall']*100:.2f}%) AP={ev_t['pr_auc_ap']*100:.2f}% | "
            f"cache={tr_csec+dv_csec:.1f}s train={f_res['total_train_seconds']:.1f}s reload_diff={rel_diff:.2e}"
        )

        runs_record["frozen"][c] = {
            "condition": c,
            "mode": "frozen",
            "reused_from_stage4": False,
            "encoder_checkpoint": enc_path,
            "checkpoint_dir": str(fr_ckpt_dir.relative_to(REPO_ROOT)),
            "predictions_path": pred_rel_path,
            "init_pair_head_sha256": init_probes[c]["init_pair_head_sha256"],
            "data_order_sha256": frozen_data_order_sha,
            "best_epoch": int(f_res["best_epoch"]),
            "epochs_run": len(f_res["history"]),
            "best_threshold": float(f_res["best_threshold"]),
            "cache_seconds": round(tr_csec + dv_csec, 3),
            "total_train_seconds": float(f_res["total_train_seconds"]),
            "total_including_cache_seconds": round(tr_csec + dv_csec + float(f_res["total_train_seconds"]), 3),
            "online_vs_cached_max_abs_logit_diff": float(cache_diff),
            "reload_max_abs_logit_diff": float(rel_diff),
            "history": f_res["history"],
        }

    # =========================================================================
    # Experiment B — End-to-End Downstream Fine-Tuning (M1-M4, seed 42)
    # =========================================================================
    print("\n==================== EXPERIMENT B: END-TO-END FINE-TUNING (M1-M4, seed=42) ====================")
    for c in ("M1", "M2", "M3", "M4"):
        enc_path = enc_map[c]
        print(f"\n[stage6:finetuned:{c}] Training independent end-to-end model from {enc_path}...")
        e2e_cfg = DownstreamTrainConfig(
            condition_name=f"{c}_finetuned",
            encoder_checkpoint=enc_path,
            mode="finetune",
            seed=seed,
            mlp_hidden_size=mlp_h,
            mlp_dropout=mlp_do,
            pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
            pair_head_grad_checkpoint=bool(s4_cfg["model"]["pair_head_grad_checkpoint"]),
            encoder_gradient_checkpointing=bool(e_cfg["gradient_checkpointing"]),
            microbatch_size=int(e_cfg["microbatch_size"]),
            grad_accum_steps=int(e_cfg["grad_accum_steps"]),
            eval_batch_size=int(e_cfg["eval_batch_size"]),
            use_length_grouped_batching=bool(e_cfg["use_length_grouped_batching"]),
            lr_encoder=float(e_cfg["lr_encoder"]),
            lr_head=float(e_cfg["lr_head"]),
            weight_decay=float(e_cfg["weight_decay"]),
            warmup_ratio=float(e_cfg["warmup_ratio"]),
            scheduler=str(e_cfg["scheduler"]),
            max_grad_norm=float(e_cfg["max_grad_norm"]),
            pos_weight=pos_weight,
            fp16=bool(e_cfg["fp16"]),
            epochs=int(e_cfg["epochs"]),
            early_stopping_patience=int(e_cfg["early_stopping_patience"]),
        )
        ft_ckpt_dir = ckpt_root / c / f"finetuned_seed{seed}"
        e2e_res = train_end_to_end(
            train_dataset=train_ds,
            dev_dataset=dev_ds,
            dev_gold_pairs=dev_gold,
            pad_token_id=pad_id,
            cfg=e2e_cfg,
            device=device,
            checkpoint_dir=ft_ckpt_dir,
        )
        pred_rel_path = f"reports/stage6/mention_predictions/predictions_{c}_finetuned_seed{seed}_dev.jsonl"
        save_predictions_jsonl(e2e_res["best_dev_predictions"], REPO_ROOT / pred_rel_path)

        # Verify exact reload equivalence
        e2e_res["model"] = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        rel_m, _ = EventCausalityClassifier.load_checkpoint(ft_ckpt_dir, device=device)
        rel_p, rel_sec = predict_on_dataset(
            rel_m, dev_ds, pad_token_id=pad_id, device=device, batch_size=e2e_cfg.eval_batch_size, fp16=e2e_cfg.fp16
        )
        rel_diff = max(abs(a.logit - b.logit) for a, b in zip(e2e_res["best_dev_predictions"], rel_p))
        assert rel_diff < 1e-3, f"Fine-tuned reload mismatch for {c}: {rel_diff}"
        del rel_m
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        ev_t = e2e_res["best_eval_tuned"]["end_to_end"]
        print(
            f"[stage6:finetuned:{c}] DONE best_ep={e2e_res['best_epoch']}/{len(e2e_res['history'])} "
            f"thr={e2e_res['best_threshold']:.2f} | E2E F1={ev_t['f1']*100:.2f}% "
            f"(P={ev_t['precision']*100:.2f}%, R={ev_t['recall']*100:.2f}%) AP={ev_t['pr_auc_ap']*100:.2f}% | "
            f"time={e2e_res['total_train_seconds']:.1f}s VRAM={e2e_res['peak_allocated_mb']:.0f}/{e2e_res['peak_reserved_mb']:.0f}MB "
            f"skips={e2e_res['nonfinite_skips']} reload_diff={rel_diff:.2e}"
        )

        runs_record["finetuned"][c] = {
            "condition": c,
            "mode": "finetuned",
            "reused_from_stage4": False,
            "encoder_checkpoint": enc_path,
            "checkpoint_dir": str(ft_ckpt_dir.relative_to(REPO_ROOT)),
            "predictions_path": pred_rel_path,
            "init_pair_head_sha256": init_probes[c]["init_pair_head_sha256"],
            "data_order_sha256": e2e_data_order_sha,
            "best_epoch": int(e2e_res["best_epoch"]),
            "epochs_run": len(e2e_res["history"]),
            "total_optimizer_steps": sum(h["optimizer_steps"] for h in e2e_res["history"]),
            "best_threshold": float(e2e_res["best_threshold"]),
            "total_train_seconds": float(e2e_res["total_train_seconds"]),
            "peak_allocated_mb": float(e2e_res["peak_allocated_mb"]),
            "peak_reserved_mb": float(e2e_res["peak_reserved_mb"]),
            "nonfinite_skips": int(e2e_res["nonfinite_skips"]),
            "reload_max_abs_logit_diff": float(rel_diff),
            "history": e2e_res["history"],
        }

    # 3. Save fairness_audit.json & raw_run_records.json
    fairness_audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dataset_hashes": current_ds_hashes,
        "held_out_eval_accessed": False,
        "stage4_m0_reused": True,
        "stage4_m0_dataset_hashes_match": s4_ds_hashes_match,
        "stage4_m0_config_match": s4_config_match,
        "all_encoder_provenance_sha256_verified": all(
            provenance_checks[c]["encoder_sha256_match"] for c in conds
        ),
        "all_initial_pair_head_sha256_identical": all_heads_identical,
        "shared_init_pair_head_sha256": init_probes["M0"]["init_pair_head_sha256"],
        "frozen_data_order_sha256": frozen_data_order_sha,
        "finetuned_data_order_sha256": e2e_data_order_sha,
        "all_zero_nonfinite_skips": all(
            runs_record["finetuned"][c]["nonfinite_skips"] == 0 for c in conds
        ),
        "all_reload_checks_passed": all(
            runs_record["frozen"][c]["reload_max_abs_logit_diff"] < 1e-4
            and runs_record["finetuned"][c]["reload_max_abs_logit_diff"] < 1e-3
            for c in conds
        ),
        "provenance_by_condition": provenance_checks,
    }
    (report_dir / "fairness_audit.json").write_text(
        json.dumps(fairness_audit, indent=2), encoding="utf-8"
    )

    raw_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": device_name,
        "seed": seed,
        "runs": runs_record,
    }
    (report_dir / "raw_run_records.json").write_text(
        json.dumps(raw_payload, indent=2), encoding="utf-8"
    )

    # 4. Run full Stage 6 analysis, bootstrap CIs, error analysis & 8 figures
    print("\n==================== RUNNING STAGE 6 ANALYSIS & DIAGNOSTICS ====================")
    analysis_summary = run_stage6_analysis(args.config)

    total_elapsed = round(time.perf_counter() - t_all0, 3)
    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"scripts/run_stage6.py --config {args.config}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": importlib.metadata.version("transformers"),
        "cuda_device": device_name,
        "total_elapsed_seconds": total_elapsed,
        "unresolved_errors": [],
        "outputs": {
            "summary_json": str(report_dir / "summary.json"),
            "baseline_comparison_csv": str(report_dir / "baseline_comparison.csv"),
            "paired_effect_sizes_csv": str(report_dir / "paired_effect_sizes.csv"),
            "bootstrap_intervals_csv": str(report_dir / "bootstrap_intervals.csv"),
            "training_history_csv": str(report_dir / "training_history.csv"),
            "stratified_results_csv": str(report_dir / "stratified_results.csv"),
            "participant_group_fpr_csv": str(report_dir / "participant_group_fpr.csv"),
            "directional_diagnostics_csv": str(report_dir / "directional_diagnostics.csv"),
            "fairness_audit_json": str(report_dir / "fairness_audit.json"),
            "error_analysis_json": str(report_dir / "error_analysis.json"),
            "figures": analysis_summary["figures"],
        },
    }
    (report_dir / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"\n[run_stage6] Complete in {total_elapsed:.1f}s ({total_elapsed/60:.2f} min)!")


if __name__ == "__main__":
    main()
