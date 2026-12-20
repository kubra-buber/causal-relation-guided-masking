"""Execute Stage 8A: Experiment A (Reduced Downstream Supervision) and Experiment B (Relational Readout).

Strictly reuses Stage 5 seed-42 MLM checkpoints and verified Stage 6 100%-data baselines.
Never runs additional MLM training, never modifies Stage 1-7 artifacts, and never accesses held_out_eval.
Supports ``--smoke-test`` to measure GPU memory, runtime, and verify all controls before full execution.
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
from typing import Dict, List, Set

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_stage8a import run_stage8a_analysis
from scripts.prepare_supervision_subsets import prepare_subsets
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
from src.relational_readout import count_pair_head_parameters
from src.stage7_audit import compute_encoder_no_pooler_sha256
from src.supervision_ablation import filter_cache_by_doc_ids, filter_items_by_doc_ids
from src.tokenization import load_distilroberta_tokenizer


def _probe_init_hashes(
    encoder_ckpt: str,
    seed: int,
    mlp_hidden: int,
    mlp_dropout: float,
    pair_representation: str,
) -> Dict[str, object]:
    set_all_seeds(seed)
    m = EventCausalityClassifier(
        encoder_checkpoint=encoder_ckpt,
        mlp_hidden_size=mlp_hidden,
        mlp_dropout=mlp_dropout,
        freeze_encoder=False,
        pretrained=True,
        pair_representation=pair_representation,
    )
    head_sha = compute_state_dict_sha256(m.pair_head)
    enc_sha = compute_encoder_no_pooler_sha256(m.encoder)
    n_head_params = sum(p.numel() for p in m.pair_head.parameters())
    del m
    return {
        "encoder_sha256": enc_sha,
        "init_pair_head_sha256": head_sha,
        "pair_head_params": int(n_head_params),
    }


def _hash_e2e_order(seq_lengths: List[int], bs: int, seed: int, epochs: int) -> str:
    sampler = LengthGroupedBatchSampler(seq_lengths=seq_lengths, batch_size=bs, seed=seed)
    h = hashlib.sha256()
    for ep in range(1, epochs + 1):
        sampler.set_epoch(ep)
        h.update(f"ep={ep}:{list(sampler)}\n".encode("utf-8"))
    return h.hexdigest()


def _hash_frozen_order(n_items: int, bs: int, seed: int, epochs: int) -> str:
    h = hashlib.sha256()
    for ep in range(1, epochs + 1):
        rng = random.Random(seed * 100003 + ep * 9973)
        order = list(range(n_items))
        rng.shuffle(order)
        h.update(f"ep={ep}:bs={bs}:{order}\n".encode("utf-8"))
    return h.hexdigest()


def _resolve_enc_path(enc_val: str) -> str:
    return enc_val if enc_val == "distilroberta-base" else str(REPO_ROOT / enc_val)


def _cleanup_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_pre_verification(cfg: Dict, s4_cfg: Dict, s5_manifest: Dict, s6_fairness: Dict) -> Dict:
    """Section 11 pre-run verification: encoder provenance + init pair_head parity for all architectures."""
    conds = list(cfg["conditions"]["order"])
    enc_map = cfg["conditions"]["encoders"]
    seed = int(cfg["experiment_a"]["seed"])

    arch_specs = [
        ("concat_h256", "concat", 256),
        ("relational_h128", "relational", 128),
        ("relational_h256", "relational", 256),
    ]
    by_arch: Dict[str, Dict] = {}
    encoder_verified: Dict[str, Dict] = {}

    for atag, prep, hdim in arch_specs:
        head_shas = {}
        param_counts = set()
        for c in conds:
            epath = _resolve_enc_path(enc_map[c])
            probe = _probe_init_hashes(epath, seed=seed, mlp_hidden=hdim, mlp_dropout=0.1, pair_representation=prep)
            head_shas[c] = probe["init_pair_head_sha256"]
            param_counts.add(probe["pair_head_params"])
            if atag == "concat_h256":
                expected_sha = (
                    s5_manifest["starting_encoder_state_sha256"]
                    if c == "M0"
                    else s5_manifest["checkpoints"][c]["transfer_verification"]["reloaded_encoder_state_sha256"]
                )
                assert probe["encoder_sha256"] == expected_sha, f"Encoder SHA mismatch for {c}!"
                encoder_verified[c] = {
                    "encoder_checkpoint": enc_map[c],
                    "encoder_sha256": probe["encoder_sha256"],
                    "matches_stage5_manifest": True,
                }
        assert len(set(head_shas.values())) == 1, f"Init pair_head mismatch for {atag}!"
        shared_sha = next(iter(head_shas.values()))
        if atag == "concat_h256":
            assert shared_sha == s6_fairness["shared_init_pair_head_sha256"], (
                "Original concat_h256 init_pair_head_sha256 diverged from Stage 6!"
            )
        by_arch[atag] = {
            "pair_representation": prep,
            "mlp_hidden_size": hdim,
            "pair_head_params": next(iter(param_counts)),
            "all_conditions_identical_init_head": True,
            "shared_init_pair_head_sha256": shared_sha,
        }

    return {
        "all_encoder_provenance_verified": True,
        "all_architectures_identical_init_head": True,
        "concat_h256_matches_stage6_init_head": True,
        "encoders": encoder_verified,
        "architectures": by_arch,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Stage 8A supervision & relational readout ablations.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/stage8a.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast smoke test & runtime projection only.")
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    inp = cfg["inputs"]
    s4_cfg = yaml.safe_load((REPO_ROOT / inp["stage4_config_yaml"]).read_text(encoding="utf-8"))
    s5_manifest = json.loads((REPO_ROOT / inp["stage5_checkpoint_manifest"]).read_text(encoding="utf-8"))
    s6_raw = json.loads((REPO_ROOT / inp["stage6_raw_run_records_json"]).read_text(encoding="utf-8"))
    s6_fairness = json.loads((REPO_ROOT / inp["stage6_fairness_audit_json"]).read_text(encoding="utf-8"))
    ds_manifest = json.loads((REPO_ROOT / inp["downstream_manifest_json"]).read_text(encoding="utf-8"))

    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    ckpt_root = REPO_ROOT / cfg["outputs"]["checkpoints_dir"]
    preds_dir = report_dir / "predictions"
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    tokenizer = load_distilroberta_tokenizer("distilroberta-base", add_prefix_space=True)
    pad_id = int(tokenizer.pad_token_id)

    # 1. Prepare / load nested supervision subsets (D_10 ⊂ D_25 ⊂ D_100)
    subset_manifest_path = report_dir / "subset_manifest.json"
    if subset_manifest_path.exists():
        subset_manifest = json.loads(subset_manifest_path.read_text(encoding="utf-8"))
    else:
        subset_manifest = prepare_subsets(args.config)

    # 2. Pre-run verification (Section 11)
    print("\n[stage8a] Verifying Stage 5 encoder hashes & exact pair_head init parity across architectures...")
    pre_verif = run_pre_verification(cfg, s4_cfg, s5_manifest, s6_fairness)
    for atag, ainfo in pre_verif["architectures"].items():
        print(
            f"  arch={atag:16s} | params={ainfo['pair_head_params']:,} | "
            f"shared_init_sha={ainfo['shared_init_pair_head_sha256'][:16]} | OK"
        )

    # Load train & dev downstream items (NEVER held_out_eval)
    ds_dir = REPO_ROOT / inp["downstream_dir"]
    train_items_full = load_downstream_jsonl_items(
        ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl"
    )
    dev_items = load_downstream_jsonl_items(
        ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl"
    )
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    train_ds_full = DownstreamCausalityDataset(train_items_full, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)

    # Verify Stage 6 100%-data dataset hash parity before reusing Stage 6 100% baselines
    current_ds_hashes = {
        sp: {fk: fv["sha256"] for fk, fv in ds_manifest["splits"][sp]["files"].items()}
        for sp in ("train", "internal_dev", "held_out_eval")
    }
    stage6_hashes_match = bool(s6_fairness["dataset_hashes"] == current_ds_hashes)
    assert stage6_hashes_match, "Downstream dataset hashes changed relative to Stage 6!"

    # =========================================================================
    # SMOKE TEST MODE (Section 11)
    # =========================================================================
    if args.smoke_test:
        print("\n[stage8a:smoke] Running GPU smoke tests for Experiment A (10% FT) and Experiment B (Relational H=128 FT)...")
        d0_10_ids = set(subset_manifest["draws"]["draw_0"]["subsets"]["10pct"]["doc_ids"])
        sub10_ds = DownstreamCausalityDataset(filter_items_by_doc_ids(train_items_full, d0_10_ids), include_labels=True)
        m3_path = _resolve_enc_path(cfg["conditions"]["encoders"]["M3"])

        # Smoke 1: 1 epoch of 10% FT (concat H=256)
        scfg_a = DownstreamTrainConfig(
            condition_name="smoke_expA_10pct",
            encoder_checkpoint=m3_path,
            mode="finetune",
            seed=42,
            mlp_hidden_size=256,
            mlp_dropout=0.1,
            pair_representation="concat",
            microbatch_size=8,
            grad_accum_steps=2,
            eval_batch_size=8,
            lr_encoder=2e-5,
            lr_head=1e-3,
            pos_weight=10.0,
            fp16=True,
            epochs=1,
            early_stopping_patience=2,
        )
        t0 = time.perf_counter()
        res_a = train_end_to_end(sub10_ds, dev_ds, dev_gold, pad_id, scfg_a, device, checkpoint_dir=None)
        sec_a1 = time.perf_counter() - t0
        print(
            f"  [smoke Exp A 10% 1ep] {sec_a1:.2f}s | steps={res_a['history'][0]['optimizer_steps']} | "
            f"VRAM={res_a['peak_allocated_mb']:.0f}/{res_a['peak_reserved_mb']:.0f}MB | "
            f"dev_F1={res_a['best_dev_e2e_f1_tuned']*100:.2f}%"
        )
        del res_a
        _cleanup_cuda(device)

        # Smoke 2: 1 epoch of Relational H=128 FT on 10% subset (and check VRAM & reload)
        scfg_b = DownstreamTrainConfig(
            condition_name="smoke_expB_rel128",
            encoder_checkpoint=m3_path,
            mode="finetune",
            seed=42,
            mlp_hidden_size=128,
            mlp_dropout=0.1,
            pair_representation="relational",
            microbatch_size=8,
            grad_accum_steps=2,
            eval_batch_size=8,
            lr_encoder=2e-5,
            lr_head=1e-3,
            pos_weight=10.0,
            fp16=True,
            epochs=1,
            early_stopping_patience=2,
        )
        t0 = time.perf_counter()
        res_b = train_end_to_end(sub10_ds, dev_ds, dev_gold, pad_id, scfg_b, device, checkpoint_dir=None)
        sec_b1 = time.perf_counter() - t0
        print(
            f"  [smoke Exp B rel128 1ep@10%] {sec_b1:.2f}s | "
            f"VRAM={res_b['peak_allocated_mb']:.0f}/{res_b['peak_reserved_mb']:.0f}MB | "
            f"dev_F1={res_b['best_dev_e2e_f1_tuned']*100:.2f}%"
        )
        del res_b
        _cleanup_cuda(device)

        # Runtime projection for full Stage 8A campaign
        est_10pct_8ep = sec_a1 * 8.0
        est_25pct_8ep = (sec_a1 * 2.2) * 8.0
        est_100pct_8ep = 315.0  # Measured Stage 6 exact
        proj_total_min = (
            4.0  # all frozen runs on shared caches
            + 15 * est_10pct_8ep / 60.0
            + 15 * est_25pct_8ep / 60.0
            + 3 * (sec_a1 * 22.0) / 60.0  # 10% matched-update sensitivity (40 ep, eval every 4 ep)
            + 5 * est_100pct_8ep / 60.0   # Exp B relational H=128 (M0-M4)
            + 3 * est_100pct_8ep / 60.0   # Exp B capacity diag H=256 (M2-M4)
        )
        print(f"  [smoke projection] Est. complete Stage 8A campaign (all M0-M4 primary + diagnostics): ~{proj_total_min:.1f} min")
        return

    # =========================================================================
    # FULL STAGE 8A EXECUTION
    # =========================================================================
    exp_a_cfg = cfg["experiment_a"]
    exp_b_cfg = cfg["experiment_b"]
    conds = list(cfg["conditions"]["order"])
    enc_map = cfg["conditions"]["encoders"]
    seed = int(exp_a_cfg["seed"])
    pos_weight = float(exp_a_cfg["pos_weight"])
    f_cfg = s4_cfg["frozen_m0"]
    e_cfg = s4_cfg["finetuned_m0"]

    exp_a_runs: List[Dict] = []
    exp_b_runs: List[Dict] = []
    data_order_hashes: Dict[str, str] = {}

    raw_records_path = report_dir / "raw_run_records.json"
    if raw_records_path.exists():
        prev_raw = json.loads(raw_records_path.read_text(encoding="utf-8"))
        exp_a_runs = list(prev_raw.get("experiment_a_runs", []))
        exp_b_runs = list(prev_raw.get("experiment_b_runs", []))
        print(
            f"[stage8a] Resuming from existing raw_run_records.json "
            f"(Exp A={len(exp_a_runs)} runs, Exp B={len(exp_b_runs)} runs)."
        )

    def _exp_a_key(r: Dict) -> tuple:
        return (r["protocol"], r["mode"], int(r["fraction_pct"]), int(r["draw_id"]), r["condition"])

    def _exp_b_key(r: Dict) -> tuple:
        return (r["mode"], r["readout_tag"], r["condition"])

    done_a = {_exp_a_key(r) for r in exp_a_runs}
    done_b = {_exp_b_key(r) for r in exp_b_runs}

    def _checkpoint_progress() -> None:
        raw_records_path.write_text(
            json.dumps(
                {
                    "generated_utc": datetime.now(timezone.utc).isoformat(),
                    "device_name": device_name,
                    "seed": seed,
                    "experiment_a_runs": exp_a_runs,
                    "experiment_b_runs": exp_b_runs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # -------------------------------------------------------------------------
    # A0 & B0: Record verified Stage 6 100%-data concat_h256 baselines (zero re-training)
    # -------------------------------------------------------------------------
    full_st = subset_manifest["full_reference_statistics"]
    for mode in ("frozen", "finetuned"):
        for c in conds:
            s6_r = s6_raw["runs"][mode][c]
            hist = s6_r["history"]
            best_ep = int(s6_r["best_epoch"])
            if mode == "finetuned":
                steps_tot = sum(int(h["optimizer_steps"]) for h in hist)
                steps_best = sum(int(h["optimizer_steps"]) for h in hist[:best_ep])
            else:
                steps_per_ep = int((len(train_items_full) + int(f_cfg["batch_size"]) - 1) // int(f_cfg["batch_size"]))
                steps_tot = steps_per_ep * len(hist)
                steps_best = steps_per_ep * best_ep

            pred_path = cfg["conditions"]["stage6_predictions"][mode][c]
            rec_a = {
                "protocol": "primary",
                "mode": mode,
                "fraction_pct": 100,
                "draw_id": -1,
                "condition": c,
                "reused_from_stage6": True,
                "num_docs": full_st["num_docs"],
                "num_windows": full_st["num_windows"],
                "num_train_pairs": full_st["num_mention_pairs"],
                "best_epoch": best_ep,
                "epochs_run": len(hist),
                "optimizer_steps_total": steps_tot,
                "optimizer_steps_at_best": steps_best,
                "train_seconds": float(s6_r["total_train_seconds"]),
                "predictions_path": pred_path,
                "history": hist,
            }
            if _exp_a_key(rec_a) not in done_a:
                exp_a_runs.append(rec_a)
                done_a.add(_exp_a_key(rec_a))

            rec_b = {
                "mode": mode,
                "readout_tag": "concat_h256",
                "pair_representation": "concat",
                "mlp_hidden_size": 256,
                "condition": c,
                "reused_from_stage6": True,
                "best_epoch": best_ep,
                "epochs_run": len(hist),
                "optimizer_steps_total": steps_tot,
                "train_seconds": float(s6_r["total_train_seconds"]),
                "predictions_path": pred_path,
                "history": hist,
            }
            if _exp_b_key(rec_b) not in done_b:
                exp_b_runs.append(rec_b)
                done_b.add(_exp_b_key(rec_b))

    # -------------------------------------------------------------------------
    # PHASE 1: ALL FROZEN RUNS (Exp A 10%/25% × 3 draws + Exp B relational H=128 & H=256)
    # Build mention cache ONCE per encoder M0-M4 -> ultra-fast & exact!
    # -------------------------------------------------------------------------
    print("\n==================== PHASE 1: FROZEN PROBES (EXP A + EXP B, M0-M4) ====================")
    for c in conds:
        # Check if any frozen run for this condition is still pending
        pending_a_frz = [
            (draw_idx, pct_tag, frac_pct)
            for draw_idx in range(len(exp_a_cfg["draw_seeds"]))
            for pct_tag, frac_pct in (("10pct", 10), ("25pct", 25))
            if ("primary", "frozen", frac_pct, draw_idx, c) not in done_a
        ]
        rel_frozen_specs = [("relational_h128", 128)]
        if exp_b_cfg["capacity_diagnostic"]["enabled"] and c in exp_b_cfg["capacity_diagnostic"]["frozen_conditions"]:
            rel_frozen_specs.append(("relational_h256", 256))
        pending_b_frz = [
            (rtag, hdim) for rtag, hdim in rel_frozen_specs if ("frozen", rtag, c) not in done_b
        ]
        if not pending_a_frz and not pending_b_frz:
            print(f"[stage8a:frozen:{c}] All frozen runs already completed; skipping.")
            continue

        epath = _resolve_enc_path(enc_map[c])
        print(f"\n[stage8a:frozen:{c}] Extracting full train & dev mention cache once from {enc_map[c]}...")
        set_all_seeds(seed)
        enc_m = EventCausalityClassifier(
            encoder_checkpoint=epath,
            mlp_hidden_size=256,
            mlp_dropout=0.0,
            freeze_encoder=True,
            pretrained=True,
            pair_representation="concat",
        ).to(device)
        tr_cache_full, tr_csec = build_frozen_mention_cache(enc_m, train_ds_full, pad_id, device, batch_size=16, fp16=True)
        dv_cache, dv_csec = build_frozen_mention_cache(enc_m, dev_ds, pad_id, device, batch_size=16, fp16=True)
        del enc_m
        _cleanup_cuda(device)
        print(f"  cache extracted in {tr_csec + dv_csec:.2f}s (train={len(tr_cache_full)}, dev={len(dv_cache)})")

        # Exp A Frozen: 10% and 25% across Draws 0, 1, 2
        for draw_idx, pct_tag, frac_pct in pending_a_frz:
            draw_entry = subset_manifest["draws"][f"draw_{draw_idx}"]
            sub_info = draw_entry["subsets"][pct_tag]
            sub_doc_ids = set(sub_info["doc_ids"])
            sub_cache = filter_cache_by_doc_ids(tr_cache_full, sub_doc_ids)
            st = sub_info["statistics"]

            order_key = f"frozen_{pct_tag}_draw{draw_idx}"
            if order_key not in data_order_hashes:
                data_order_hashes[order_key] = _hash_frozen_order(
                    len(sub_cache), int(exp_a_cfg["frozen_batch_size"]), seed, int(exp_a_cfg["frozen_epochs"])
                )

            tcfg = DownstreamTrainConfig(
                condition_name=f"{c}_frz_{pct_tag}_d{draw_idx}",
                encoder_checkpoint=epath,
                mode="frozen",
                seed=seed,
                mlp_hidden_size=256,
                mlp_dropout=0.1,
                pair_representation="concat",
                pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
                microbatch_size=int(exp_a_cfg["frozen_batch_size"]),
                lr_head=float(f_cfg["lr_head"]),
                weight_decay=float(f_cfg["weight_decay"]),
                warmup_ratio=float(f_cfg["warmup_ratio"]),
                max_grad_norm=float(f_cfg["max_grad_norm"]),
                pos_weight=pos_weight,
                epochs=int(exp_a_cfg["frozen_epochs"]),
                early_stopping_patience=int(exp_a_cfg["frozen_patience"]),
            )
            f_res = train_frozen_probe_cached(sub_cache, dv_cache, dev_gold, tcfg, device, checkpoint_dir=None)
            pred_rel = f"reports/stage8a/predictions/expA_frozen_{c}_{pct_tag}_draw{draw_idx}.jsonl"
            save_predictions_jsonl(f_res["best_dev_predictions"], REPO_ROOT / pred_rel)
            hist = f_res["history"]
            best_ep = int(f_res["best_epoch"])
            ev_t = f_res["best_eval_tuned"]["end_to_end"]
            print(
                f"  [ExpA:frz:{c}:{pct_tag}:d{draw_idx}] ep={best_ep}/{len(hist)} "
                f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% ({f_res['total_train_seconds']:.1f}s)"
            )
            rec = {
                "protocol": "primary",
                "mode": "frozen",
                "fraction_pct": frac_pct,
                "draw_id": draw_idx,
                "condition": c,
                "reused_from_stage6": False,
                "num_docs": st["num_docs"],
                "num_windows": st["num_windows"],
                "num_train_pairs": st["num_mention_pairs"],
                "best_epoch": best_ep,
                "epochs_run": len(hist),
                "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                "optimizer_steps_at_best": sum(int(h["optimizer_steps"]) for h in hist[:best_ep]),
                "train_seconds": float(f_res["total_train_seconds"]),
                "predictions_path": pred_rel,
                "history": hist,
            }
            exp_a_runs.append(rec)
            done_a.add(_exp_a_key(rec))
            del f_res

        # Exp B Frozen: Primary relational H=128 + Capacity diag relational H=256
        for rtag, hdim in pending_b_frz:
            tcfg_b = DownstreamTrainConfig(
                condition_name=f"{c}_frz_{rtag}",
                encoder_checkpoint=epath,
                mode="frozen",
                seed=seed,
                mlp_hidden_size=hdim,
                mlp_dropout=0.1,
                pair_representation="relational",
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
            ckpt_dir = ckpt_root / "exp_b" / rtag / c / f"frozen_seed{seed}"
            f_res = train_frozen_probe_cached(
                tr_cache_full, dv_cache, dev_gold, tcfg_b, device, checkpoint_dir=ckpt_dir
            )
            pred_rel = f"reports/stage8a/predictions/expB_frozen_{rtag}_{c}.jsonl"
            save_predictions_jsonl(f_res["best_dev_predictions"], REPO_ROOT / pred_rel)
            hist = f_res["history"]
            ev_t = f_res["best_eval_tuned"]["end_to_end"]
            print(
                f"  [ExpB:frz:{rtag}:{c}] ep={f_res['best_epoch']}/{len(hist)} "
                f"F1={ev_t['f1']*100:.2f}% AP={ev_t['pr_auc_ap']*100:.2f}% ({f_res['total_train_seconds']:.1f}s)"
            )
            exp_b_runs.append(
                {
                    "mode": "frozen",
                    "readout_tag": rtag,
                    "pair_representation": "relational",
                    "mlp_hidden_size": hdim,
                    "condition": c,
                    "reused_from_stage6": False,
                    "best_epoch": int(f_res["best_epoch"]),
                    "epochs_run": len(hist),
                    "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                    "train_seconds": float(f_res["total_train_seconds"]),
                    "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                    "predictions_path": pred_rel,
                    "history": hist,
                }
            )
            del f_res

        del tr_cache_full, dv_cache
        _cleanup_cuda(device)
        _checkpoint_progress()

    # -------------------------------------------------------------------------
    # PHASE 2: EXPERIMENT A END-TO-END FINE-TUNING (10% & 25% × 3 draws, M0-M4)
    # -------------------------------------------------------------------------
    print("\n==================== PHASE 2: EXP A END-TO-END FINE-TUNING (10% & 25%, 3 DRAWS, M0-M4) ====================")
    for pct_tag, frac_pct in (("10pct", 10), ("25pct", 25)):
        for draw_idx in range(len(exp_a_cfg["draw_seeds"])):
            sub_info = subset_manifest["draws"][f"draw_{draw_idx}"]["subsets"][pct_tag]
            sub_doc_ids = set(sub_info["doc_ids"])
            st = sub_info["statistics"]
            sub_items = filter_items_by_doc_ids(train_items_full, sub_doc_ids)
            sub_ds = DownstreamCausalityDataset(sub_items, include_labels=True)
            seq_lens = [len(it["input_ids"]) for it in sub_ds.items]
            data_order_hashes[f"finetuned_{pct_tag}_draw{draw_idx}"] = _hash_e2e_order(
                seq_lens, int(exp_a_cfg["finetuned_microbatch_size"]), seed, int(exp_a_cfg["finetuned_epochs"])
            )

            for c in conds:
                if ("primary", "finetuned", frac_pct, draw_idx, c) in done_a:
                    continue
                epath = _resolve_enc_path(enc_map[c])
                e2e_cfg = DownstreamTrainConfig(
                    condition_name=f"{c}_ft_{pct_tag}_d{draw_idx}",
                    encoder_checkpoint=epath,
                    mode="finetune",
                    seed=seed,
                    mlp_hidden_size=256,
                    mlp_dropout=0.1,
                    pair_representation="concat",
                    pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
                    microbatch_size=int(exp_a_cfg["finetuned_microbatch_size"]),
                    grad_accum_steps=int(exp_a_cfg["finetuned_grad_accum_steps"]),
                    eval_batch_size=int(e_cfg["eval_batch_size"]),
                    use_length_grouped_batching=True,
                    lr_encoder=float(e_cfg["lr_encoder"]),
                    lr_head=float(e_cfg["lr_head"]),
                    weight_decay=float(e_cfg["weight_decay"]),
                    warmup_ratio=float(e_cfg["warmup_ratio"]),
                    scheduler=str(e_cfg["scheduler"]),
                    max_grad_norm=float(e_cfg["max_grad_norm"]),
                    pos_weight=pos_weight,
                    fp16=True,
                    epochs=int(exp_a_cfg["finetuned_epochs"]),
                    early_stopping_patience=int(exp_a_cfg["finetuned_patience"]),
                )
                # Save checkpoints for Draw 0 M2/M3/M4 cleanly; skip redundant large ckpts on remaining draws to save disk
                save_dir = (
                    ckpt_root / "exp_a" / f"{pct_tag}_draw{draw_idx}" / c / f"finetuned_seed{seed}"
                    if (draw_idx == 0 and c in ("M2", "M3", "M4"))
                    else None
                )
                res = train_end_to_end(sub_ds, dev_ds, dev_gold, pad_id, e2e_cfg, device, checkpoint_dir=save_dir)
                pred_rel = f"reports/stage8a/predictions/expA_finetuned_{c}_{pct_tag}_draw{draw_idx}.jsonl"
                save_predictions_jsonl(res["best_dev_predictions"], REPO_ROOT / pred_rel)
                hist = res["history"]
                best_ep = int(res["best_epoch"])
                exp_a_runs.append(
                    {
                        "protocol": "primary",
                        "mode": "finetuned",
                        "fraction_pct": frac_pct,
                        "draw_id": draw_idx,
                        "condition": c,
                        "reused_from_stage6": False,
                        "num_docs": st["num_docs"],
                        "num_windows": st["num_windows"],
                        "num_train_pairs": st["num_mention_pairs"],
                        "best_epoch": best_ep,
                        "epochs_run": len(hist),
                        "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                        "optimizer_steps_at_best": sum(int(h["optimizer_steps"]) for h in hist[:best_ep]),
                        "train_seconds": float(res["total_train_seconds"]),
                        "nonfinite_skips": int(res["nonfinite_skips"]),
                        "peak_allocated_mb": float(res["peak_allocated_mb"]),
                        "predictions_path": pred_rel,
                        "history": hist,
                    }
                )
                del res
                _cleanup_cuda(device)
            _checkpoint_progress()

    # -------------------------------------------------------------------------
    # PHASE 2B: MATCHED-UPDATE SENSITIVITY ON 10% DRAW 0 (M2, M3, M4; 40 epochs)
    # -------------------------------------------------------------------------
    sens_cfg = exp_a_cfg["matched_update_sensitivity"]
    if sens_cfg["enabled"]:
        print("\n==================== PHASE 2B: 10% MATCHED-UPDATE SENSITIVITY (DRAW 0, M2/M3/M4) ====================")
        d_id = int(sens_cfg["draw_id"])
        ptag = str(sens_cfg["fraction_tag"])
        sub_info = subset_manifest["draws"][f"draw_{d_id}"]["subsets"][ptag]
        st = sub_info["statistics"]
        sub_ds = DownstreamCausalityDataset(
            filter_items_by_doc_ids(train_items_full, set(sub_info["doc_ids"])), include_labels=True
        )
        for c in sens_cfg["conditions"]:
            if ("matched_update_sensitivity", "finetuned", 10, d_id, c) in done_a:
                continue
            epath = _resolve_enc_path(enc_map[c])
            e2e_cfg = DownstreamTrainConfig(
                condition_name=f"{c}_ft_sens_{ptag}_d{d_id}",
                encoder_checkpoint=epath,
                mode="finetune",
                seed=seed,
                mlp_hidden_size=256,
                mlp_dropout=0.1,
                pair_representation="concat",
                pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
                microbatch_size=int(exp_a_cfg["finetuned_microbatch_size"]),
                grad_accum_steps=int(exp_a_cfg["finetuned_grad_accum_steps"]),
                eval_batch_size=int(e_cfg["eval_batch_size"]),
                use_length_grouped_batching=True,
                lr_encoder=float(e_cfg["lr_encoder"]),
                lr_head=float(e_cfg["lr_head"]),
                weight_decay=float(e_cfg["weight_decay"]),
                warmup_ratio=float(e_cfg["warmup_ratio"]),
                scheduler=str(e_cfg["scheduler"]),
                max_grad_norm=float(e_cfg["max_grad_norm"]),
                pos_weight=pos_weight,
                fp16=True,
                epochs=int(sens_cfg["target_epochs"]),
                early_stopping_patience=int(sens_cfg["patience"]),
                eval_every_n_epochs=int(sens_cfg["eval_every_n_epochs"]),
            )
            res = train_end_to_end(sub_ds, dev_ds, dev_gold, pad_id, e2e_cfg, device, checkpoint_dir=None)
            pred_rel = f"reports/stage8a/predictions/expA_sens_finetuned_{c}_{ptag}_draw{d_id}.jsonl"
            save_predictions_jsonl(res["best_dev_predictions"], REPO_ROOT / pred_rel)
            hist = res["history"]
            best_ep = int(res["best_epoch"])
            exp_a_runs.append(
                {
                    "protocol": "matched_update_sensitivity",
                    "mode": "finetuned",
                    "fraction_pct": 10,
                    "draw_id": d_id,
                    "condition": c,
                    "reused_from_stage6": False,
                    "num_docs": st["num_docs"],
                    "num_windows": st["num_windows"],
                    "num_train_pairs": st["num_mention_pairs"],
                    "best_epoch": best_ep,
                    "epochs_run": len(hist),
                    "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                    "optimizer_steps_at_best": sum(int(h["optimizer_steps"]) for h in hist[:best_ep]),
                    "train_seconds": float(res["total_train_seconds"]),
                    "nonfinite_skips": int(res["nonfinite_skips"]),
                    "peak_allocated_mb": float(res["peak_allocated_mb"]),
                    "predictions_path": pred_rel,
                    "history": hist,
                }
            )
            del res
            _cleanup_cuda(device)
        _checkpoint_progress()

    # -------------------------------------------------------------------------
    # PHASE 3: EXPERIMENT B END-TO-END FINE-TUNING (100% Data, Relational H=128 + H=256 diag)
    # -------------------------------------------------------------------------
    print("\n==================== PHASE 3: EXP B END-TO-END RELATIONAL READOUT (100% DATA) ====================")
    rel_ft_specs: List[tuple] = [("relational_h128", 128, conds)]
    if exp_b_cfg["capacity_diagnostic"]["enabled"]:
        rel_ft_specs.append(("relational_h256", 256, list(exp_b_cfg["capacity_diagnostic"]["finetuned_conditions"])))

    for rtag, hdim, target_conds in rel_ft_specs:
        for c in target_conds:
            if ("finetuned", rtag, c) in done_b:
                continue
            epath = _resolve_enc_path(enc_map[c])
            print(f"\n[stage8a:expB:ft:{rtag}:{c}] Fine-tuning relational readout (H={hdim}) from {enc_map[c]}...")
            e2e_cfg = DownstreamTrainConfig(
                condition_name=f"{c}_ft_{rtag}",
                encoder_checkpoint=epath,
                mode="finetune",
                seed=seed,
                mlp_hidden_size=hdim,
                mlp_dropout=0.1,
                pair_representation="relational",
                pair_chunk_size=int(s4_cfg["model"]["pair_chunk_size"]),
                microbatch_size=int(e_cfg["microbatch_size"]),
                grad_accum_steps=int(e_cfg["grad_accum_steps"]),
                eval_batch_size=int(e_cfg["eval_batch_size"]),
                use_length_grouped_batching=True,
                lr_encoder=float(e_cfg["lr_encoder"]),
                lr_head=float(e_cfg["lr_head"]),
                weight_decay=float(e_cfg["weight_decay"]),
                warmup_ratio=float(e_cfg["warmup_ratio"]),
                scheduler=str(e_cfg["scheduler"]),
                max_grad_norm=float(e_cfg["max_grad_norm"]),
                pos_weight=pos_weight,
                fp16=True,
                epochs=int(e_cfg["epochs"]),
                early_stopping_patience=int(e_cfg["early_stopping_patience"]),
            )
            ckpt_dir = ckpt_root / "exp_b" / rtag / c / f"finetuned_seed{seed}"
            res = train_end_to_end(train_ds_full, dev_ds, dev_gold, pad_id, e2e_cfg, device, checkpoint_dir=ckpt_dir)
            pred_rel = f"reports/stage8a/predictions/expB_finetuned_{rtag}_{c}.jsonl"
            save_predictions_jsonl(res["best_dev_predictions"], REPO_ROOT / pred_rel)

            # Verify exact checkpoint reload equivalence on first primary condition (M3)
            reload_diff = None
            if c == "M3" and rtag == "relational_h128":
                res["model"] = None
                _cleanup_cuda(device)
                rel_m, _ = EventCausalityClassifier.load_checkpoint(ckpt_dir, device=device)
                rel_p, _ = predict_on_dataset(rel_m, dev_ds, pad_id, device, batch_size=8, fp16=True)
                reload_diff = max(abs(a.logit - b.logit) for a, b in zip(res["best_dev_predictions"], rel_p))
                assert reload_diff < 1e-3, f"Relational checkpoint reload mismatch: {reload_diff}"
                print(f"  [stage8a:reload_check] relational_h128 M3 max |Δlogit| = {reload_diff:.2e}")
                del rel_m

            hist = res["history"]
            exp_b_runs.append(
                {
                    "mode": "finetuned",
                    "readout_tag": rtag,
                    "pair_representation": "relational",
                    "mlp_hidden_size": hdim,
                    "condition": c,
                    "reused_from_stage6": False,
                    "best_epoch": int(res["best_epoch"]),
                    "epochs_run": len(hist),
                    "optimizer_steps_total": sum(int(h["optimizer_steps"]) for h in hist),
                    "train_seconds": float(res["total_train_seconds"]),
                    "nonfinite_skips": int(res["nonfinite_skips"]),
                    "peak_allocated_mb": float(res["peak_allocated_mb"]),
                    "reload_max_abs_logit_diff": reload_diff,
                    "checkpoint_dir": str(ckpt_dir.relative_to(REPO_ROOT)),
                    "predictions_path": pred_rel,
                    "history": hist,
                }
            )
            del res
            _cleanup_cuda(device)
            _checkpoint_progress()

    # -------------------------------------------------------------------------
    # Save fairness_audit.json, run analysis & figures, and save execution_log.json
    # -------------------------------------------------------------------------
    all_zero_skips = all(
        int(r.get("nonfinite_skips", 0)) == 0 for r in exp_a_runs + exp_b_runs
    )
    fairness = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "8A",
        "seed": seed,
        "held_out_eval_accessed": False,
        "stage6_dataset_hashes_match": stage6_hashes_match,
        "pre_verification": pre_verif,
        "subset_nesting_verified": bool(subset_manifest["strict_nesting_verified"]),
        "data_order_hashes": data_order_hashes,
        "all_zero_nonfinite_skips": all_zero_skips,
        "pair_head_parameter_counts": {
            "concat_h256": count_pair_head_parameters(768, 256, "concat"),
            "relational_h128": count_pair_head_parameters(768, 128, "relational"),
            "relational_h256": count_pair_head_parameters(768, 256, "relational"),
        },
    }
    (report_dir / "fairness_audit.json").write_text(json.dumps(fairness, indent=2), encoding="utf-8")

    print("\n==================== RUNNING STAGE 8A ANALYSIS & 7 FIGURES ====================")
    analysis_summary = run_stage8a_analysis(args.config)

    total_sec = round(time.perf_counter() - t_all0, 2)
    exec_log = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "command": f"scripts/run_stage8a.py --config {args.config}",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": importlib.metadata.version("transformers"),
        "cuda_device": device_name,
        "held_out_eval_accessed": False,
        "total_elapsed_seconds": total_sec,
        "total_elapsed_minutes": round(total_sec / 60.0, 2),
        "num_experiment_a_runs": len(exp_a_runs),
        "num_experiment_b_runs": len(exp_b_runs),
        "unresolved_errors": [],
        "outputs": {
            "summary_json": str(report_dir / "summary.json"),
            "subset_manifest_json": str(report_dir / "subset_manifest.json"),
            "subset_statistics_csv": str(report_dir / "subset_statistics.csv"),
            "supervision_results_csv": str(report_dir / "supervision_results.csv"),
            "relational_readout_results_csv": str(report_dir / "relational_readout_results.csv"),
            "paired_effect_sizes_csv": str(report_dir / "paired_effect_sizes.csv"),
            "readout_interactions_csv": str(report_dir / "readout_interactions.csv"),
            "stratified_results_csv": str(report_dir / "stratified_results.csv"),
            "fairness_audit_json": str(report_dir / "fairness_audit.json"),
            "figures": analysis_summary["figures"],
        },
    }
    (report_dir / "execution_log.json").write_text(json.dumps(exec_log, indent=2), encoding="utf-8")
    print(f"\n[run_stage8a] Complete in {total_sec:.1f}s ({total_sec/60:.2f} min)!")


if __name__ == "__main__":
    main()
