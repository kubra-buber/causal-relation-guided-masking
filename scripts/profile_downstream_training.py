#!/usr/bin/env python3
"""Stage 4 GPU profiling and feasibility pilot on the local RTX 3060 Laptop GPU (6 GB VRAM).

Measures real forward, backward, and AdamW optimizer-step memory and throughput across
microbatch sizes {1, 2, 4, 8}, ordinary dynamic padding vs. deterministic length-grouped
batching, worst-case pair-dense stress batches, and internal_dev evaluation runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import DownstreamCausalityDataset, load_downstream_jsonl_items
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    LengthGroupedBatchSampler,
    SeededShuffleBatchSampler,
    predict_on_dataset,
    query_gpu_telemetry,
    set_all_seeds,
)
from src.tokenization import load_distilroberta_tokenizer


def _profile_one_setting(
    train_ds: DownstreamCausalityDataset,
    pad_token_id: int,
    encoder_checkpoint: str,
    microbatch_size: int,
    length_grouped: bool,
    fp16: bool,
    warmup_steps: int,
    measure_steps: int,
    seed: int,
    device: torch.device,
    pair_chunk_size: int = 2048,
    stress_dense_only: bool = False,
) -> Dict:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    set_all_seeds(seed)
    collator = DownstreamCausalityCollator(
        pad_token_id=pad_token_id, include_labels=True, record_metadata=False
    )

    if stress_dense_only:
        # Select the top-pair-dense / longest training windows as worst-case stress batches
        ranked = sorted(
            range(len(train_ds)),
            key=lambda i: (-len(train_ds.items[i]["pair_src_idx"]), -len(train_ds.items[i]["input_ids"])),
        )
        total_needed = (warmup_steps + measure_steps) * microbatch_size
        subset_idxs = ranked[: min(len(ranked), total_needed)]
        batches = [
            subset_idxs[i : i + microbatch_size]
            for i in range(0, len(subset_idxs), microbatch_size)
            if len(subset_idxs[i : i + microbatch_size]) == microbatch_size
        ]
        loader_iter = iter(DataLoader(train_ds, batch_sampler=batches, collate_fn=collator))
    else:
        seq_lengths = [len(it["input_ids"]) for it in train_ds.items]
        if length_grouped:
            sampler = LengthGroupedBatchSampler(seq_lengths, batch_size=microbatch_size, seed=seed)
        else:
            sampler = SeededShuffleBatchSampler(len(train_ds), batch_size=microbatch_size, seed=seed)
        loader_iter = iter(DataLoader(train_ds, batch_sampler=sampler, collate_fn=collator))

    oom_occurred = False
    nonfinite_occurred = False
    fwd_bwd_times: List[float] = []
    opt_times: List[float] = []
    step_windows = 0
    step_pairs = 0
    nonpad_tokens = 0
    total_tokens = 0

    try:
        model = EventCausalityClassifier(
            encoder_checkpoint=encoder_checkpoint,
            mlp_hidden_size=256,
            mlp_dropout=0.1,
            freeze_encoder=False,
            pair_chunk_size=pair_chunk_size,
            pretrained=True,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
        use_amp = bool(fp16 and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        model.train()

        total_steps = warmup_steps + measure_steps
        for step in range(total_steps):
            try:
                raw_batch = next(loader_iter)
            except StopIteration:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in raw_batch.items() if isinstance(v, torch.Tensor)}
            n_valid = int(batch["pair_mask"].sum().item())
            if n_valid == 0:
                continue

            if step == warmup_steps and device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    mention_spans=batch["mention_spans"],
                    mention_mask=batch["mention_mask"],
                    pair_src_idx=batch["pair_src_idx"],
                    pair_tgt_idx=batch["pair_tgt_idx"],
                    pair_mask=batch["pair_mask"],
                    pair_labels=batch["pair_labels"],
                    pos_weight=10.0,
                )
            loss = out["loss_mean"]
            if not torch.isfinite(loss):
                nonfinite_occurred = True
            scaler.scale(loss).backward()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            if step >= warmup_steps:
                fwd_bwd_times.append(t1 - t0)
                opt_times.append(t2 - t1)
                step_windows += int(batch["input_ids"].shape[0])
                step_pairs += n_valid
                nonpad_tokens += int(batch["attention_mask"].sum().item())
                total_tokens += int(batch["attention_mask"].numel())

        telem = query_gpu_telemetry()
        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
        peak_res_mb = (
            round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
        del model, optimizer, scaler
    except torch.cuda.OutOfMemoryError:
        oom_occurred = True
        telem = query_gpu_telemetry()
        peak_alloc_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
        peak_res_mb = (
            round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tot_step_time = sum(fwd_bwd_times) + sum(opt_times)
    return {
        "microbatch_size": microbatch_size,
        "batching_mode": "dense_stress" if stress_dense_only else ("length_grouped" if length_grouped else "dynamic_shuffle"),
        "fp16": fp16,
        "measured_steps": len(fwd_bwd_times),
        "oom": oom_occurred,
        "numerically_stable": (not nonfinite_occurred) and (not oom_occurred),
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "mean_fwd_bwd_ms": round(1000.0 * float(np.mean(fwd_bwd_times)), 2) if fwd_bwd_times else None,
        "mean_opt_step_ms": round(1000.0 * float(np.mean(opt_times)), 2) if opt_times else None,
        "windows_per_second": round(step_windows / tot_step_time, 2) if tot_step_time > 0 else 0.0,
        "pairs_per_second": round(step_pairs / tot_step_time, 1) if tot_step_time > 0 else 0.0,
        "nonpad_token_ratio": round(nonpad_tokens / total_tokens, 4) if total_tokens > 0 else 0.0,
        "padding_overhead_pct": round(100.0 * (1.0 - nonpad_tokens / total_tokens), 2) if total_tokens > 0 else 0.0,
        "gpu_utilization_pct": telem["gpu_utilization_pct"],
        "gpu_temperature_c": telem["gpu_temperature_c"],
        "gpu_power_draw_w": telem["gpu_power_draw_w"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile DistilRoBERTa downstream training on GPU.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "stage4.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ds_dir = REPO_ROOT / cfg["inputs"]["downstream_dir"]
    report_dir = REPO_ROOT / cfg["outputs"]["report_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_distilroberta_tokenizer(cfg["model"]["encoder_checkpoint"], add_prefix_space=True)
    pad_id = int(tokenizer.pad_token_id)

    print(f"[gpu_profile] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    train_ds = DownstreamCausalityDataset(train_items, include_labels=True)
    dev_ds = DownstreamCausalityDataset(dev_items, include_labels=True)

    p_cfg = cfg["profiling"]
    rows: List[Dict] = []

    for mbs in p_cfg["microbatch_sizes"]:
        # 1. Ordinary dynamic padding
        r_dyn = _profile_one_setting(
            train_ds=train_ds,
            pad_token_id=pad_id,
            encoder_checkpoint=cfg["model"]["encoder_checkpoint"],
            microbatch_size=int(mbs),
            length_grouped=False,
            fp16=bool(p_cfg["fp16"]),
            warmup_steps=int(p_cfg["warmup_steps"]),
            measure_steps=int(p_cfg["measure_steps"]),
            seed=int(p_cfg["seed"]),
            device=device,
            pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
        )
        rows.append(r_dyn)
        print(
            f"  [bs={mbs}, dynamic] oom={r_dyn['oom']} VRAM={r_dyn['peak_allocated_mb']}/{r_dyn['peak_reserved_mb']}MB "
            f"win/s={r_dyn['windows_per_second']} pairs/s={r_dyn['pairs_per_second']} pad_ovh={r_dyn['padding_overhead_pct']}% temp={r_dyn['gpu_temperature_c']}C"
        )

        # 2. Deterministic length-grouped batching
        if p_cfg.get("test_length_grouped", True):
            r_lg = _profile_one_setting(
                train_ds=train_ds,
                pad_token_id=pad_id,
                encoder_checkpoint=cfg["model"]["encoder_checkpoint"],
                microbatch_size=int(mbs),
                length_grouped=True,
                fp16=bool(p_cfg["fp16"]),
                warmup_steps=int(p_cfg["warmup_steps"]),
                measure_steps=int(p_cfg["measure_steps"]),
                seed=int(p_cfg["seed"]),
                device=device,
                pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
            )
            rows.append(r_lg)
            print(
                f"  [bs={mbs}, length_grouped] oom={r_lg['oom']} VRAM={r_lg['peak_allocated_mb']}/{r_lg['peak_reserved_mb']}MB "
                f"win/s={r_lg['windows_per_second']} pairs/s={r_lg['pairs_per_second']} pad_ovh={r_lg['padding_overhead_pct']}% temp={r_lg['gpu_temperature_c']}C"
            )

    # 3. Worst-case pair-dense stress test at bs=4 and bs=8
    if p_cfg.get("test_dense_stress_batch", True):
        for mbs in (4, 8):
            r_st = _profile_one_setting(
                train_ds=train_ds,
                pad_token_id=pad_id,
                encoder_checkpoint=cfg["model"]["encoder_checkpoint"],
                microbatch_size=mbs,
                length_grouped=False,
                fp16=bool(p_cfg["fp16"]),
                warmup_steps=1,
                measure_steps=3,
                seed=int(p_cfg["seed"]),
                device=device,
                pair_chunk_size=int(cfg["model"]["pair_chunk_size"]),
                stress_dense_only=True,
            )
            rows.append(r_st)
            print(
                f"  [bs={mbs}, dense_stress] oom={r_st['oom']} VRAM={r_st['peak_allocated_mb']}/{r_st['peak_reserved_mb']}MB "
                f"win/s={r_st['windows_per_second']} pairs/s={r_st['pairs_per_second']}"
            )

    # 4. Measure internal_dev evaluation runtime (bs=8, fp16)
    model_eval = EventCausalityClassifier(
        encoder_checkpoint=cfg["model"]["encoder_checkpoint"],
        mlp_hidden_size=256,
        freeze_encoder=True,
        pretrained=True,
    ).to(device)
    dev_preds, dev_eval_sec = predict_on_dataset(
        model_eval, dev_ds, pad_token_id=pad_id, device=device, batch_size=8, fp16=bool(p_cfg["fp16"])
    )
    print(f"  [internal_dev eval, bs=8, fp16] {len(dev_ds)} windows ({len(dev_preds):,} pairs) in {dev_eval_sec:.2f}s")
    del model_eval
    if device.type == "cuda":
        torch.cuda.empty_cache()

    csv_path = report_dir / "gpu_profiling.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # Projections based on bs=4 length-grouped throughput (explicitly marked provisional projections!)
    ref_row = next(
        (r for r in rows if r["microbatch_size"] == 4 and r["batching_mode"] == "length_grouped" and not r["oom"]),
        next(r for r in rows if not r["oom"]),
    )
    wps = max(1e-6, ref_row["windows_per_second"])
    proj_e2e_epoch_sec = (len(train_ds) / wps) + dev_eval_sec
    proj_e2e_5ep_min = (proj_e2e_epoch_sec * 5) / 60.0

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "vram_total_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1) if device.type == "cuda" else 0.0,
        "internal_dev_eval_seconds_bs8_fp16": round(dev_eval_sec, 3),
        "profiling_rows": rows,
        "provisional_projections_from_bs4_length_grouped": {
            "reference_windows_per_second": wps,
            "projected_1_e2e_epoch_seconds": round(proj_e2e_epoch_sec, 1),
            "projected_1_e2e_5epoch_run_minutes": round(proj_e2e_5ep_min, 2),
            "projected_3_m0_seeds_minutes": round(proj_e2e_5ep_min * 3, 2),
            "projected_15_downstream_runs_minutes": round(proj_e2e_5ep_min * 15, 2),
            "note": "Projections extrapolated from 10-step pilot; actual full-run wall-clock times measured separately in train_downstream.py.",
        },
    }
    (report_dir / "gpu_profiling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[gpu_profile] Saved {csv_path} and gpu_profiling_summary.json")


if __name__ == "__main__":
    main()
