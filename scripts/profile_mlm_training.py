"""Profile real GPU memory, throughput, and stability for Stage 5 intermediate MLM training."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import torch
import yaml
from transformers import AutoModelForMaskedLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.collator import CausalGuidedMLMCollator, load_fixed_eval_mlm_masks
from src.downstream_trainer import query_gpu_telemetry, set_all_seeds
from src.mlm_trainer import (
    build_matched_microbatch_stream,
    compute_mlm_loss_sum,
    evaluate_fixed_mlm_masks,
    load_train_windows_jsonl,
    verify_mlm_model_initialization,
)
from src.tokenization import load_distilroberta_tokenizer


def _benchmark_one_setting(
    train_windows,
    tokenizer,
    base_checkpoint: str,
    microbatch_size: int,
    batching_mode: str,
    warmup_steps: int,
    measure_steps: int,
    fp16: bool,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    set_all_seeds(seed)
    model = AutoModelForMaskedLM.from_pretrained(base_checkpoint).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    use_amp = bool(fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_amp)

    collator = CausalGuidedMLMCollator(
        tokenizer=tokenizer,
        method="M3",
        mlm_rate=0.15,
        event_budget_cap=0.25,
        base_seed=seed,
        exposure_id=0,
        record_diagnostics=False,
        return_diagnostics=False,
    )

    total_steps = warmup_steps + measure_steps
    seq_lengths = [len(w.input_ids) for w in train_windows]

    if batching_mode == "long_window_stress":
        # Pack the longest L=512 windows together to stress-test peak vocab-projection memory
        longest_indices = sorted(range(len(train_windows)), key=lambda i: (-seq_lengths[i], i))
        batches = []
        for s in range(total_steps):
            start = (s * microbatch_size) % max(1, len(longest_indices) - microbatch_size)
            batches.append((0, longest_indices[start : start + microbatch_size]))
    else:
        batches = build_matched_microbatch_stream(
            seq_lengths=seq_lengths,
            microbatch_size=microbatch_size,
            seed=seed,
            num_microbatches_needed=total_steps,
            use_length_grouped=(batching_mode == "length_grouped"),
        )

    oom = False
    nonfinite_skips = 0
    fwd_bwd_times: List[float] = []
    opt_times: List[float] = []
    measured_windows = 0
    measured_padded_tokens = 0
    measured_nonpad_tokens = 0
    measured_eligible_tokens = 0
    measured_targets = 0

    try:
        for step_idx, (ep, win_indices) in enumerate(batches):
            mb_wins = [train_windows[i] for i in win_indices]
            collator.set_epoch(ep)
            raw_mb = collator(mb_wins)
            input_ids = raw_mb["input_ids"].to(device, non_blocking=True)
            attention_mask = raw_mb["attention_mask"].to(device, non_blocking=True)
            labels = raw_mb["labels"].to(device, non_blocking=True)

            if step_idx == warmup_steps and device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss_sum, n_targets = compute_mlm_loss_sum(model, input_ids, attention_mask, labels)
            loss = loss_sum / float(max(1, n_targets))
            scaler.scale(loss).backward()

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            prev_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if use_amp and scaler.get_scale() < prev_scale:
                nonfinite_skips += 1

            if device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()

            if step_idx >= warmup_steps:
                fwd_bwd_times.append(t1 - t0)
                opt_times.append(t2 - t1)
                measured_windows += len(mb_wins)
                measured_padded_tokens += int(input_ids.numel())
                measured_nonpad_tokens += int(attention_mask.sum().item())
                measured_eligible_tokens += sum(len(w.eligible_positions) for w in mb_wins)
                measured_targets += n_targets
    except torch.cuda.OutOfMemoryError:
        oom = True

    telem = query_gpu_telemetry()
    peak_alloc_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        if (device.type == "cuda" and not oom)
        else 0.0
    )
    peak_res_mb = (
        round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
        if (device.type == "cuda" and not oom)
        else 0.0
    )

    del model, optimizer, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if oom or not fwd_bwd_times:
        return {
            "microbatch_size": microbatch_size,
            "batching_mode": batching_mode,
            "fp16": fp16,
            "measured_steps": 0,
            "oom": True,
            "nonfinite_skips": nonfinite_skips,
            "peak_allocated_mb": peak_alloc_mb,
            "peak_reserved_mb": peak_res_mb,
            "mean_fwd_bwd_ms": 0.0,
            "mean_opt_step_ms": 0.0,
            "windows_per_second": 0.0,
            "eligible_tokens_per_second": 0.0,
            "targets_per_second": 0.0,
            "padding_overhead_pct": 0.0,
            "gpu_utilization_pct": telem["gpu_utilization_pct"],
            "gpu_temperature_c": telem["gpu_temperature_c"],
            "gpu_power_draw_w": telem["gpu_power_draw_w"],
        }

    total_sec = sum(fwd_bwd_times) + sum(opt_times)
    pad_overhead = 100.0 * (1.0 - measured_nonpad_tokens / max(1, measured_padded_tokens))
    return {
        "microbatch_size": microbatch_size,
        "batching_mode": batching_mode,
        "fp16": fp16,
        "measured_steps": len(fwd_bwd_times),
        "oom": False,
        "nonfinite_skips": nonfinite_skips,
        "peak_allocated_mb": peak_alloc_mb,
        "peak_reserved_mb": peak_res_mb,
        "mean_fwd_bwd_ms": round(1000.0 * sum(fwd_bwd_times) / len(fwd_bwd_times), 2),
        "mean_opt_step_ms": round(1000.0 * sum(opt_times) / len(opt_times), 2),
        "windows_per_second": round(measured_windows / total_sec, 2),
        "eligible_tokens_per_second": round(measured_eligible_tokens / total_sec, 1),
        "targets_per_second": round(measured_targets / total_sec, 1),
        "padding_overhead_pct": round(pad_overhead, 2),
        "gpu_utilization_pct": telem["gpu_utilization_pct"],
        "gpu_temperature_c": telem["gpu_temperature_c"],
        "gpu_power_draw_w": telem["gpu_power_draw_w"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 MLM GPU profiling.")
    parser.add_argument("--config", type=str, default="configs/stage5.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_total_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1)
        if device.type == "cuda"
        else 0.0
    )

    base_ckpt = cfg["model"]["base_checkpoint"]
    tokenizer = load_distilroberta_tokenizer(base_ckpt)
    train_windows = load_train_windows_jsonl(Path(cfg["inputs"]["train_windows_jsonl"]))
    fixed_eval_records = load_fixed_eval_mlm_masks(
        Path(cfg["inputs"]["internal_dev_fixed_mlm_masks_jsonl"])
    )

    # Verify model init once and time fixed-validation eval
    init_model = AutoModelForMaskedLM.from_pretrained(base_ckpt).to(device)
    init_info = verify_mlm_model_initialization(
        init_model, tokenizer, max_length=int(cfg["model"]["max_length"])
    )
    val_eval = evaluate_fixed_mlm_masks(
        model=init_model,
        fixed_eval_records=fixed_eval_records,
        pad_token_id=int(tokenizer.pad_token_id),
        device=device,
        batch_size=int(cfg["training"]["eval_batch_size"]),
        fp16=bool(cfg["profiling"]["fp16"]),
    )
    del init_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[profile_mlm] Device: {device_name} ({vram_total_mb:.1f} MB VRAM)")
    print(
        f"[profile_mlm] Fixed internal_dev eval ({val_eval['num_windows']} win, "
        f"{val_eval['num_targets']} targets): {val_eval['eval_seconds']:.3f}s "
        f"(M0 CE={val_eval['mean_ce']:.4f}, acc={val_eval['accuracy']*100:.2f}%)"
    )

    prof = cfg["profiling"]
    rows: List[Dict[str, object]] = []
    for bs in prof["microbatch_sizes"]:
        for mode in ("dynamic_shuffle", "length_grouped"):
            row = _benchmark_one_setting(
                train_windows=train_windows,
                tokenizer=tokenizer,
                base_checkpoint=base_ckpt,
                microbatch_size=int(bs),
                batching_mode=mode,
                warmup_steps=int(prof["warmup_steps"]),
                measure_steps=int(prof["measure_steps"]),
                fp16=bool(prof["fp16"]),
                seed=int(prof["seed"]),
                device=device,
            )
            rows.append(row)
            status = "OOM" if row["oom"] else (
                f"VRAM={row['peak_allocated_mb']:.0f}/{row['peak_reserved_mb']:.0f}MB "
                f"win/s={row['windows_per_second']:.1f} tok/s={row['eligible_tokens_per_second']:.0f} "
                f"tgt/s={row['targets_per_second']:.0f} pad={row['padding_overhead_pct']:.1f}% "
                f"temp={row['gpu_temperature_c']}C pwr={row['gpu_power_draw_w']}W skips={row['nonfinite_skips']}"
            )
            print(f"  bs={bs:2d} mode={mode:18s} | {status}")

    if prof.get("test_long_window_stress", True):
        for bs in (4, 8, 16):
            row = _benchmark_one_setting(
                train_windows=train_windows,
                tokenizer=tokenizer,
                base_checkpoint=base_ckpt,
                microbatch_size=bs,
                batching_mode="long_window_stress",
                warmup_steps=2,
                measure_steps=4,
                fp16=bool(prof["fp16"]),
                seed=int(prof["seed"]),
                device=device,
            )
            rows.append(row)
            status = "OOM" if row["oom"] else (
                f"VRAM={row['peak_allocated_mb']:.0f}/{row['peak_reserved_mb']:.0f}MB "
                f"win/s={row['windows_per_second']:.1f} tgt/s={row['targets_per_second']:.0f} "
                f"pad={row['padding_overhead_pct']:.1f}% temp={row['gpu_temperature_c']}C"
            )
            print(f"  bs={bs:2d} mode={'long_window_stress':18s} | {status}")

    out_dir = Path(cfg["outputs"]["report_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "gpu_profiling.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "device_name": device_name,
        "vram_total_mb": vram_total_mb,
        "init_verification": init_info,
        "fixed_dev_eval_baseline_m0": val_eval,
        "profiling_rows": rows,
    }
    (out_dir / "gpu_profiling_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[profile_mlm] Saved {csv_path} and gpu_profiling_summary.json")


if __name__ == "__main__":
    main()
