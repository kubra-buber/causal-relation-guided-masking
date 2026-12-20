"""Standalone CLI to run a single matched-budget intermediate MLM condition (M1-M4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.collator import load_fixed_eval_mlm_masks
from src.dataset import load_parsed_documents
from src.masking import MAIN_METHODS, build_shuffled_map_from_parsed_docs
from src.mlm_trainer import (
    MLMTrainConfig,
    build_dev_target_strata_lookup,
    compute_file_sha256,
    load_train_windows_jsonl,
    train_intermediate_mlm,
    verify_checkpoint_and_downstream_transfer,
)
from src.tokenization import load_distilroberta_tokenizer


def build_config_from_yaml(raw_cfg: dict, method: str, seed: int, max_updates: int | None = None) -> MLMTrainConfig:
    tcfg = raw_cfg["training"]
    mcfg = raw_cfg["masking"]
    modcfg = raw_cfg["model"]
    return MLMTrainConfig(
        method=method,
        base_checkpoint=str(modcfg["base_checkpoint"]),
        seed=int(seed),
        max_length=int(modcfg["max_length"]),
        mlm_rate=float(mcfg["mlm_rate"]),
        event_budget_cap=float(mcfg["event_budget_cap"]),
        share_non_event_samples=bool(mcfg["share_non_event_samples"]),
        mask_prob=float(mcfg["corruption"]["mask_prob"]),
        random_prob=float(mcfg["corruption"]["random_prob"]),
        keep_prob=float(mcfg["corruption"]["keep_prob"]),
        microbatch_size=int(tcfg["microbatch_size"]),
        grad_accum_steps=int(tcfg["grad_accum_steps"]),
        eval_batch_size=int(tcfg["eval_batch_size"]),
        use_length_grouped_batching=bool(tcfg["use_length_grouped_batching"]),
        length_group_pool_multiplier=int(tcfg["length_group_pool_multiplier"]),
        lr=float(tcfg["lr"]),
        weight_decay=float(tcfg["weight_decay"]),
        warmup_ratio=float(tcfg["warmup_ratio"]),
        scheduler=str(tcfg["scheduler"]),
        max_grad_norm=float(tcfg["max_grad_norm"]),
        fp16=bool(tcfg["fp16"]),
        amp_init_scale=float(tcfg.get("amp_init_scale", 1024.0)),
        gradient_checkpointing=bool(modcfg.get("gradient_checkpointing", False)),
        max_updates=int(max_updates if max_updates is not None else tcfg["max_updates"]),
        eval_interval=int(tcfg["eval_interval"]),
        save_milestones=bool(tcfg.get("save_milestones", False)),
        max_skipped_updates_allowed=int(tcfg.get("max_skipped_updates_allowed", 10)),
        log_interval=int(tcfg.get("log_interval", 50)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single intermediate MLM condition (M1-M4).")
    parser.add_argument("--config", type=str, default="configs/stage5.yaml")
    parser.add_argument("--method", type=str, required=True, choices=list(MAIN_METHODS))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    args = parser.parse_args()

    raw_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else raw_cfg["training"]["seed"])
    train_cfg = build_config_from_yaml(raw_cfg, method=args.method, seed=seed, max_updates=args.max_updates)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_distilroberta_tokenizer(train_cfg.base_checkpoint)

    train_windows_path = Path(raw_cfg["inputs"]["train_windows_jsonl"])
    train_parsed_path = Path(raw_cfg["inputs"]["train_parsed_jsonl"])
    dev_parsed_path = Path(raw_cfg["inputs"]["internal_dev_parsed_jsonl"])
    dev_masks_path = Path(raw_cfg["inputs"]["internal_dev_fixed_mlm_masks_jsonl"])

    train_windows = load_train_windows_jsonl(train_windows_path)
    fixed_eval_records = load_fixed_eval_mlm_masks(dev_masks_path)
    dev_strata_lookup = build_dev_target_strata_lookup(
        dev_parsed_path, tokenizer, max_length=train_cfg.max_length
    )

    shuffled_map = None
    if args.method == "M4":
        train_docs = load_parsed_documents(train_parsed_path)
        shuffled_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)

    dataset_hashes = {
        "train_windows_sha256": compute_file_sha256(train_windows_path),
        "train_parsed_sha256": compute_file_sha256(train_parsed_path),
        "internal_dev_fixed_mlm_masks_sha256": compute_file_sha256(dev_masks_path),
    }

    ckpt_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir
        else Path(raw_cfg["outputs"]["checkpoints_dir"]) / args.method / f"seed{seed}"
    )

    res = train_intermediate_mlm(
        cfg=train_cfg,
        train_windows=train_windows,
        tokenizer=tokenizer,
        fixed_eval_records=fixed_eval_records,
        device=device,
        shuffled_causal_map=shuffled_map,
        dev_strata_lookup=dev_strata_lookup,
        checkpoint_dir=ckpt_dir,
        dataset_hashes=dataset_hashes,
        resume_from_dir=Path(args.resume_from) if args.resume_from else None,
    )
    transfer_check = verify_checkpoint_and_downstream_transfer(
        checkpoint_dir=ckpt_dir,
        sample_records=fixed_eval_records,
        pad_token_id=int(tokenizer.pad_token_id),
        device=device,
    )
    print(f"[train_mlm] Finished {args.method} seed={seed} -> {ckpt_dir}")
    print(f"[train_mlm] Transfer check: {json.dumps(transfer_check)}")


if __name__ == "__main__":
    main()
