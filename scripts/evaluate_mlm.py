"""Standalone CLI to evaluate an MLM checkpoint on the frozen internal_dev fixed MLM masks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from transformers import AutoModelForMaskedLM

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.collator import load_fixed_eval_mlm_masks
from src.mlm_trainer import build_dev_target_strata_lookup, evaluate_fixed_mlm_masks
from src.tokenization import load_distilroberta_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an MLM checkpoint on fixed internal_dev masks.")
    parser.add_argument("--checkpoint", type=str, required=True, help="HF checkpoint name or local directory.")
    parser.add_argument("--config", type=str, default="configs/stage5.yaml")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-stratify", action="store_true")
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_distilroberta_tokenizer(cfg["model"]["base_checkpoint"])
    fixed_eval_records = load_fixed_eval_mlm_masks(
        Path(cfg["inputs"]["internal_dev_fixed_mlm_masks_jsonl"])
    )
    strata_lookup = (
        None
        if args.no_stratify
        else build_dev_target_strata_lookup(
            Path(cfg["inputs"]["internal_dev_parsed_jsonl"]),
            tokenizer,
            max_length=int(cfg["model"]["max_length"]),
        )
    )

    model = AutoModelForMaskedLM.from_pretrained(args.checkpoint).to(device)
    res = evaluate_fixed_mlm_masks(
        model=model,
        fixed_eval_records=fixed_eval_records,
        pad_token_id=int(tokenizer.pad_token_id),
        device=device,
        batch_size=args.batch_size,
        fp16=bool(cfg["training"]["fp16"]),
        dev_strata_lookup=strata_lookup,
    )
    res["checkpoint"] = args.checkpoint
    print(
        f"[eval_mlm] ckpt={args.checkpoint} | CE={res['mean_ce']:.4f} "
        f"acc={res['accuracy']*100:.2f}% ppl={res['masked_token_perplexity']:.2f} "
        f"(targets={res['num_targets']}, {res['eval_seconds']:.2f}s)"
    )
    if res.get("stratified"):
        for sname, svals in res["stratified"].items():
            print(
                f"  stratum={sname:22s} n={svals['num_targets']:5d} | "
                f"CE={svals['mean_ce']:.4f} acc={svals['accuracy']*100:.2f}% "
                f"ppl={svals['masked_token_perplexity']:.2f}"
            )
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
