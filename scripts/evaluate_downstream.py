#!/usr/bin/env python3
"""Reusable standalone evaluator for any saved Stage 4+ EventCausalityClassifier checkpoint.

Defaults strictly to ``internal_dev``. Evaluating on ``held_out_eval`` requires passing
``--allow-held-out`` explicitly (blocked by default during Stages 4-5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_parsed_documents
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    compute_direction_stratified_recall_and_error_analysis,
    predict_on_dataset,
    save_predictions_jsonl,
)
from src.evaluation import (
    evaluate_event_level_predictions,
    evaluate_mention_level_predictions,
)
from src.tokenization import load_distilroberta_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved EventCausalityClassifier checkpoint.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--downstream-dir", type=Path, default=REPO_ROOT / "data/processed/downstream")
    parser.add_argument("--split", type=str, default="internal_dev", choices=["internal_dev", "held_out_eval"])
    parser.add_argument("--allow-held-out", action="store_true", help="Explicitly unlock held_out_eval.")
    parser.add_argument("--threshold", type=float, default=None, help="Override checkpoint best_threshold.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true", default=True)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--save-metrics", type=Path, default=None)
    args = parser.parse_args()

    if args.split == "held_out_eval" and not args.allow_held_out:
        raise RuntimeError(
            "Refusing to evaluate on held_out_eval without explicit --allow-held-out flag!"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, extra = EventCausalityClassifier.load_checkpoint(args.checkpoint_dir, device=device)
    tokenizer = load_distilroberta_tokenizer(model.model_config.encoder_checkpoint, add_prefix_space=True)

    items = load_downstream_jsonl_items(
        args.downstream_dir / f"{args.split}_windows.jsonl",
        args.downstream_dir / f"{args.split}_labels.jsonl",
    )
    ds = DownstreamCausalityDataset(items, include_labels=True)
    gold_pairs = load_gold_event_pairs(args.downstream_dir / f"{args.split}_gold_event_pairs.jsonl")

    preds, eval_sec = predict_on_dataset(
        model, ds, pad_token_id=int(tokenizer.pad_token_id), device=device, batch_size=args.batch_size, fp16=args.fp16
    )
    thr = float(args.threshold) if args.threshold is not None else float(extra.get("best_threshold", 0.50))

    eval_def = evaluate_event_level_predictions(preds, gold_pairs, threshold=0.50, aggregation="mean_logit")
    eval_thr = evaluate_event_level_predictions(preds, gold_pairs, threshold=thr, aggregation="mean_logit")
    mp_thr = evaluate_mention_level_predictions(preds, threshold=thr)

    result = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "split": args.split,
        "eval_seconds": round(eval_sec, 3),
        "threshold_used": thr,
        "eval_default_050": eval_def,
        "eval_selected_threshold": eval_thr,
        "mention_eval_selected_threshold": mp_thr,
    }

    parsed_path = REPO_ROOT / f"data/processed/{args.split}_parsed.jsonl"
    if parsed_path.exists():
        parsed_docs = load_parsed_documents(parsed_path)
        result["direction_and_error_analysis"] = compute_direction_stratified_recall_and_error_analysis(
            preds, gold_pairs, parsed_docs, threshold=thr, aggregation="mean_logit"
        )

    if args.save_predictions:
        save_predictions_jsonl(preds, args.save_predictions)
    if args.save_metrics:
        args.save_metrics.parent.mkdir(parents=True, exist_ok=True)
        args.save_metrics.write_text(json.dumps(result, indent=2), encoding="utf-8")

    e2e = eval_thr["end_to_end"]
    print(
        f"[eval:{args.split}] ckpt={args.checkpoint_dir} thr={thr:.3f} | "
        f"E2E P={e2e['precision']*100:.2f}% R={e2e['recall']*100:.2f}% F1={e2e['f1']*100:.2f}% "
        f"AP={e2e['pr_auc_ap']*100:.2f}% | Cand F1={eval_thr['candidate_restricted']['f1']*100:.2f}% ({eval_sec:.2f}s)"
    )


if __name__ == "__main__":
    main()
