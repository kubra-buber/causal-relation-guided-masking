"""Stage 10 locked held-out evaluation engine, paired bootstrap, Holm-Bonferroni, and error analysis.

Strictly enforces the locked Stage 9B protocol:
  - No retraining, no threshold recalibration, no checkpoint re-selection.
  - Verifies split disjointness, held-out file hashes, all 18 MLM checkpoint hashes, and all
    84 downstream checkpoint hashes + exact development thresholds BEFORE accessing held_out_eval.
  - Remaps remote staging prefixes (e.g. ``/dev/shm/cmpe586_kubra/``) in memory when loading
    ``model_config.json`` so saved checkpoint files and hashes remain 100% untouched on disk.
  - Saves complete event-level predictions per checkpoint so all statistics and error analyses
    run without repeating model inference.
"""

from __future__ import annotations

import csv
import gc
import gzip
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from src.dataset import ParsedDocument, load_parsed_documents
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    GoldEventPair,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import predict_on_dataset, query_gpu_telemetry
from src.evaluation import (
    EventPairPrediction,
    MentionPairPrediction,
    _compute_binary_metrics_from_counts,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
    sigmoid,
)
from src.mlm_trainer import compute_state_dict_sha256
from src.stage6_analysis import (
    _prepare_fast_ap_arrays,
    _weighted_exact_ap,
    compute_directional_discrimination,
    compute_overlapping_and_waterfall_fn_analysis,
    compute_participant_group_fpr_and_matched_edge_metrics,
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_encoder_checkpoint_path(
    raw_encoder_checkpoint: str,
    repo_root: Path,
    remote_staging_prefixes: Sequence[str] = ("/dev/shm/cmpe586_kubra/",),
) -> str:
    """Resolve an encoder_checkpoint string from model_config.json without mutating files on disk.

    Handles:
      - HuggingFace hub IDs (e.g. ``distilroberta-base``) returned unchanged.
      - Remote staging paths (e.g. ``/dev/shm/cmpe586_kubra/checkpoints/...``) remapped to ``repo_root``.
      - Repo-relative paths resolved against ``repo_root``.
      - Existing absolute paths returned directly.
    """
    raw = str(raw_encoder_checkpoint).strip()
    if raw == "distilroberta-base":
        return raw

    for prefix in remote_staging_prefixes:
        norm_prefix = prefix.rstrip("/") + "/"
        if raw.startswith(norm_prefix):
            rel = raw[len(norm_prefix) :]
            mapped = (repo_root / rel).resolve()
            if not mapped.exists():
                raise FileNotFoundError(
                    f"Remapped encoder checkpoint does not exist: {raw!r} -> {mapped}"
                )
            return str(mapped)

    p = Path(raw)
    if p.is_absolute():
        if not p.exists():
            raise FileNotFoundError(f"Absolute encoder checkpoint path does not exist: {p}")
        return str(p)

    rel_p = (repo_root / p).resolve()
    if rel_p.exists():
        return str(rel_p)
    return raw


def _compute_encoder_backbone_sha256(module: torch.nn.Module) -> str:
    """Hash encoder state_dict excluding unused RoBERTa pooler.* keys (matching AutoModelForMaskedLM.roberta)."""
    h = hashlib.sha256()
    sd = module.state_dict()
    for name in sorted(sd.keys()):
        if name.startswith("pooler."):
            continue
        tensor = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()


def load_locked_stage10_checkpoint(
    ckpt_dir: Path,
    repo_root: Path,
    device: torch.device | str = "cpu",
    remote_staging_prefixes: Sequence[str] = ("/dev/shm/cmpe586_kubra/",),
    expected_checkpoint_sha256: Optional[str] = None,
    expected_encoder_sha256: Optional[str] = None,
) -> Tuple[EventCausalityClassifier, Dict[str, object], Dict[str, object]]:
    """Load a locked Stage 10 downstream checkpoint with strict hash & encoder verification.

    Never writes to or modifies ``ckpt_dir``.
    """
    cfg_path = ckpt_dir / "model_config.json"
    state_path = ckpt_dir / "model_state.pt"
    if not cfg_path.exists() or not state_path.exists():
        raise FileNotFoundError(f"Incomplete checkpoint directory: {ckpt_dir}")

    if expected_checkpoint_sha256 is not None:
        actual_sha = sha256_file(state_path)
        if actual_sha != expected_checkpoint_sha256:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {state_path}: "
                f"expected {expected_checkpoint_sha256}, got {actual_sha}"
            )

    cfg_payload = json.loads(cfg_path.read_text(encoding="utf-8"))
    extra = cfg_payload.pop("extra_metadata", {})
    raw_enc = str(cfg_payload["encoder_checkpoint"])
    resolved_enc = resolve_encoder_checkpoint_path(
        raw_enc, repo_root=repo_root, remote_staging_prefixes=remote_staging_prefixes
    )

    state_bundle = torch.load(state_path, map_location="cpu", weights_only=True)
    full_state = bool(state_bundle.get("full_state", True))

    model = EventCausalityClassifier(
        encoder_checkpoint=resolved_enc,
        mlp_hidden_size=int(cfg_payload["mlp_hidden_size"]),
        mlp_dropout=float(cfg_payload["mlp_dropout"]),
        freeze_encoder=bool(cfg_payload["freeze_encoder"]),
        pair_chunk_size=int(cfg_payload["pair_chunk_size"]),
        pair_head_grad_checkpoint=bool(cfg_payload.get("pair_head_grad_checkpoint", False)),
        encoder_gradient_checkpointing=bool(cfg_payload.get("encoder_gradient_checkpointing", False)),
        pretrained=(not full_state),
        pair_representation=str(cfg_payload.get("pair_representation", "concat")),
    )
    if full_state:
        model.load_state_dict(state_bundle["model_state_dict"], strict=True)
    else:
        if expected_encoder_sha256 is not None:
            actual_enc_sha = _compute_encoder_backbone_sha256(model.encoder)
            if actual_enc_sha != expected_encoder_sha256:
                raise ValueError(
                    f"Frozen encoder SHA-256 mismatch for {ckpt_dir} (encoder={resolved_enc}): "
                    f"expected {expected_encoder_sha256}, got {actual_enc_sha}"
                )
        model.pair_head.load_state_dict(state_bundle["pair_head_state_dict"], strict=True)

    model.to(device)
    model.eval()
    load_info = {
        "raw_encoder_checkpoint": raw_enc,
        "resolved_encoder_checkpoint": resolved_enc,
        "remapped": raw_enc != resolved_enc,
        "full_state": full_state,
    }
    return model, extra, load_info


def load_locked_checkpoint_registry(
    repo_root: Path,
    stage9b_downstream_csv: Path,
    stage9b_manifest_json: Path,
) -> Tuple[List[Dict[str, object]], Dict[str, Dict[str, object]]]:
    """Load the 84 locked downstream checkpoint entries and 18 MLM entries from Stage 9B artifacts."""
    manifest = json.loads(stage9b_manifest_json.read_text(encoding="utf-8"))
    mlm_manifest: Dict[str, Dict[str, object]] = manifest["mlm_checkpoints"]
    ds_manifest: Dict[str, Dict[str, object]] = manifest["downstream_checkpoints"]

    entries: List[Dict[str, object]] = []
    with stage9b_downstream_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            mode = str(r["mode"])
            rtag = str(r["readout_tag"])
            cond = str(r["condition"])
            seed = int(r["seed"])
            run_key = f"{mode}_{rtag}_{cond}_s{seed}"
            mlm_key = f"{cond}_s{seed}" if cond != "M0" else None
            expected_enc_sha = (
                str(mlm_manifest[mlm_key]["encoder_state_sha256"])
                if (mlm_key is not None and mlm_key in mlm_manifest)
                else None
            )
            entries.append(
                {
                    "run_key": run_key,
                    "mode": mode,
                    "readout_tag": rtag,
                    "pair_representation": str(r["pair_representation"]),
                    "mlp_hidden_size": int(r["mlp_hidden_size"]),
                    "condition": cond,
                    "seed": seed,
                    "best_epoch": int(r["best_epoch"]),
                    "threshold": float(r["threshold"]),
                    "checkpoint_dir": str(r["checkpoint_dir"]),
                    "checkpoint_sha256": str(r["checkpoint_sha256"]),
                    "manifest_sha256": str(ds_manifest[run_key]["checkpoint_sha256"])
                    if run_key in ds_manifest
                    else None,
                    "expected_encoder_sha256": expected_enc_sha,
                    "dev_e2e_f1": float(r["e2e_f1"]),
                    "dev_e2e_ap": float(r["e2e_ap"]),
                    "dev_e2e_precision": float(r["e2e_precision"]),
                    "dev_e2e_recall": float(r["e2e_recall"]),
                }
            )
    entries.sort(key=lambda x: (x["mode"], x["readout_tag"], x["condition"], int(x["seed"])))
    return entries, mlm_manifest


def verify_stage10_prerequisites(
    cfg: Dict[str, object],
    repo_root: Path,
    verify_mlm_encoder_hashes: bool = True,
) -> Dict[str, object]:
    """Run complete pre-access verification BEFORE touching held_out_eval content.

    Checks:
      1. Split disjointness (train, internal_dev, held_out_eval) and exact document counts.
      2. Held-out raw file SHA-256 hashes against data/processed/downstream/manifest.json.
      3. All 84 downstream checkpoints: existence, SHA-256 vs CSV & manifest, exact best_epoch,
         exact unrounded best_threshold, architecture flags, and resolvable encoder path.
      4. All 18 MLM checkpoints: existence and (optionally) reloaded encoder state SHA-256.
    """
    t0 = time.perf_counter()
    inputs = cfg["inputs"]
    lp = cfg["locked_protocol"]
    remote_prefixes = list(lp.get("remote_staging_prefixes", []))

    # 1. Split disjointness
    split_manifest = json.loads((repo_root / inputs["split_manifest_json"]).read_text(encoding="utf-8"))
    splits = split_manifest["splits"]
    s_train = set(splits["train"])
    s_dev = set(splits["internal_dev"])
    s_held = set(splits["held_out_eval"])
    overlap_td = len(s_train & s_dev)
    overlap_th = len(s_train & s_held)
    overlap_dh = len(s_dev & s_held)
    split_check = {
        "train_docs": len(s_train),
        "internal_dev_docs": len(s_dev),
        "held_out_eval_docs": len(s_held),
        "train_unique_match": len(s_train) == len(splits["train"]),
        "dev_unique_match": len(s_dev) == len(splits["internal_dev"]),
        "held_out_unique_match": len(s_held) == len(splits["held_out_eval"]),
        "overlap_train_dev": overlap_td,
        "overlap_train_held_out": overlap_th,
        "overlap_dev_held_out": overlap_dh,
        "passed": (
            overlap_td == 0
            and overlap_th == 0
            and overlap_dh == 0
            and len(s_train) == len(splits["train"])
            and len(s_dev) == len(splits["internal_dev"])
            and len(s_held) == len(splits["held_out_eval"])
        ),
    }

    # 2. Held-out file SHA-256 verification against manifest (hashes only — no content reading)
    ds_manifest = json.loads((repo_root / inputs["downstream_manifest_json"]).read_text(encoding="utf-8"))
    ho_expected = ds_manifest["splits"]["held_out_eval"]
    ho_si = ho_expected["structural_integrity"]
    ho_fmeta = ho_expected["files"]
    ho_files = {
        "held_out_eval_windows.jsonl": (
            repo_root / inputs["held_out_windows_jsonl"],
            ho_fmeta["windows_file"]["sha256"],
        ),
        "held_out_eval_labels.jsonl": (
            repo_root / inputs["held_out_labels_jsonl"],
            ho_fmeta["labels_file"]["sha256"],
        ),
        "held_out_eval_gold_event_pairs.jsonl": (
            repo_root / inputs["held_out_gold_event_pairs_jsonl"],
            ho_fmeta["gold_event_pairs_file"]["sha256"],
        ),
    }
    ho_file_checks: Dict[str, Dict[str, object]] = {}
    ho_all_ok = (repo_root / inputs["held_out_parsed_jsonl"]).exists()
    for fname, (fpath, exp_sha) in ho_files.items():
        exists = fpath.exists()
        act_sha = sha256_file(fpath) if exists else None
        match = exists and (act_sha == exp_sha)
        ho_all_ok = ho_all_ok and match
        ho_file_checks[fname] = {
            "exists": exists,
            "expected_sha256": exp_sha,
            "actual_sha256": act_sha,
            "sha256_match": match,
        }
    ho_file_checks["held_out_eval_parsed.jsonl"] = {
        "exists": (repo_root / inputs["held_out_parsed_jsonl"]).exists(),
        "actual_sha256": sha256_file(repo_root / inputs["held_out_parsed_jsonl"])
        if (repo_root / inputs["held_out_parsed_jsonl"]).exists()
        else None,
    }

    # 3. Downstream 84-checkpoint verification
    entries, mlm_manifest = load_locked_checkpoint_registry(
        repo_root=repo_root,
        stage9b_downstream_csv=repo_root / inputs["stage9b_downstream_csv"],
        stage9b_manifest_json=repo_root / inputs["stage9b_manifest_json"],
    )

    ds_results: List[Dict[str, object]] = []
    ds_failures: List[str] = []
    remapped_count = 0
    for e in entries:
        cdir = repo_root / str(e["checkpoint_dir"])
        st_path = cdir / "model_state.pt"
        cfg_path = cdir / "model_config.json"
        if not st_path.exists() or not cfg_path.exists():
            ds_failures.append(f"{e['run_key']}: missing files in {cdir}")
            continue

        act_sha = sha256_file(st_path)
        sha_csv_ok = act_sha == e["checkpoint_sha256"]
        sha_man_ok = act_sha == e["manifest_sha256"]
        mcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        extra = mcfg.get("extra_metadata", {})
        cfg_epoch = int(extra["best_epoch"])
        cfg_thr = float(extra["best_threshold"])
        epoch_ok = cfg_epoch == int(e["best_epoch"])
        thr_ok = abs(cfg_thr - float(e["threshold"])) < 1e-12
        arch_ok = (
            str(mcfg.get("pair_representation", "concat")) == str(e["pair_representation"])
            and int(mcfg["mlp_hidden_size"]) == int(e["mlp_hidden_size"])
            and bool(mcfg["freeze_encoder"]) == (e["mode"] == "frozen")
        )
        raw_enc = str(mcfg["encoder_checkpoint"])
        try:
            res_enc = resolve_encoder_checkpoint_path(raw_enc, repo_root, remote_prefixes)
            enc_ok = True
            if res_enc != raw_enc:
                remapped_count += 1
        except FileNotFoundError:
            res_enc = ""
            enc_ok = False

        ok = sha_csv_ok and sha_man_ok and epoch_ok and thr_ok and arch_ok and enc_ok
        if not ok:
            ds_failures.append(
                f"{e['run_key']}: sha_csv={sha_csv_ok} sha_man={sha_man_ok} "
                f"epoch={epoch_ok} thr={thr_ok} arch={arch_ok} enc={enc_ok}"
            )
        ds_results.append(
            {
                "run_key": e["run_key"],
                "mode": e["mode"],
                "readout_tag": e["readout_tag"],
                "condition": e["condition"],
                "seed": e["seed"],
                "checkpoint_dir": e["checkpoint_dir"],
                "checkpoint_sha256": act_sha,
                "best_epoch": cfg_epoch,
                "locked_threshold": cfg_thr,
                "raw_encoder_checkpoint": raw_enc,
                "resolved_encoder_checkpoint": res_enc,
                "encoder_path_remapped": res_enc != raw_enc,
                "all_checks_passed": ok,
            }
        )

    # 4. MLM 18-checkpoint verification
    mlm_results: List[Dict[str, object]] = []
    mlm_failures: List[str] = []
    for mkey in sorted(mlm_manifest.keys()):
        mentry = mlm_manifest[mkey]
        mdir = repo_root / str(mentry["checkpoint_dir"])
        exp_sha = str(mentry["encoder_state_sha256"])
        exists = mdir.exists() and (mdir / "config.json").exists()
        act_enc_sha = None
        sha_ok = False
        if exists:
            if verify_mlm_encoder_hashes:
                mlm_mod = AutoModelForMaskedLM.from_pretrained(str(mdir))
                act_enc_sha = compute_state_dict_sha256(mlm_mod.roberta)
                del mlm_mod
                sha_ok = act_enc_sha == exp_sha
            else:
                sha_ok = True
        if not (exists and sha_ok):
            mlm_failures.append(f"{mkey}: exists={exists} sha_ok={sha_ok}")
        mlm_results.append(
            {
                "mlm_key": mkey,
                "condition": mentry["condition"],
                "seed": int(mentry["seed"]),
                "checkpoint_dir": mentry["checkpoint_dir"],
                "exists": exists,
                "expected_encoder_state_sha256": exp_sha,
                "actual_encoder_state_sha256": act_enc_sha,
                "encoder_sha256_match": sha_ok,
            }
        )

    all_passed = (
        bool(split_check["passed"])
        and bool(ho_all_ok)
        and len(entries) == int(lp["expected_checkpoints"])
        and len(ds_failures) == 0
        and len(mlm_manifest) == int(lp["expected_mlm_checkpoints"])
        and len(mlm_failures) == 0
    )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "10",
        "held_out_content_accessed": False,
        "all_checks_passed": all_passed,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "split_integrity": split_check,
        "held_out_file_integrity": {
            "expected_num_docs": int(ho_si["num_docs"]),
            "expected_num_windows": int(ho_si["num_windows"]),
            "expected_num_ordered_mention_pairs": int(ho_si["num_ordered_mention_pairs"]),
            "expected_num_gold_event_pairs": int(ho_fmeta["gold_event_pairs_file"]["num_records"]),
            "all_hashes_matched": ho_all_ok,
            "files": ho_file_checks,
        },
        "downstream_checkpoint_summary": {
            "expected_count": int(lp["expected_checkpoints"]),
            "verified_count": sum(1 for r in ds_results if r["all_checks_passed"]),
            "remapped_remote_encoder_paths": remapped_count,
            "failures": ds_failures,
        },
        "mlm_checkpoint_summary": {
            "expected_count": int(lp["expected_mlm_checkpoints"]),
            "verified_count": sum(1 for r in mlm_results if r["encoder_sha256_match"]),
            "verified_encoder_state_hashes": verify_mlm_encoder_hashes,
            "failures": mlm_failures,
        },
        "discrepancies_resolved_before_access": [
            {
                "id": "threshold_display_rounding",
                "description": (
                    "reports/stage9b/final_evaluation_protocol.md formatted thresholds to 2 decimal "
                    "places in Markdown tables, whereas model_config.json and reports/stage9b/downstream_results.csv "
                    "agree exactly to full floating-point precision across all 84 checkpoints."
                ),
                "resolution": "Use exact unrounded floating-point thresholds from model_config.json / downstream_results.csv.",
            },
            {
                "id": "remote_staging_encoder_path",
                "description": (
                    f"{remapped_count} Stage 9B checkpoints trained on neonmind recorded encoder_checkpoint under "
                    "/dev/shm/cmpe586_kubra/checkpoints/stage9b/mlm/..."
                ),
                "resolution": (
                    "Remap /dev/shm/cmpe586_kubra/ in memory to the local repository root without modifying any "
                    "checkpoint file on disk, and verify every frozen MLM encoder's state SHA-256 at load time."
                ),
            },
        ],
        "mlm_checkpoints": mlm_results,
        "downstream_checkpoints": ds_results,
    }
    return report


def save_event_predictions_gz(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_keys: Set[Tuple[str, str, str]],
    threshold: float,
    out_path: Path,
    default_threshold: float = 0.50,
) -> List[Tuple[str, str, str]]:
    """Atomically write sorted event-level predictions to compressed JSONL.GZ and return sorted keys."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    sorted_keys = sorted(agg_preds.keys())
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=3) as f:
        for key in sorted_keys:
            ep = agg_preds[key]
            f.write(
                json.dumps(
                    {
                        "doc_id": ep.doc_id,
                        "src_event_id": ep.src_event_id,
                        "tgt_event_id": ep.tgt_event_id,
                        "aggregated_logit": ep.aggregated_logit,
                        "probability": ep.probability,
                        "num_mention_pairs": ep.num_mention_pairs,
                        "gold_label": 1 if key in gold_keys else 0,
                        "pred_dev_thr": int(ep.probability >= threshold),
                        "pred_thr05": int(ep.probability >= default_threshold),
                    }
                )
                + "\n"
            )
    os.replace(tmp_path, out_path)
    return sorted_keys


def load_event_predictions_gz(path: Path) -> Dict[Tuple[str, str, str], EventPairPrediction]:
    """Load event-level predictions from a compressed JSONL.GZ file."""
    agg: Dict[Tuple[str, str, str], EventPairPrediction] = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (str(row["doc_id"]), str(row["src_event_id"]), str(row["tgt_event_id"]))
            agg[key] = EventPairPrediction(
                doc_id=key[0],
                src_event_id=key[1],
                tgt_event_id=key[2],
                aggregated_logit=float(row["aggregated_logit"]),
                probability=float(row["probability"]),
                num_mention_pairs=int(row["num_mention_pairs"]),
            )
    return agg


def compute_min_trigger_word_distance(
    doc: ParsedDocument, src_event_id: str, tgt_event_id: str
) -> Tuple[int, int, bool]:
    """Return (min_word_distance, min_sentence_distance, is_forward_first_mention) for an event pair."""
    src_ev = doc.events[src_event_id]
    tgt_ev = doc.events[tgt_event_id]
    min_w = 10**9
    min_s = 10**9
    for ms in src_ev.mentions:
        s0, s1 = ms.doc_word_offset
        for mt in tgt_ev.mentions:
            t0, t1 = mt.doc_word_offset
            if s1 <= t0:
                wdist = t0 - s1
            elif t1 <= s0:
                wdist = s0 - t1
            else:
                wdist = 0
            if wdist < min_w:
                min_w = wdist
            sdist = abs(int(ms.sent_id) - int(mt.sent_id))
            if sdist < min_s:
                min_s = sdist
    src_first = min(m.doc_word_offset[0] for m in src_ev.mentions)
    tgt_first = min(m.doc_word_offset[0] for m in tgt_ev.mentions)
    return int(min_w), int(min_s), bool(src_first < tgt_first)


def build_and_save_candidate_metadata_gz(
    sorted_keys: Sequence[Tuple[str, str, str]],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    out_path: Path,
) -> List[Dict[str, object]]:
    """Build and save shared candidate metadata JSONL.GZ for all unique directed held-out event pairs."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_map = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id): gp for gp in gold_event_pairs}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    rows: List[Dict[str, object]] = []
    with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=3) as f:
        for idx, key in enumerate(sorted_keys):
            did, src_eid, tgt_eid = key
            doc = doc_by_id[did]
            src_ev = doc.events[src_eid]
            tgt_ev = doc.events[tgt_eid]
            wdist, sdist, is_fwd = compute_min_trigger_word_distance(doc, src_eid, tgt_eid)
            gp = gold_map.get(key)
            rec = {
                "candidate_idx": idx,
                "doc_id": did,
                "src_event_id": src_eid,
                "tgt_event_id": tgt_eid,
                "src_trigger_first": src_ev.mentions[0].trigger_word,
                "tgt_trigger_first": tgt_ev.mentions[0].trigger_word,
                "src_is_causal_participant": bool(src_ev.is_causal_participant),
                "tgt_is_causal_participant": bool(tgt_ev.is_causal_participant),
                "min_word_distance": wdist,
                "min_sentence_distance": sdist,
                "is_within_sentence": bool(sdist == 0),
                "is_forward_order": is_fwd,
                "gold_label": 1 if gp is not None else 0,
                "gold_relation_types": list(gp.relation_types) if gp is not None else [],
            }
            rows.append(rec)
            f.write(json.dumps(rec) + "\n")
    os.replace(tmp_path, out_path)
    return rows


def evaluate_locked_event_predictions(
    agg_preds: Dict[Tuple[str, str, str], EventPairPrediction],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    threshold: float,
    default_threshold: float = 0.50,
    distance_bins: Sequence[Tuple[str, int, int]] = (
        ("near_0_15", 0, 15),
        ("mid_16_60", 16, 60),
        ("far_61_plus", 61, 1000000),
    ),
) -> Dict[str, object]:
    """Evaluate aggregated event-level predictions using a strictly LOCKED threshold (no tuning!)."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_map = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id): gp for gp in gold_event_pairs}
    gold_keys = set(gold_map.keys())

    # End-to-end vs candidate-restricted metrics at locked threshold and at 0.50
    scores: List[float] = []
    labels: List[int] = []
    tp = fp = fn_cand = tn = 0
    tp05 = fp05 = fn05_cand = tn05 = 0

    for key in sorted(agg_preds.keys()):
        ep = agg_preds[key]
        y = 1 if key in gold_keys else 0
        scores.append(ep.probability)
        labels.append(y)

        p_locked = ep.probability >= threshold
        if y == 1 and p_locked:
            tp += 1
        elif y == 0 and p_locked:
            fp += 1
        elif y == 1 and not p_locked:
            fn_cand += 1
        else:
            tn += 1

        p_05 = ep.probability >= default_threshold
        if y == 1 and p_05:
            tp05 += 1
        elif y == 0 and p_05:
            fp05 += 1
        elif y == 1 and not p_05:
            fn05_cand += 1
        else:
            tn05 += 1

    unreachable_fn = sum(1 for k in gold_keys if k not in agg_preds)
    reachable_gold = len(gold_keys) - unreachable_fn

    e2e = _compute_binary_metrics_from_counts(tp, fp, fn_cand + unreachable_fn, tn)
    cr = _compute_binary_metrics_from_counts(tp, fp, fn_cand, tn)
    e2e_05 = _compute_binary_metrics_from_counts(tp05, fp05, fn05_cand + unreachable_fn, tn05)

    e2e_ap = compute_average_precision(scores, labels, total_positives=len(gold_keys))
    cand_ap = compute_average_precision(scores, labels, total_positives=reachable_gold)

    pm = compute_participant_group_fpr_and_matched_edge_metrics(
        agg_preds, gold_event_pairs, parsed_docs, threshold=threshold, default_threshold=default_threshold
    )
    dd = compute_directional_discrimination(
        agg_preds, gold_event_pairs, threshold=threshold, default_threshold=default_threshold
    )
    fn_a = compute_overlapping_and_waterfall_fn_analysis(
        agg_preds, gold_event_pairs, parsed_docs, threshold=threshold
    )

    # Trigger distance strata over all gold causal event pairs (end-to-end recall + reachable recall)
    dist_stats: Dict[str, Dict[str, float | int]] = {}
    for bname, lo, hi in distance_bins:
        tot_g = rch_g = tp_g = 0
        for key, gp in gold_map.items():
            wdist, _, _ = compute_min_trigger_word_distance(
                doc_by_id[gp.doc_id], gp.src_event_id, gp.tgt_event_id
            )
            if lo <= wdist <= hi:
                tot_g += 1
                ep = agg_preds.get(key)
                if ep is not None:
                    rch_g += 1
                    if ep.probability >= threshold:
                        tp_g += 1
        dist_stats[bname] = {
            "total_gold": tot_g,
            "reachable_gold": rch_g,
            "tp": tp_g,
            "fn": tot_g - tp_g,
            "end_to_end_recall": float(tp_g / max(1, tot_g)),
            "candidate_restricted_recall": float(tp_g / max(1, rch_g)),
        }

    pm_s = pm["participant_matched_subset"]
    ov = fn_a["overlapping_fn_strata"]
    grps = pm["groups"]

    return {
        "threshold": float(threshold),
        "e2e_f1": float(e2e["f1"]),
        "e2e_ap": float(e2e_ap),
        "e2e_precision": float(e2e["precision"]),
        "e2e_recall": float(e2e["recall"]),
        "e2e_f1_thr05": float(e2e_05["f1"]),
        "cand_f1": float(cr["f1"]),
        "cand_ap": float(cand_ap),
        "cand_precision": float(cr["precision"]),
        "cand_recall": float(cr["recall"]),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn_cand + unreachable_fn),
        "tn": int(tn),
        "total_gold": int(len(gold_keys)),
        "reachable_gold": int(reachable_gold),
        "unreachable_fn": int(unreachable_fn),
        "num_event_candidates": int(len(agg_preds)),
        "cause_recall": float(ov["relation_CAUSE"]["end_to_end_recall"]) if "relation_CAUSE" in ov else 0.0,
        "precond_recall": float(ov["relation_PRECONDITION"]["end_to_end_recall"])
        if "relation_PRECONDITION" in ov
        else 0.0,
        "within_sent_recall": float(ov["within_sentence"]["end_to_end_recall"])
        if "within_sentence" in ov
        else 0.0,
        "cross_sent_recall": float(ov["cross_sentence"]["end_to_end_recall"])
        if "cross_sentence" in ov
        else 0.0,
        "forward_order_recall": float(ov["forward_order"]["end_to_end_recall"])
        if "forward_order" in ov
        else 0.0,
        "backward_order_recall": float(ov["backward_order"]["end_to_end_recall"])
        if "backward_order" in ov
        else 0.0,
        "dist_near_0_15_recall": float(dist_stats["near_0_15"]["end_to_end_recall"])
        if "near_0_15" in dist_stats
        else 0.0,
        "dist_mid_16_60_recall": float(dist_stats["mid_16_60"]["end_to_end_recall"])
        if "mid_16_60" in dist_stats
        else 0.0,
        "dist_far_61_plus_recall": float(dist_stats["far_61_plus"]["end_to_end_recall"])
        if "far_61_plus" in dist_stats
        else 0.0,
        "dir_rank_acc": float(dd["correct_direction_rank_rate"]),
        "reverse_fpr": float(dd["reverse_fpr_dev_thr"]),
        "both_directions_pred_pos": int(dd["both_directions_predicted_pos_dev_thr"]),
        "group0_fpr": float(grps["group_0_neither_causal"]["fpr_dev_thr"]),
        "group1_fpr": float(grps["group_1_one_causal"]["fpr_dev_thr"]),
        "group2_fpr": float(grps["group_2_both_causal"]["fpr_dev_thr"]),
        "participant_matched_ap": float(pm_s["pr_auc_ap"]),
        "participant_matched_f1": float(pm_s["f1"]),
        "participant_matched_auroc": float(pm_s["auroc"]),
        "distance_strata": dist_stats,
        "waterfall_fn_counts": fn_a["mutually_exclusive_waterfall_fn_counts"],
        "overlapping_strata": ov,
        "group_fpr_details": grps,
        "directional_details": dd,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Compute exact Holm-Bonferroni step-down adjusted p-values (preserving input order)."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        factor = m - rank
        adj = min(1.0, max(running_max, p * factor))
        running_max = adj
        adjusted[orig_idx] = float(adj)
    return adjusted


def _compute_single_checkpoint_bootstrap_worker(
    args: Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Tuple[str, np.ndarray, np.ndarray, float, float]:
    """Worker computing exact 2,000-resample bootstrap F1 & AP vectors for one checkpoint."""
    run_key, tp_vec, fp_vec, y_sorted, d_sorted, ge, counts_mat, b_tot_gold, gold_vec = args
    num_resamples = counts_mat.shape[0]

    # Exact observed F1 and AP
    tot_gold = float(gold_vec.sum())
    obs_tp = float(tp_vec.sum())
    obs_fp = float(fp_vec.sum())
    obs_f1 = (2.0 * obs_tp) / max(1.0, obs_tp + obs_fp + tot_gold) if tot_gold > 0 else 0.0
    ones = np.ones(gold_vec.shape[0], dtype=np.float64)
    obs_ap = _weighted_exact_ap(y_sorted, d_sorted, ge, ones, tot_gold)

    # Vectorized exact F1 across all B resamples simultaneously
    b_tp = counts_mat @ tp_vec
    b_fp = counts_mat @ fp_vec
    denom = np.maximum(1.0, b_tp + b_fp + b_tot_gold)
    boot_f1 = np.where(b_tot_gold > 0.0, (2.0 * b_tp) / denom, 0.0)

    # Exact tie-aware AP across all B resamples
    boot_ap = np.empty(num_resamples, dtype=np.float64)
    for b in range(num_resamples):
        boot_ap[b] = _weighted_exact_ap(y_sorted, d_sorted, ge, counts_mat[b], float(b_tot_gold[b]))

    return run_key, boot_f1, boot_ap, float(obs_f1), float(obs_ap)


def compute_all_paired_bootstraps_fast(
    agg_by_key: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]],
    thresholds_by_key: Dict[str, float],
    gold_event_pairs: Sequence[GoldEventPair],
    modes: Sequence[str],
    readouts: Sequence[str],
    seeds: Sequence[int],
    primary_comparisons: Sequence[Sequence[str]],
    secondary_comparisons: Sequence[Sequence[str]],
    num_resamples: int = 2000,
    confidence_level: float = 0.95,
    bootstrap_seed: int = 42,
    num_workers: int = 4,
) -> List[Dict[str, object]]:
    """Compute exact paired document-level bootstraps (per-seed & seed-averaged) with Holm-Bonferroni.

    Mathematically identical to ``src.stage6_analysis.paired_bootstrap_f1_and_ap`` and
    ``src.stage9b_analysis.seed_averaged_paired_document_bootstrap``, using identical sampled
    document indices across ALL compared models and seeds, while precomputing each checkpoint's
    bootstrap distribution ONCE instead of redundantly per pair.
    """
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in gold_event_pairs}

    doc_ids_set: Set[str] = {gp.doc_id for gp in gold_event_pairs}
    for agg in agg_by_key.values():
        doc_ids_set.update(k[0] for k in agg.keys())
    doc_ids = sorted(doc_ids_set)
    n_docs = len(doc_ids)
    doc_to_idx = {did: i for i, did in enumerate(doc_ids)}

    gold_vec = np.zeros(n_docs, dtype=np.float64)
    for gp in gold_event_pairs:
        gold_vec[doc_to_idx[gp.doc_id]] += 1.0

    # Exact RNG draw sequence matching paired_bootstrap_event_f1 & seed_averaged_paired_document_bootstrap
    rng = np.random.default_rng(bootstrap_seed)
    counts_mat = np.empty((num_resamples, n_docs), dtype=np.float64)
    for b in range(num_resamples):
        draw = rng.integers(0, n_docs, size=n_docs)
        counts_mat[b] = np.bincount(draw, minlength=n_docs).astype(np.float64)
    b_tot_gold = counts_mat @ gold_vec

    # Precompute per-checkpoint sorted AP arrays and per-doc TP/FP vectors
    worker_args = []
    for run_key in sorted(agg_by_key.keys()):
        agg = agg_by_key[run_key]
        thr = float(thresholds_by_key[run_key])
        tp_vec = np.zeros(n_docs, dtype=np.float64)
        fp_vec = np.zeros(n_docs, dtype=np.float64)
        for key, ep in agg.items():
            if ep.probability >= thr:
                di = doc_to_idx[key[0]]
                if key in gold_keys:
                    tp_vec[di] += 1.0
                else:
                    fp_vec[di] += 1.0
        y_s, d_s, ge = _prepare_fast_ap_arrays(agg, gold_keys, doc_to_idx)
        worker_args.append((run_key, tp_vec, fp_vec, y_s, d_s, ge, counts_mat, b_tot_gold, gold_vec))

    boot_f1_map: Dict[str, np.ndarray] = {}
    boot_ap_map: Dict[str, np.ndarray] = {}
    obs_f1_map: Dict[str, float] = {}
    obs_ap_map: Dict[str, float] = {}

    effective_workers = max(1, min(int(num_workers), len(worker_args), os.cpu_count() or 1))
    if effective_workers > 1 and len(worker_args) >= 4:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            for rk, bf1, bap, of1, oap in pool.map(_compute_single_checkpoint_bootstrap_worker, worker_args):
                boot_f1_map[rk] = bf1
                boot_ap_map[rk] = bap
                obs_f1_map[rk] = of1
                obs_ap_map[rk] = oap
    else:
        for arg in worker_args:
            rk, bf1, bap, of1, oap = _compute_single_checkpoint_bootstrap_worker(arg)
            boot_f1_map[rk] = bf1
            boot_ap_map[rk] = bap
            obs_f1_map[rk] = of1
            obs_ap_map[rk] = oap

    alpha = 1.0 - confidence_level
    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)

    all_comps: List[Tuple[str, str, str]] = [
        (str(b), str(a), "primary") for b, a in primary_comparisons
    ] + [(str(b), str(a), "secondary") for b, a in secondary_comparisons]

    rows: List[Dict[str, object]] = []
    for mode in modes:
        for rtag in readouts:
            for scope in [str(int(s)) for s in seeds] + ["seed_avg"]:
                scope_rows: List[Dict[str, object]] = []
                for cond_b, cond_a, family in all_comps:
                    if scope == "seed_avg":
                        keys_b = [f"{mode}_{rtag}_{cond_b}_s{int(s)}" for s in seeds]
                        keys_a = [f"{mode}_{rtag}_{cond_a}_s{int(s)}" for s in seeds]
                        if not all(k in boot_f1_map for k in keys_b + keys_a):
                            continue
                        obs_f1_diff = float(
                            np.mean([obs_f1_map[kb] - obs_f1_map[ka] for kb, ka in zip(keys_b, keys_a)])
                        )
                        obs_ap_diff = float(
                            np.mean([obs_ap_map[kb] - obs_ap_map[ka] for kb, ka in zip(keys_b, keys_a)])
                        )
                        f1_diffs = np.mean(
                            np.stack([boot_f1_map[kb] - boot_f1_map[ka] for kb, ka in zip(keys_b, keys_a)], axis=0),
                            axis=0,
                        )
                        ap_diffs = np.mean(
                            np.stack([boot_ap_map[kb] - boot_ap_map[ka] for kb, ka in zip(keys_b, keys_a)], axis=0),
                            axis=0,
                        )
                    else:
                        kb = f"{mode}_{rtag}_{cond_b}_s{scope}"
                        ka = f"{mode}_{rtag}_{cond_a}_s{scope}"
                        if kb not in boot_f1_map or ka not in boot_f1_map:
                            continue
                        obs_f1_diff = float(obs_f1_map[kb] - obs_f1_map[ka])
                        obs_ap_diff = float(obs_ap_map[kb] - obs_ap_map[ka])
                        f1_diffs = boot_f1_map[kb] - boot_f1_map[ka]
                        ap_diffs = boot_ap_map[kb] - boot_ap_map[ka]

                    f1_lo, f1_hi = np.percentile(f1_diffs, [q_lo, q_hi])
                    ap_lo, ap_hi = np.percentile(ap_diffs, [q_lo, q_hi])
                    p_f1 = float(min(1.0, 2.0 * min(np.mean(f1_diffs <= 0.0), np.mean(f1_diffs >= 0.0))))
                    p_ap = float(min(1.0, 2.0 * min(np.mean(ap_diffs <= 0.0), np.mean(ap_diffs >= 0.0))))

                    scope_rows.append(
                        {
                            "mode": mode,
                            "readout_tag": rtag,
                            "seed": scope,
                            "family": family,
                            "comparison": f"{cond_b} - {cond_a}",
                            "cond_b": cond_b,
                            "cond_a": cond_a,
                            "num_docs": int(n_docs),
                            "num_resamples": int(num_resamples),
                            "f1_diff_pp": round(obs_f1_diff * 100.0, 4),
                            "f1_ci_low_pp": round(float(f1_lo) * 100.0, 4),
                            "f1_ci_high_pp": round(float(f1_hi) * 100.0, 4),
                            "f1_p_value": round(p_f1, 4),
                            "f1_p_holm": None,
                            "f1_ci_includes_zero": bool(f1_lo <= 0.0 <= f1_hi),
                            "ap_diff_pp": round(obs_ap_diff * 100.0, 4),
                            "ap_ci_low_pp": round(float(ap_lo) * 100.0, 4),
                            "ap_ci_high_pp": round(float(ap_hi) * 100.0, 4),
                            "ap_p_value": round(p_ap, 4),
                            "ap_p_holm": None,
                            "ap_ci_includes_zero": bool(ap_lo <= 0.0 <= ap_hi),
                        }
                    )

                # Holm-Bonferroni adjustment within the 4-contrast primary family
                prim_indices = [i for i, r in enumerate(scope_rows) if r["family"] == "primary"]
                if prim_indices:
                    f1_adj = holm_bonferroni_adjust([float(scope_rows[i]["f1_p_value"]) for i in prim_indices])
                    ap_adj = holm_bonferroni_adjust([float(scope_rows[i]["ap_p_value"]) for i in prim_indices])
                    for idx_r, pf_a, pa_a in zip(prim_indices, f1_adj, ap_adj):
                        scope_rows[idx_r]["f1_p_holm"] = round(pf_a, 4)
                        scope_rows[idx_r]["ap_p_holm"] = round(pa_a, 4)

                rows.extend(scope_rows)

    return rows


def build_dev_vs_heldout_comparison(
    dev_agg_rows: Sequence[Dict[str, object]],
    ho_agg_rows: Sequence[Dict[str, object]],
    dev_paired_rows: Sequence[Dict[str, object]],
    ho_paired_rows: Sequence[Dict[str, object]],
    dev_boot_rows: Sequence[Dict[str, object]],
    ho_boot_rows: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Build unified dev vs held-out comparison table for conditions and paired contrasts."""
    out: List[Dict[str, object]] = []

    dev_a = {(r["mode"], r["readout_tag"], r["condition"]): r for r in dev_agg_rows}
    ho_a = {(r["mode"], r["readout_tag"], r["condition"]): r for r in ho_agg_rows}
    for key in sorted(ho_a.keys()):
        if key not in dev_a:
            continue
        dr = dev_a[key]
        hr = ho_a[key]
        out.append(
            {
                "row_type": "condition",
                "mode": key[0],
                "readout_tag": key[1],
                "label": key[2],
                "dev_f1_mean": round(float(dr["e2e_f1_mean_pct"]), 4),
                "dev_f1_std": round(float(dr["e2e_f1_std_pp"]), 4),
                "heldout_f1_mean": round(float(hr["e2e_f1_mean_pct"]), 4),
                "heldout_f1_std": round(float(hr["e2e_f1_std_pp"]), 4),
                "shift_f1_pp": round(float(hr["e2e_f1_mean_pct"]) - float(dr["e2e_f1_mean_pct"]), 4),
                "dev_ap_mean": round(float(dr["e2e_ap_mean_pct"]), 4),
                "dev_ap_std": round(float(dr["e2e_ap_std_pp"]), 4),
                "heldout_ap_mean": round(float(hr["e2e_ap_mean_pct"]), 4),
                "heldout_ap_std": round(float(hr["e2e_ap_std_pp"]), 4),
                "shift_ap_pp": round(float(hr["e2e_ap_mean_pct"]) - float(dr["e2e_ap_mean_pct"]), 4),
                "dev_f1_p_seedavg": "",
                "heldout_f1_p_seedavg": "",
                "dev_ap_p_seedavg": "",
                "heldout_ap_p_seedavg": "",
            }
        )

    dev_p = {(r["mode"], r["readout_tag"], r["comparison"]): r for r in dev_paired_rows}
    ho_p = {(r["mode"], r["readout_tag"], r["comparison"]): r for r in ho_paired_rows}
    dev_b = {
        (r["mode"], r["readout_tag"], r["comparison"]): r
        for r in dev_boot_rows
        if str(r["seed"]) == "seed_avg"
    }
    ho_b = {
        (r["mode"], r["readout_tag"], r["comparison"]): r
        for r in ho_boot_rows
        if str(r["seed"]) == "seed_avg"
    }
    for key in sorted(ho_p.keys()):
        hr = ho_p[key]
        dr = dev_p.get(key)
        db = dev_b.get(key)
        hb = ho_b.get(key)
        out.append(
            {
                "row_type": "contrast",
                "mode": key[0],
                "readout_tag": key[1],
                "label": key[2],
                "dev_f1_mean": round(float(dr["f1_mean_diff_pp"]), 4) if dr else "",
                "dev_f1_std": round(float(dr["f1_std_diff_pp"]), 4) if dr else "",
                "heldout_f1_mean": round(float(hr["f1_mean_diff_pp"]), 4),
                "heldout_f1_std": round(float(hr["f1_std_diff_pp"]), 4),
                "shift_f1_pp": round(float(hr["f1_mean_diff_pp"]) - float(dr["f1_mean_diff_pp"]), 4)
                if dr
                else "",
                "dev_ap_mean": round(float(dr["ap_mean_diff_pp"]), 4) if dr else "",
                "dev_ap_std": round(float(dr["ap_std_diff_pp"]), 4) if dr else "",
                "heldout_ap_mean": round(float(hr["ap_mean_diff_pp"]), 4),
                "heldout_ap_std": round(float(hr["ap_std_diff_pp"]), 4),
                "shift_ap_pp": round(float(hr["ap_mean_diff_pp"]) - float(dr["ap_mean_diff_pp"]), 4)
                if dr
                else "",
                "dev_f1_p_seedavg": round(float(db["f1_p_value"]), 4) if db else "",
                "heldout_f1_p_seedavg": round(float(hb["f1_p_value"]), 4) if hb else "",
                "dev_ap_p_seedavg": round(float(db["ap_p_value"]), 4) if db else "",
                "heldout_ap_p_seedavg": round(float(hb["ap_p_value"]), 4) if hb else "",
            }
        )
    return out


def compute_shared_errors_and_examples(
    agg_by_key: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]],
    thresholds_by_key: Dict[str, float],
    gold_event_pairs: Sequence[GoldEventPair],
    parsed_docs: Sequence[ParsedDocument],
    mode: str = "finetuned",
    readout_tag: str = "relational_h128",
    conditions: Sequence[str] = ("M0", "M1", "M2", "M3", "M4", "M5", "M6"),
    seeds: Sequence[int] = (42, 137, 2026),
    max_per_category: int = 3,
) -> Dict[str, object]:
    """Compute frequently shared FPs/FNs and representative real-data error/disagreement examples."""
    doc_by_id = {d.doc_id: d for d in parsed_docs}
    gold_map = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id): gp for gp in gold_event_pairs}
    gold_keys = set(gold_map.keys())

    # Reference candidate keys from first available checkpoint
    ref_key = f"{mode}_{readout_tag}_{conditions[0]}_s{seeds[0]}"
    all_keys = sorted(agg_by_key[ref_key].keys())

    # Per-condition across-seed mean prob & vote count (0..3)
    cond_mean_prob: Dict[str, Dict[Tuple[str, str, str], float]] = {}
    cond_votes: Dict[str, Dict[Tuple[str, str, str], int]] = {}
    for cond in conditions:
        mp_map: Dict[Tuple[str, str, str], float] = {}
        vt_map: Dict[Tuple[str, str, str], int] = {}
        run_keys = [f"{mode}_{readout_tag}_{cond}_s{int(s)}" for s in seeds]
        thrs = [float(thresholds_by_key[rk]) for rk in run_keys]
        aggs = [agg_by_key[rk] for rk in run_keys]
        for k in all_keys:
            probs = [ag[k].probability for ag in aggs]
            mp_map[k] = float(sum(probs) / len(probs))
            vt_map[k] = sum(1 for p, t in zip(probs, thrs) if p >= t)
        cond_mean_prob[cond] = mp_map
        cond_votes[cond] = vt_map

    # Shared FP / FN statistics across all 21 checkpoints (7 conditions x 3 seeds)
    n_total_ckpts = len(conditions) * len(seeds)
    fp_counts: Dict[Tuple[str, str, str], int] = {}
    fn_counts: Dict[Tuple[str, str, str], int] = {}
    for k in all_keys:
        tot_pos_votes = sum(cond_votes[c][k] for c in conditions)
        if k in gold_keys:
            fn_votes = n_total_ckpts - tot_pos_votes
            if fn_votes > 0:
                fn_counts[k] = fn_votes
        else:
            if tot_pos_votes > 0:
                fp_counts[k] = tot_pos_votes

    shared_fp_all21 = sum(1 for v in fp_counts.values() if v == n_total_ckpts)
    shared_fp_maj15 = sum(1 for v in fp_counts.values() if v >= 15)
    any_fp = len(fp_counts)
    shared_fn_all21 = sum(1 for v in fn_counts.values() if v == n_total_ckpts)
    shared_fn_maj15 = sum(1 for v in fn_counts.values() if v >= 15)
    reachable_gold = sum(1 for k in gold_keys if k in agg_by_key[ref_key])
    unreachable_gold = len(gold_keys) - reachable_gold

    # Helper to format a real-data example with context sentences
    def _format_example(k: Tuple[str, str, str], category: str, note: str) -> Dict[str, object]:
        did, src_eid, tgt_eid = k
        doc = doc_by_id[did]
        src_ev = doc.events[src_eid]
        tgt_ev = doc.events[tgt_eid]
        wdist, sdist, is_fwd = compute_min_trigger_word_distance(doc, src_eid, tgt_eid)

        # Pick closest mention pair for concise readable excerpt
        best_pair = (src_ev.mentions[0], tgt_ev.mentions[0])
        best_d = 10**9
        for ms in src_ev.mentions:
            for mt in tgt_ev.mentions:
                d = abs(ms.doc_word_offset[0] - mt.doc_word_offset[0])
                if d < best_d:
                    best_d = d
                    best_pair = (ms, mt)
        ms, mt = best_pair
        sent_ids = sorted({int(ms.sent_id), int(mt.sent_id)})
        excerpt_sents = [
            f"[S{sid}] " + (
                doc.sentences_text[sid]
                if sid < len(doc.sentences_text)
                else " ".join(doc.sentences_tokens[sid])
            )
            for sid in sent_ids
            if 0 <= sid < max(len(doc.sentences_text), len(doc.sentences_tokens))
        ]
        gp = gold_map.get(k)
        rev_k = (did, tgt_eid, src_eid)
        return {
            "category": category,
            "note": note,
            "doc_id": did,
            "src_event_id": src_eid,
            "tgt_event_id": tgt_eid,
            "src_trigger": ms.trigger_word,
            "tgt_trigger": mt.trigger_word,
            "src_event_type": src_ev.event_type,
            "tgt_event_type": tgt_ev.event_type,
            "src_is_causal_participant": bool(src_ev.is_causal_participant),
            "tgt_is_causal_participant": bool(tgt_ev.is_causal_participant),
            "gold_label": 1 if gp is not None else 0,
            "gold_relation_types": list(gp.relation_types) if gp is not None else [],
            "reverse_is_gold": rev_k in gold_keys,
            "min_word_distance": wdist,
            "min_sentence_distance": sdist,
            "is_forward_order": is_fwd,
            "excerpt": " ... ".join(excerpt_sents)[:650],
            "mean_prob_by_condition": {c: round(cond_mean_prob[c][k], 4) for c in conditions},
            "seed_votes_by_condition": {c: int(cond_votes[c][k]) for c in conditions},
        }

    examples: List[Dict[str, object]] = []

    # 1. High-confidence shared FPs (all 21 checkpoints predict positive)
    top_fps = sorted(
        [k for k, v in fp_counts.items() if v == n_total_ckpts],
        key=lambda k: (-cond_mean_prob["M2"][k], k),
    )
    used_docs: Set[str] = set()
    cnt = 0
    for k in top_fps:
        if k[0] in used_docs:
            continue
        examples.append(_format_example(k, "shared_false_positive", "Predicted positive by all 21 checkpoints."))
        used_docs.add(k[0])
        cnt += 1
        if cnt >= max_per_category:
            break

    # 2. Shared FNs on reachable gold causal pairs (all 21 checkpoints miss)
    top_fns = sorted(
        [k for k, v in fn_counts.items() if v == n_total_ckpts],
        key=lambda k: (cond_mean_prob["M2"][k], k),
    )
    used_docs_fn: Set[str] = set()
    cnt = 0
    for k in top_fns:
        if k[0] in used_docs_fn:
            continue
        examples.append(_format_example(k, "shared_false_negative", "Missed by all 21 checkpoints despite being in-window."))
        used_docs_fn.add(k[0])
        cnt += 1
        if cnt >= max_per_category:
            break

    # 3. Reverse-direction errors (reverse of a gold edge predicted positive by >=15/21 checkpoints)
    rev_fps = sorted(
        [
            k
            for k, v in fp_counts.items()
            if v >= 15 and (k[0], k[2], k[1]) in gold_keys
        ],
        key=lambda k: (-v if (v := fp_counts[k]) else 0, -cond_mean_prob["M2"][k], k),
    )
    cnt = 0
    for k in rev_fps:
        examples.append(
            _format_example(
                k,
                "reverse_direction_false_positive",
                f"Reverse of a gold causal edge predicted positive by {fp_counts[k]}/{n_total_ckpts} checkpoints.",
            )
        )
        cnt += 1
        if cnt >= max_per_category:
            break

    # 4. Disagreements: M3 favors vs M2 & M4 (and vice versa) on gold positives
    m3_wins = sorted(
        [
            k
            for k in gold_keys
            if k in cond_votes["M3"]
            and cond_votes["M3"][k] >= 2
            and cond_votes["M2"][k] <= 1
            and cond_votes["M4"][k] <= 1
        ],
        key=lambda k: (-(cond_mean_prob["M3"][k] - 0.5 * (cond_mean_prob["M2"][k] + cond_mean_prob["M4"][k])), k),
    )
    for k in m3_wins[:2]:
        examples.append(
            _format_example(k, "disagreement_m3_recovers_over_m2_m4", "Gold positive recovered by M3 (>=2/3 seeds) but missed by M2 & M4 (<=1/3).")
        )

    m3_loses = sorted(
        [
            k
            for k in gold_keys
            if k in cond_votes["M3"]
            and cond_votes["M3"][k] <= 1
            and cond_votes["M2"][k] >= 2
            and cond_votes["M4"][k] >= 2
        ],
        key=lambda k: (-(0.5 * (cond_mean_prob["M2"][k] + cond_mean_prob["M4"][k]) - cond_mean_prob["M3"][k]), k),
    )
    for k in m3_loses[:2]:
        examples.append(
            _format_example(k, "disagreement_m2_m4_recover_over_m3", "Gold positive recovered by M2 & M4 (>=2/3 seeds) but missed by M3 (<=1/3).")
        )

    # 5. Disagreements: M5 vs M2 & M6 on gold positives
    m5_wins = sorted(
        [
            k
            for k in gold_keys
            if k in cond_votes["M5"]
            and cond_votes["M5"][k] >= 2
            and cond_votes["M2"][k] <= 1
            and cond_votes["M6"][k] <= 1
        ],
        key=lambda k: (-(cond_mean_prob["M5"][k] - 0.5 * (cond_mean_prob["M2"][k] + cond_mean_prob["M6"][k])), k),
    )
    for k in m5_wins[:2]:
        examples.append(
            _format_example(k, "disagreement_m5_recovers_over_m2_m6", "Gold positive recovered by M5 (>=2/3 seeds) but missed by M2 & M6 (<=1/3).")
        )

    m5_loses = sorted(
        [
            k
            for k in gold_keys
            if k in cond_votes["M5"]
            and cond_votes["M5"][k] <= 1
            and cond_votes["M2"][k] >= 2
            and cond_votes["M6"][k] >= 2
        ],
        key=lambda k: (-(0.5 * (cond_mean_prob["M2"][k] + cond_mean_prob["M6"][k]) - cond_mean_prob["M5"][k]), k),
    )
    for k in m5_loses[:2]:
        examples.append(
            _format_example(k, "disagreement_m2_m6_recover_over_m5", "Gold positive recovered by M2 & M6 (>=2/3 seeds) but missed by M5 (<=1/3).")
        )

    return {
        "mode": mode,
        "readout_tag": readout_tag,
        "num_checkpoints": n_total_ckpts,
        "total_candidates": len(all_keys),
        "total_gold": len(gold_keys),
        "reachable_gold": reachable_gold,
        "unreachable_gold": unreachable_gold,
        "shared_error_summary": {
            "any_fp_count": any_fp,
            "shared_fp_ge15_of_21": shared_fp_maj15,
            "shared_fp_all_21_of_21": shared_fp_all21,
            "any_reachable_fn_count": len(fn_counts),
            "shared_reachable_fn_ge15_of_21": shared_fn_maj15,
            "shared_reachable_fn_all_21_of_21": shared_fn_all21,
            "shared_fn_all21_share_of_reachable_gold_pct": round(
                100.0 * shared_fn_all21 / max(1, reachable_gold), 2
            ),
        },
        "examples": examples,
    }


def run_locked_heldout_inference(
    cfg: Dict[str, object],
    repo_root: Path,
    device: torch.device,
    allow_held_out: bool = False,
) -> Dict[str, object]:
    """Execute resumable locked inference across all 84 checkpoints on held_out_eval."""
    if not allow_held_out:
        raise PermissionError(
            "Refusing to access held_out_eval without explicit allow_held_out=True guard."
        )

    inputs = cfg["inputs"]
    lp = cfg["locked_protocol"]
    inf_cfg = cfg["inference"]
    outs = cfg["outputs"]

    pred_dir = repo_root / outs["predictions_dir"]
    pred_dir.mkdir(parents=True, exist_ok=True)
    access_log_path = repo_root / outs["held_out_access_log_json"]

    # Append held-out access log entry immediately upon reading held_out_eval
    access_entries: List[Dict[str, object]] = []
    if access_log_path.exists():
        access_entries = json.loads(access_log_path.read_text(encoding="utf-8")).get("events", [])
    access_entries.append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "locked_held_out_inference_start",
            "files_read": [
                inputs["held_out_windows_jsonl"],
                inputs["held_out_labels_jsonl"],
                inputs["held_out_gold_event_pairs_jsonl"],
                inputs["held_out_parsed_jsonl"],
            ],
            "device": str(device),
            "fp16": bool(inf_cfg["fp16"]),
            "batch_size": int(inf_cfg["batch_size"]),
        }
    )
    access_log_path.parent.mkdir(parents=True, exist_ok=True)
    access_log_path.write_text(
        json.dumps({"stage": "10", "split": "held_out_eval", "events": access_entries}, indent=2),
        encoding="utf-8",
    )

    entries, _ = load_locked_checkpoint_registry(
        repo_root=repo_root,
        stage9b_downstream_csv=repo_root / inputs["stage9b_downstream_csv"],
        stage9b_manifest_json=repo_root / inputs["stage9b_manifest_json"],
    )

    tokenizer = AutoTokenizer.from_pretrained(str(lp["base_checkpoint"]))
    pad_id = int(tokenizer.pad_token_id)

    ho_items = load_downstream_jsonl_items(
        repo_root / inputs["held_out_windows_jsonl"],
        repo_root / inputs["held_out_labels_jsonl"],
    )
    ho_dataset = DownstreamCausalityDataset(ho_items, include_labels=True)
    ho_gold = load_gold_event_pairs(repo_root / inputs["held_out_gold_event_pairs_jsonl"])
    ho_parsed = load_parsed_documents(repo_root / inputs["held_out_parsed_jsonl"])
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in ho_gold}

    remote_prefixes = list(lp.get("remote_staging_prefixes", []))
    aggregation = str(lp["aggregation"])
    default_thr = float(lp["default_threshold"])
    distance_bins = [(str(b[0]), int(b[1]), int(b[2])) for b in cfg["evaluation"]["distance_bins_words"]]

    ref_candidate_keys: Optional[List[Tuple[str, str, str]]] = None
    ref_mention_counts: Optional[List[int]] = None
    deterministic_check_result: Optional[Dict[str, object]] = None
    det_cfg = inf_cfg.get("deterministic_repeat_check_key", {})
    det_target_key = (
        f"{det_cfg['mode']}_{det_cfg['readout_tag']}_{det_cfg['condition']}_s{int(det_cfg['seed'])}"
        if det_cfg
        else None
    )

    completed_new = 0
    skipped_cached = 0
    t_all = time.perf_counter()
    per_run_records: List[Dict[str, object]] = []

    for idx, e in enumerate(entries, start=1):
        rk = str(e["run_key"])
        pred_gz = pred_dir / f"{rk}_event_preds.jsonl.gz"
        meta_json = pred_dir / f"{rk}_metrics.json"

        # Check resumable cache validity
        cached_ok = False
        if pred_gz.exists() and meta_json.exists():
            cached_meta = json.loads(meta_json.read_text(encoding="utf-8"))
            if (
                cached_meta.get("checkpoint_sha256") == e["checkpoint_sha256"]
                and abs(float(cached_meta.get("threshold", -1.0)) - float(e["threshold"])) < 1e-12
                and cached_meta.get("num_event_candidates", 0) > 0
            ):
                cached_ok = True
                per_run_records.append(cached_meta)
                skipped_cached += 1
                if ref_candidate_keys is None:
                    agg_tmp = load_event_predictions_gz(pred_gz)
                    ref_candidate_keys = sorted(agg_tmp.keys())
                    ref_mention_counts = [agg_tmp[k].num_mention_pairs for k in ref_candidate_keys]
                print(
                    f"[stage10 {idx:02d}/{len(entries)}] SKIP cached {rk} | "
                    f"E2E F1={cached_meta['e2e_f1']*100:.2f}% AP={cached_meta['e2e_ap']*100:.2f}%",
                    flush=True,
                )
                continue

        model, _, load_info = load_locked_stage10_checkpoint(
            ckpt_dir=repo_root / str(e["checkpoint_dir"]),
            repo_root=repo_root,
            device=device,
            remote_staging_prefixes=remote_prefixes,
            expected_checkpoint_sha256=str(e["checkpoint_sha256"]),
            expected_encoder_sha256=e["expected_encoder_sha256"],
        )

        mention_preds, infer_sec = predict_on_dataset(
            model=model,
            dataset=ho_dataset,
            pad_token_id=pad_id,
            device=device,
            batch_size=int(inf_cfg["batch_size"]),
            fp16=bool(inf_cfg["fp16"]),
        )
        agg = aggregate_mention_predictions_to_event_pairs(mention_preds, aggregation=aggregation)

        # Deterministic repeatability check on designated checkpoint
        if rk == det_target_key and deterministic_check_result is None:
            mention_preds_2, infer_sec_2 = predict_on_dataset(
                model=model,
                dataset=ho_dataset,
                pad_token_id=pad_id,
                device=device,
                batch_size=int(inf_cfg["batch_size"]),
                fp16=bool(inf_cfg["fp16"]),
            )
            agg_2 = aggregate_mention_predictions_to_event_pairs(mention_preds_2, aggregation=aggregation)
            assert sorted(agg.keys()) == sorted(agg_2.keys())
            diffs = [abs(agg[k].aggregated_logit - agg_2[k].aggregated_logit) for k in agg.keys()]
            max_diff = max(diffs) if diffs else 0.0
            exact_pred_match = all(
                (agg[k].probability >= float(e["threshold"])) == (agg_2[k].probability >= float(e["threshold"]))
                for k in agg.keys()
            )
            deterministic_check_result = {
                "run_key": rk,
                "num_event_pairs": len(agg),
                "max_abs_logit_diff": float(max_diff),
                "exact_binary_prediction_agreement": bool(exact_pred_match),
                "repeat_infer_seconds": round(infer_sec_2, 3),
                "passed": bool(max_diff <= 1e-4 and exact_pred_match),
            }

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        sorted_keys = sorted(agg.keys())
        m_counts = [agg[k].num_mention_pairs for k in sorted_keys]
        if ref_candidate_keys is None:
            ref_candidate_keys = sorted_keys
            ref_mention_counts = m_counts
        else:
            if sorted_keys != ref_candidate_keys:
                raise ValueError(f"Candidate event-pair parity failure on {rk}!")
            if m_counts != ref_mention_counts:
                raise ValueError(f"Mention-pair count parity failure on {rk}!")

        save_event_predictions_gz(
            agg_preds=agg,
            gold_keys=gold_keys,
            threshold=float(e["threshold"]),
            out_path=pred_gz,
            default_threshold=default_thr,
        )

        metrics = evaluate_locked_event_predictions(
            agg_preds=agg,
            gold_event_pairs=ho_gold,
            parsed_docs=ho_parsed,
            threshold=float(e["threshold"]),
            default_threshold=default_thr,
            distance_bins=distance_bins,
        )

        record = {
            "run_key": rk,
            "mode": e["mode"],
            "readout_tag": e["readout_tag"],
            "pair_representation": e["pair_representation"],
            "mlp_hidden_size": int(e["mlp_hidden_size"]),
            "condition": e["condition"],
            "seed": int(e["seed"]),
            "best_epoch": int(e["best_epoch"]),
            "checkpoint_dir": e["checkpoint_dir"],
            "checkpoint_sha256": e["checkpoint_sha256"],
            "predictions_path": str(pred_gz.relative_to(repo_root)),
            "encoder_path_remapped": bool(load_info["remapped"]),
            "infer_seconds": round(infer_sec, 3),
            **metrics,
        }
        tmp_m = meta_json.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(record, indent=2), encoding="utf-8")
        os.replace(tmp_m, meta_json)

        per_run_records.append(record)
        completed_new += 1
        print(
            f"[stage10 {idx:02d}/{len(entries)}] DONE {rk} ({infer_sec:.2f}s) | "
            f"thr={e['threshold']:.4f} | E2E F1={record['e2e_f1']*100:.2f}% "
            f"AP={record['e2e_ap']*100:.2f}% | PM-AP={record['participant_matched_ap']*100:.2f}%",
            flush=True,
        )

    # Save shared candidate metadata once
    cand_meta_path = pred_dir / "candidate_metadata.jsonl.gz"
    if ref_candidate_keys is not None and not cand_meta_path.exists():
        build_and_save_candidate_metadata_gz(ref_candidate_keys, ho_gold, ho_parsed, cand_meta_path)

    total_sec = round(time.perf_counter() - t_all, 3)

    # Log inference completion
    access_entries = json.loads(access_log_path.read_text(encoding="utf-8")).get("events", [])
    access_entries.append(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": "locked_held_out_inference_complete",
            "total_checkpoints": len(per_run_records),
            "completed_new": completed_new,
            "skipped_cached": skipped_cached,
            "candidate_event_pairs": len(ref_candidate_keys) if ref_candidate_keys else 0,
            "deterministic_repeat_check": deterministic_check_result,
            "elapsed_seconds": total_sec,
        }
    )
    access_log_path.write_text(
        json.dumps({"stage": "10", "split": "held_out_eval", "events": access_entries}, indent=2),
        encoding="utf-8",
    )

    return {
        "total_checkpoints": len(per_run_records),
        "completed_new": completed_new,
        "skipped_cached": skipped_cached,
        "candidate_parity_verified": True,
        "num_event_candidates": len(ref_candidate_keys) if ref_candidate_keys else 0,
        "deterministic_repeat_check": deterministic_check_result,
        "elapsed_seconds": total_sec,
        "gpu_telemetry": query_gpu_telemetry(),
        "records": per_run_records,
    }
