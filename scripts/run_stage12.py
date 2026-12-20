#!/usr/bin/env python3
"""Stage 12 CLI Runner — External Cross-Corpus Transfer Evaluation on EventStoryLine v0.9 (ESL).

Phases:
  --phase prepare  : Parse ESL v0.9, build L=512 windows & candidates, run MAVEN-train overlap audit,
                     build topic-disjoint 5-fold + dev manifest, and verify all 24 imported encoder SHA-256s.
  --phase pilot    : Short dev-only technical pilot on M0 (Fold 0 train -> Topics 37, 41 dev ONLY;
                     ZERO test-fold access!) to measure runtime, VRAM, and verify optimization settings.
  --phase train    : Resumable ESL downstream training + OOF test inference (supports --conditions, --modes,
                     --seeds, --folds filters for parallel multi-GPU execution).
  --phase analyze  : Compute pooled OOF micro metrics, paired topic-level & doc-level bootstraps
                     (Holm-Bonferroni), independent ESL Layer-6 linear probes A/B/C, stratified & rare/OOV
                     metrics, real-data error examples, fairness audit, and all 7 PNG+PDF figures.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.stage12_analysis import (
    collect_esl_error_examples,
    compute_paired_cluster_bootstrap,
    compute_pooled_oof_seed_metrics,
    run_esl_independent_linear_probes,
)
from src.stage12_esl_dataset import (
    build_esl_split_manifest,
    build_esl_windows_and_candidates,
    load_esl_processed_artifacts,
    parse_esl_v09_corpus,
    run_esl_vs_maven_train_overlap_audit,
    save_esl_processed_artifacts,
    sha256_file,
)
from src.stage12_plotting import generate_all_stage12_figures
from src.stage12_trainer import (
    resolve_stage12_encoder_checkpoints,
    run_single_esl_fold,
    verify_all_stage12_imported_checkpoints,
)


def _atomic_write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    tmp.replace(path)


def _append_exec_log(log_path: Path, entry: Dict[str, object]) -> None:
    entries = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else []
    entries.append(entry)
    _atomic_write_json(log_path, entries)


def phase_prepare(cfg: Dict, repo_root: Path, report_dir: Path, proc_dir: Path) -> Dict[str, object]:
    print("\n==================== STAGE 12 PHASE: PREPARE, AUDIT, OVERLAP & CHECKPOINT VERIFICATION ====================", flush=True)
    t0 = time.perf_counter()
    ds_cfg = cfg["dataset"]
    arch_p = repo_root / ds_cfg["archive_path"]
    actual_sha = sha256_file(arch_p)
    assert actual_sha == ds_cfg["archive_sha256"], f"ESL archive SHA mismatch: {actual_sha}"

    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]), add_prefix_space=True)
    docs, parse_audit = parse_esl_v09_corpus(
        annotated_dir=repo_root / ds_cfg["annotated_dir"],
        eval_extended_dir=repo_root / ds_cfg["eval_extended_dir"],
        tokenizer=tok,
    )

    overlap_audit, maven_triggers = run_esl_vs_maven_train_overlap_audit(
        esl_docs=docs,
        maven_train_parsed_jsonl=repo_root / cfg["inputs"]["maven_train_parsed_jsonl"],
    )
    _atomic_write_json(report_dir / "overlap_audit.json", overlap_audit)

    windows, golds, window_audit = build_esl_windows_and_candidates(
        docs=docs,
        tokenizer=tok,
        window_length=int(ds_cfg["window_length"]),
        overlap_tokens=int(ds_cfg["window_overlap_tokens"]),
        maven_train_triggers=maven_triggers,
    )
    saved_meta = save_esl_processed_artifacts(windows, golds, proc_dir)

    split_manifest = build_esl_split_manifest(
        docs=docs,
        window_items=windows,
        gold_records=golds,
        dev_topics=ds_cfg["dev_topics"],
        cv_folds_cfg=ds_cfg["cv_folds"],
    )
    _atomic_write_json(report_dir / "split_manifest.json", split_manifest)

    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": ds_cfg["name"],
        "version": ds_cfg["version"],
        "source_url": ds_cfg["source_url"],
        "archive_path": ds_cfg["archive_path"],
        "archive_sha256": actual_sha,
        "license": ds_cfg["license"],
        "primary_evaluation_convention": ds_cfg["primary_convention"],
        "references": [
            "Caselli & Vossen (CNS @ EMNLP 2016): The Storyline Annotation and Representation Scheme (StaR): A Proposal",
            "Caselli & Vossen (EventStory @ ACL 2017): The Event StoryLine Corpus: A New Benchmark for Causal and Temporal Relation Extraction",
            "Gao, Choubey & Huang (NAACL 2019): Modeling Document-level Causal Structures for Event Causal Relation Identification",
            "Phu & Nguyen (NAACL 2021): Graph Convolutional Networks for Event Causality Identification with Rich Document-level Structures",
            "Cao et al. (ACL 2021): Knowledge-Enriched Event Causality Identification via Latent Structure Induction",
        ],
        "processed_artifacts": saved_meta,
    }
    _atomic_write_json(report_dir / "dataset_provenance.json", provenance)
    _atomic_write_json(
        report_dir / "dataset_audit.json",
        {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "parse_audit": parse_audit,
            "window_audit": window_audit,
        },
    )

    enc_map = resolve_stage12_encoder_checkpoints(cfg, repo_root)
    ckpt_ver = verify_all_stage12_imported_checkpoints(enc_map, cfg["conditions"]["all"])
    _atomic_write_json(report_dir / "checkpoint_verification.json", ckpt_ver)
    assert ckpt_ver["all_verified"], "One or more imported intermediate encoder checkpoints failed verification!"

    elapsed = round(time.perf_counter() - t0, 3)
    print(
        f"[stage12:prepare] DONE in {elapsed:.2f}s | docs={parse_audit['num_documents']} mentions={parse_audit['num_event_mentions']} "
        f"pos={parse_audit['extended_total_causal_pairs']} (intra={parse_audit['extended_intra_sentence_pairs']}, cross={parse_audit['extended_cross_sentence_pairs']}) | "
        f"cov={window_audit['causal_pair_coverage_ceiling_pct']:.2f}% | exact_dups={overlap_audit['article_text_duplication']['exact_normalized_text_matches']} | "
        f"ckpts_verified={ckpt_ver['num_entries_checked']}/{ckpt_ver['num_entries_checked']}",
        flush=True,
    )
    return {"elapsed_seconds": elapsed, "ckpt_verified": ckpt_ver["all_verified"]}


def phase_pilot(cfg: Dict, repo_root: Path, report_dir: Path, proc_dir: Path, device: torch.device) -> Dict[str, object]:
    """Dev-only M0 technical pilot on Fold 0 train -> Dev Topics (37, 41) ONLY (ZERO test-fold access!)."""
    print("\n==================== STAGE 12 PHASE: DEV-ONLY TECHNICAL PILOT (M0, ZERO TEST ACCESS) ====================", flush=True)
    t0 = time.perf_counter()
    windows, golds = load_esl_processed_artifacts(proc_dir)
    split_man = json.loads((report_dir / "split_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]), add_prefix_space=True)
    pad_id = int(tok.pad_token_id)

    f0 = split_man["folds"][0]
    tr_t = set(f0["train_topics"])
    dv_t = set(f0["dev_topics"])
    tr_wins = [w for w in windows if str(w["topic_id"]) in tr_t]
    dv_wins = [w for w in windows if str(w["topic_id"]) in dv_t]
    dv_gold = [g for g in golds if str(g["topic_id"]) in dv_t]

    pilot_out = {"generated_utc": datetime.now(timezone.utc).isoformat(), "test_topics_accessed": False, "runs": {}}
    for mode in ("frozen", "finetuned"):
        res = run_single_esl_fold(
            condition="M0",
            mode=mode,
            seed=42,
            fold_id=0,
            encoder_checkpoint=str(cfg["model"]["base_checkpoint"]),
            train_windows=tr_wins,
            dev_windows=dv_wins,
            dev_gold=dv_gold,
            test_windows=[],
            test_gold=[],
            pad_token_id=pad_id,
            cfg=cfg,
            device=device,
            pred_out_path=report_dir / "pilot_unused.jsonl",
            ckpt_out_dir=None,
            save_checkpoint_weights=False,
            evaluate_test=False,
        )
        pilot_out["runs"][mode] = res
        print(
            f"[stage12:pilot] M0 {mode:9s} | wall={res['wall_seconds']:.2f}s VRAM={res['peak_vram_mb']:.0f}MB "
            f"best_ep={res['best_epoch']} dev_thr={res['dev_selected_threshold']:.2f} "
            f"dev_F1={res['dev_e2e_f1']*100:.2f}% dev_AP={res['dev_e2e_ap']*100:.2f}% skips={res['nonfinite_skips']}",
            flush=True,
        )

    frz_s = float(pilot_out["runs"]["frozen"]["wall_seconds"])
    ft_s = float(pilot_out["runs"]["finetuned"]["wall_seconds"])
    pilot_out["runtime_estimates_minutes"] = {
        "primary_120_runs_1gpu_min": round((60 * frz_s + 60 * ft_s) / 60.0, 2),
        "primary_120_runs_2gpu_min": round((60 * frz_s + 60 * ft_s) / 120.0, 2),
        "full_270_runs_1gpu_min": round((135 * frz_s + 135 * ft_s) / 60.0, 2),
        "full_270_runs_2gpu_min": round((135 * frz_s + 135 * ft_s) / 120.0, 2),
    }
    pilot_out["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    _atomic_write_json(report_dir / "pilot_diagnostics.json", pilot_out)
    print(f"[stage12:pilot] Runtime estimates: {pilot_out['runtime_estimates_minutes']}", flush=True)
    return pilot_out


def phase_train(
    cfg: Dict,
    repo_root: Path,
    report_dir: Path,
    proc_dir: Path,
    ckpt_root: Path,
    device: torch.device,
    conds_filter: Optional[Sequence[str]] = None,
    modes_filter: Optional[Sequence[str]] = None,
    seeds_filter: Optional[Sequence[int]] = None,
    folds_filter: Optional[Sequence[int]] = None,
) -> Dict[str, Dict]:
    print("\n==================== STAGE 12 PHASE: ESL 5-FOLD TRANSFER TRAINING & OOF INFERENCE ====================", flush=True)
    windows, golds = load_esl_processed_artifacts(proc_dir)
    split_man = json.loads((report_dir / "split_manifest.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]), add_prefix_space=True)
    pad_id = int(tok.pad_token_id)
    enc_map = resolve_stage12_encoder_checkpoints(cfg, repo_root)

    conds = list(conds_filter) if conds_filter else list(cfg["conditions"]["all"])
    modes = list(modes_filter) if modes_filter else list(cfg["conditions"]["modes"])
    seeds = [int(s) for s in seeds_filter] if seeds_filter else [int(s) for s in cfg["conditions"]["seeds"]]
    fold_ids = [int(f) for f in folds_filter] if folds_filter else [int(f["fold"]) for f in split_man["folds"]]

    rec_dir = report_dir / "fold_records"
    pred_dir = report_dir / "predictions"
    rec_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    # Pre-group windows and gold by topic
    wins_by_topic: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for w in windows:
        wins_by_topic[str(w["topic_id"])].append(w)
    gold_by_topic: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for g in golds:
        gold_by_topic[str(g["topic_id"])].append(g)

    dv_t = set(split_man["dev_topics"])
    dv_wins = [w for t in sorted(dv_t, key=int) for w in wins_by_topic[t]]
    dv_gold = [g for t in sorted(dv_t, key=int) for g in gold_by_topic[t]]

    completed: Dict[str, Dict] = {}
    for mode in modes:
        for cond in conds:
            for s in seeds:
                enc_ckpt = str(enc_map[cond][s]["checkpoint"])
                for fid in fold_ids:
                    fspec = split_man["folds"][fid]
                    rk = f"{mode}_{cond}_s{s}_f{fid}"
                    rec_p = rec_dir / f"{rk}.json"
                    pred_p = pred_dir / f"{rk}.jsonl"
                    if rec_p.exists() and pred_p.exists():
                        completed[rk] = json.loads(rec_p.read_text(encoding="utf-8"))
                        continue

                    tr_wins = [w for t in fspec["train_topics"] for w in wins_by_topic[t]]
                    te_wins = [w for t in fspec["test_topics"] for w in wins_by_topic[t]]
                    te_gold = [g for t in fspec["test_topics"] for g in gold_by_topic[t]]

                    # Save full weights for primary finetuned seed 42 fold 0 + all frozen pair_heads & histories
                    save_w = (mode == "frozen") or (cond in cfg["conditions"]["primary"] and s == 42 and fid == 0)
                    row = run_single_esl_fold(
                        condition=cond,
                        mode=mode,
                        seed=s,
                        fold_id=fid,
                        encoder_checkpoint=enc_ckpt,
                        train_windows=tr_wins,
                        dev_windows=dv_wins,
                        dev_gold=dv_gold,
                        test_windows=te_wins,
                        test_gold=te_gold,
                        pad_token_id=pad_id,
                        cfg=cfg,
                        device=device,
                        pred_out_path=pred_p,
                        ckpt_out_dir=ckpt_root / mode / cond / f"seed{s}_fold{fid}",
                        save_checkpoint_weights=save_w,
                        evaluate_test=True,
                    )
                    row["predictions_path"] = f"reports/stage12/predictions/{rk}.jsonl"
                    _atomic_write_json(rec_p, row)
                    completed[rk] = row
                    print(
                        f"[stage12:train] DONE {rk:26s} ({row['wall_seconds']:5.1f}s) | ep={row['best_epoch']:2d} thr={row['dev_selected_threshold']:.2f} "
                        f"| test E2E F1={row['test_e2e_f1']*100:5.2f}% AP={row['test_e2e_ap']*100:5.2f}% "
                        f"(intra={row['test_intra_e2e_f1']*100:5.2f}%, cross={row['test_cross_e2e_f1']*100:5.2f}%)",
                        flush=True,
                    )
    return completed


def phase_analyze(cfg: Dict, repo_root: Path, report_dir: Path, proc_dir: Path, device: torch.device) -> Dict[str, object]:
    print("\n==================== STAGE 12 PHASE: POOLED OOF ANALYSIS, BOOTSTRAPS, PROBES & 7 FIGURES ====================", flush=True)
    t0 = time.perf_counter()
    windows, golds = load_esl_processed_artifacts(proc_dir)
    split_man = json.loads((report_dir / "split_manifest.json").read_text(encoding="utf-8"))
    dataset_audit = json.loads((report_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]), add_prefix_space=True)
    pad_id = int(tok.pad_token_id)

    cv_topic_set = set(split_man["cv_topics"])
    cv_golds = [g for g in golds if str(g["topic_id"]) in cv_topic_set]

    rec_dir = report_dir / "fold_records"
    pred_dir = report_dir / "predictions"
    all_fold_recs: List[Dict[str, object]] = []
    by_mcs: Dict[Tuple[str, str, int], List[Dict[str, object]]] = defaultdict(list)
    head_init_groups: Dict[Tuple[str, int, int], Set[str]] = defaultdict(set)
    cand_count_groups: Dict[int, Set[int]] = defaultdict(set)
    frozen_immut_all = True
    total_skips = 0
    total_wall = 0.0

    for p in sorted(rec_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        # Drop verbose per-epoch history for flat CSV
        flat = {k: v for k, v in rec.items() if k != "history"}
        all_fold_recs.append(flat)
        by_mcs[(str(rec["mode"]), str(rec["condition"]), int(rec["seed"]))].append(rec)
        head_init_groups[(str(rec["mode"]), int(rec["seed"]), int(rec["fold"]))].add(str(rec["init_pair_head_sha256"]))
        cand_count_groups[int(rec["fold"])].add(int(rec["num_test_predictions"]))
        if str(rec["mode"]) == "frozen" and not bool(rec.get("frozen_encoder_immutable")):
            frozen_immut_all = False
        total_skips += int(rec.get("nonfinite_skips", 0))
        total_wall += float(rec.get("wall_seconds", 0.0))

    _write_csv(report_dir / "fold_results.csv", all_fold_recs)

    # 1. Pooled out-of-fold micro metrics per (mode, condition, seed)
    seed_rows: List[Dict[str, object]] = []
    oof_preds_by_key: Dict[Tuple[str, str, int], List[Dict[str, object]]] = {}
    for (mode, cond, s), frecs in sorted(by_mcs.items()):
        frecs_s = sorted(frecs, key=lambda x: int(x["fold"]))
        if len(frecs_s) != 5:
            continue
        ppaths = [
            (int(r["fold"]), pred_dir / f"{mode}_{cond}_s{s}_f{int(r['fold'])}.jsonl", float(r["dev_selected_threshold"]))
            for r in frecs_s
        ]
        oof_m, pooled = compute_pooled_oof_seed_metrics(frecs_s, ppaths, cv_golds)
        oof_preds_by_key[(mode, cond, s)] = pooled
        seed_rows.append(
            {
                "mode": mode,
                "condition": cond,
                "seed": s,
                "epochs_by_fold": ",".join(str(int(r["best_epoch"])) for r in frecs_s),
                "thresholds_by_fold": ",".join(f"{float(r['dev_selected_threshold']):.2f}" for r in frecs_s),
                "total_wall_seconds": round(sum(float(r["wall_seconds"]) for r in frecs_s), 2),
                **oof_m,
            }
        )
    _write_csv(report_dir / "downstream_results.csv", seed_rows)

    # 2. Aggregate across seeds
    metrics_agg = [
        "e2e_f1", "e2e_ap", "e2e_precision", "e2e_recall", "cand_f1", "cand_ap", "mean_fold_e2e_f1",
        "intra_e2e_f1", "intra_e2e_ap", "intra_cand_f1", "intra_cand_ap",
        "cross_e2e_f1", "cross_e2e_ap", "cross_cand_f1", "cross_cand_ap",
        "participant_matched_ap", "group0_fpr", "group1_fpr", "group2_fpr",
        "precondition_recall", "falling_action_recall",
        "dist_near_0_15_recall", "dist_mid_16_60_recall", "dist_far_61_plus_recall",
        "rare_trigger_recall", "common_trigger_recall", "maven_oov_trigger_recall", "maven_iv_trigger_recall",
    ]
    agg_rows: List[Dict[str, object]] = []
    by_mc: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for r in seed_rows:
        by_mc[(str(r["mode"]), str(r["condition"]))].append(r)

    cond_order = list(cfg["conditions"]["all"])
    for mode in ("frozen", "finetuned"):
        for cond in cond_order:
            rs = sorted(by_mc.get((mode, cond), []), key=lambda x: int(x["seed"]))
            if not rs:
                continue
            ar: Dict[str, object] = {
                "mode": mode,
                "condition": cond,
                "num_seeds": len(rs),
                "seeds": ",".join(str(int(x["seed"])) for x in rs),
            }
            for m in metrics_agg:
                vals = np.array([float(x[m]) * 100.0 for x in rs], dtype=np.float64)
                ar[f"{m}_mean_pct"] = round(float(np.mean(vals)), 4)
                ar[f"{m}_std_pp"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
                ar[f"{m}_min_pct"] = round(float(np.min(vals)), 4)
                ar[f"{m}_max_pct"] = round(float(np.max(vals)), 4)
            agg_rows.append(ar)
    _write_csv(report_dir / "aggregate_results.csv", agg_rows)

    # Stratified results long CSV
    strat_fields = [
        ("intra_e2e_f1", "Intra-sentence E2E F1"), ("intra_e2e_ap", "Intra-sentence E2E AP"),
        ("cross_e2e_f1", "Cross-sentence E2E F1"), ("cross_e2e_ap", "Cross-sentence E2E AP"),
        ("participant_matched_ap", "Participant-matched edge AP"),
        ("group0_fpr", "Group 0 FPR"), ("group1_fpr", "Group 1 FPR"), ("group2_fpr", "Group 2 FPR"),
        ("precondition_recall", "PRECONDITION recall"), ("falling_action_recall", "FALLING_ACTION recall"),
        ("dist_near_0_15_recall", "Distance 0-15w recall"), ("dist_mid_16_60_recall", "Distance 16-60w recall"),
        ("dist_far_61_plus_recall", "Distance 61+w recall"),
        ("rare_trigger_recall", "Rare trigger (freq<=2) recall"), ("common_trigger_recall", "Common trigger (freq>2) recall"),
        ("maven_oov_trigger_recall", "MAVEN-OOV trigger recall"), ("maven_iv_trigger_recall", "MAVEN-in-vocab trigger recall"),
    ]
    strat_rows = []
    for ar in agg_rows:
        for k, desc in strat_fields:
            strat_rows.append(
                {
                    "mode": ar["mode"],
                    "condition": ar["condition"],
                    "stratum": k,
                    "description": desc,
                    "mean_pct": ar[f"{k}_mean_pct"],
                    "std_pp": ar[f"{k}_std_pp"],
                    "min_pct": ar[f"{k}_min_pct"],
                    "max_pct": ar[f"{k}_max_pct"],
                }
            )
    _write_csv(report_dir / "stratified_results.csv", strat_rows)

    # 3. Paired seed & fold differences
    ev_cfg = cfg["evaluation"]
    comps_all: List[Tuple[str, str, str]] = (
        [(c[0], c[1], "primary") for c in ev_cfg["primary_frozen_comparisons"]]
        + [(c[0], c[1], "secondary") for c in ev_cfg["secondary_comparisons"]]
        + [(c[0], c[1], "masking") for c in ev_cfg["masking_comparisons"]]
    )
    seeds = [int(s) for s in cfg["conditions"]["seeds"]]
    seed_lookup = {(str(r["mode"]), str(r["condition"]), int(r["seed"])): r for r in seed_rows}
    fold_lookup = {(str(r["mode"]), str(r["condition"]), int(r["seed"]), int(r["fold"])): r for r in all_fold_recs}

    paired_rows: List[Dict[str, object]] = []
    for mode in ("frozen", "finetuned"):
        for cb, ca, fam in comps_all:
            eff_fam = fam if (mode == "frozen" or fam != "primary") else "secondary"
            if not all((mode, cb, s) in seed_lookup and (mode, ca, s) in seed_lookup for s in seeds):
                continue
            df1s = [(float(seed_lookup[(mode, cb, s)]["e2e_f1"]) - float(seed_lookup[(mode, ca, s)]["e2e_f1"])) * 100.0 for s in seeds]
            daps = [(float(seed_lookup[(mode, cb, s)]["e2e_ap"]) - float(seed_lookup[(mode, ca, s)]["e2e_ap"])) * 100.0 for s in seeds]
            dins = [(float(seed_lookup[(mode, cb, s)]["intra_e2e_f1"]) - float(seed_lookup[(mode, ca, s)]["intra_e2e_f1"])) * 100.0 for s in seeds]
            dcrs = [(float(seed_lookup[(mode, cb, s)]["cross_e2e_f1"]) - float(seed_lookup[(mode, ca, s)]["cross_e2e_f1"])) * 100.0 for s in seeds]
            dpms = [(float(seed_lookup[(mode, cb, s)]["participant_matched_ap"]) - float(seed_lookup[(mode, ca, s)]["participant_matched_ap"])) * 100.0 for s in seeds]

            # Per-fold sign consistency (out of 5 folds, using seed-averaged fold F1)
            folds_pos = 0
            for fid in range(5):
                fb = np.mean([float(fold_lookup[(mode, cb, s, fid)]["test_e2e_f1"]) for s in seeds])
                fa = np.mean([float(fold_lookup[(mode, ca, s, fid)]["test_e2e_f1"]) for s in seeds])
                if fb > fa:
                    folds_pos += 1

            prow: Dict[str, object] = {
                "mode": mode,
                "family": eff_fam,
                "comparison": f"{cb} - {ca}",
                "cond_b": cb,
                "cond_a": ca,
                "num_seeds": len(seeds),
                "f1_mean_diff_pp": round(float(np.mean(df1s)), 4),
                "f1_std_diff_pp": round(float(np.std(df1s, ddof=1)), 4),
                "f1_seeds_favoring_b": int(sum(x > 0 for x in df1s)),
                "f1_folds_favoring_b_out_of_5": int(folds_pos),
                "ap_mean_diff_pp": round(float(np.mean(daps)), 4),
                "ap_std_diff_pp": round(float(np.std(daps, ddof=1)), 4),
                "ap_seeds_favoring_b": int(sum(x > 0 for x in daps)),
                "intra_f1_mean_diff_pp": round(float(np.mean(dins)), 4),
                "cross_f1_mean_diff_pp": round(float(np.mean(dcrs)), 4),
                "pm_ap_mean_diff_pp": round(float(np.mean(dpms)), 4),
            }
            for s, df1, dap in zip(seeds, df1s, daps):
                prow[f"f1_diff_seed{s}_pp"] = round(df1, 4)
                prow[f"ap_diff_seed{s}_pp"] = round(dap, 4)
            paired_rows.append(prow)
    _write_csv(report_dir / "paired_seed_differences.csv", paired_rows)

    # 4. Exact 2,000-resample paired TOPIC-level bootstrap (primary) + DOC-level sensitivity bootstrap
    n_boot = int(ev_cfg["bootstrap_resamples"])
    b_seed = int(ev_cfg["bootstrap_seed"])
    boot_topic = compute_paired_cluster_bootstrap(
        oof_preds_by_key=oof_preds_by_key,
        cv_gold_records=cv_golds,
        modes=["frozen", "finetuned"],
        seeds=seeds,
        comparisons_with_family=comps_all,
        cluster_field="topic_id",
        num_resamples=n_boot,
        bootstrap_seed=b_seed,
    )
    boot_doc = compute_paired_cluster_bootstrap(
        oof_preds_by_key=oof_preds_by_key,
        cv_gold_records=cv_golds,
        modes=["frozen", "finetuned"],
        seeds=seeds,
        comparisons_with_family=comps_all,
        cluster_field="doc_id",
        num_resamples=n_boot,
        bootstrap_seed=b_seed,
    )
    all_boot = boot_topic + boot_doc
    _write_csv(report_dir / "bootstrap_results.csv", all_boot)

    # 5. Independent 5-fold OOF ESL Layer-6 Linear Probes (A, B, C directional)
    probe_cache = report_dir / "esl_probe_results.csv"
    enc_map = resolve_stage12_encoder_checkpoints(cfg, repo_root)
    probe_conds = [c for c in ["M0", "M2-S11", "M7", "M8", "M2-S9B", "M3", "M5"] if any(r["condition"] == c for r in seed_rows)]
    probe_rows = run_esl_independent_linear_probes(
        encoder_map=enc_map,
        conditions_to_probe=probe_conds,
        seeds=seeds,
        window_items=windows,
        split_manifest=split_man,
        pad_token_id=pad_id,
        device=device,
        c_reg=1.0,
    )
    _write_csv(probe_cache, probe_rows)

    # 6. Representative real-data error examples (M2-S11, M7, M8)
    err_ex = {
        "frozen_seed42": collect_esl_error_examples(oof_preds_by_key, repo_root / cfg["dataset"]["annotated_dir"], mode="frozen", seed=42),
        "finetuned_seed42": collect_esl_error_examples(oof_preds_by_key, repo_root / cfg["dataset"]["annotated_dir"], mode="finetuned", seed=42),
    }
    _atomic_write_json(report_dir / "error_examples.json", err_ex)

    # 7. Fairness audit
    fairness = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "12",
        "maven_held_out_eval_accessed": False,
        "total_fold_runs": len(all_fold_recs),
        "total_pooled_seed_runs": len(seed_rows),
        "all_frozen_encoders_immutable": frozen_immut_all,
        "all_paired_init_pair_head_identical": all(len(v) == 1 for v in head_init_groups.values()),
        "all_test_fold_candidate_counts_identical": all(len(v) == 1 for v in cand_count_groups.values()),
        "total_nonfinite_amp_skips": total_skips,
        "total_train_eval_wall_seconds": round(total_wall, 2),
        "all_fairness_invariants_passed": bool(
            frozen_immut_all
            and all(len(v) == 1 for v in head_init_groups.values())
            and all(len(v) == 1 for v in cand_count_groups.values())
            and total_skips == 0
        ),
    }
    _atomic_write_json(report_dir / "fairness_audit.json", fairness)

    # 8. Build synthesis maps for Fig 7 from Stage 10 & Stage 11 paired CSVs (strictly within-protocol deltas!)
    s10_pmap: Dict[str, float] = {}
    s10_p = repo_root / "reports/stage10/paired_seed_differences.csv"
    if s10_p.exists():
        with s10_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if str(r.get("readout_tag")) == "relational_h128":
                    s10_pmap[f"{r['mode']}_{r['comparison']}"] = float(r["f1_mean_diff_pp"])
    s11_pmap: Dict[str, float] = {}
    s11_p = repo_root / "reports/stage11/paired_seed_differences.csv"
    if s11_p.exists():
        with s11_p.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if str(r.get("regime_tag")) == "full_100pct":
                    s11_pmap[f"{r['mode']}_{r['comparison']}"] = float(r["f1_mean_diff_pp"])
    s12_pmap = {f"{r['mode']}_{r['comparison']}": float(r["f1_mean_diff_pp"]) for r in paired_rows}

    fig_man = generate_all_stage12_figures(
        dataset_audit=dataset_audit,
        split_manifest=split_man,
        seed_rows=seed_rows,
        fold_rows=all_fold_recs,
        agg_rows=agg_rows,
        paired_rows=paired_rows,
        boot_rows=boot_topic,
        probe_rows=probe_rows,
        cond_order=cond_order,
        s10_paired_map=s10_pmap,
        s11_paired_map=s11_pmap,
        s12_paired_map=s12_pmap,
        figures_dir=report_dir / "figures",
    )

    # 9. Summary JSON
    b_tmap = {(str(r["mode"]), str(r["comparison"])): r for r in boot_topic if str(r["seed"]) == "seed_avg"}
    b_dmap = {(str(r["mode"]), str(r["comparison"])): r for r in boot_doc if str(r["seed"]) == "seed_avg"}
    p_lkp = {(str(r["mode"]), str(r["comparison"])): r for r in paired_rows}
    a_lkp = {(str(r["mode"]), str(r["condition"])): r for r in agg_rows}

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "12",
        "dataset": "EventStoryLine v0.9",
        "maven_held_out_eval_accessed": False,
        "fairness_all_passed": fairness["all_fairness_invariants_passed"],
        "total_fold_runs": len(all_fold_recs),
        "total_wall_seconds": round(total_wall, 2),
        "analyze_seconds": round(time.perf_counter() - t0, 3),
        "aggregate_by_mode_condition": {
            mode: {
                c: {
                    "e2e_f1_mean_pct": a_lkp[(mode, c)]["e2e_f1_mean_pct"],
                    "e2e_f1_std_pp": a_lkp[(mode, c)]["e2e_f1_std_pp"],
                    "e2e_ap_mean_pct": a_lkp[(mode, c)]["e2e_ap_mean_pct"],
                    "e2e_ap_std_pp": a_lkp[(mode, c)]["e2e_ap_std_pp"],
                    "intra_e2e_f1_mean_pct": a_lkp[(mode, c)]["intra_e2e_f1_mean_pct"],
                    "cross_e2e_f1_mean_pct": a_lkp[(mode, c)]["cross_e2e_f1_mean_pct"],
                    "participant_matched_ap_mean_pct": a_lkp[(mode, c)]["participant_matched_ap_mean_pct"],
                }
                for c in cond_order
                if (mode, c) in a_lkp
            }
            for mode in ("frozen", "finetuned")
        },
        "key_topic_bootstrap_contrasts": {
            f"{mode}_{comp}": {
                "f1_diff_pp": b_tmap[(mode, comp)]["f1_diff_pp"],
                "f1_seed_std_pp": p_lkp[(mode, comp)]["f1_std_diff_pp"],
                "f1_seeds_pos": p_lkp[(mode, comp)]["f1_seeds_favoring_b"],
                "f1_folds_pos": p_lkp[(mode, comp)]["f1_folds_favoring_b_out_of_5"],
                "topic_ci_f1": [b_tmap[(mode, comp)]["f1_ci_low_pp"], b_tmap[(mode, comp)]["f1_ci_high_pp"]],
                "topic_p_f1": b_tmap[(mode, comp)]["f1_p_value"],
                "topic_p_holm_f1": b_tmap[(mode, comp)]["f1_p_holm"],
                "doc_ci_f1": [b_dmap[(mode, comp)]["f1_ci_low_pp"], b_dmap[(mode, comp)]["f1_ci_high_pp"]],
                "doc_p_f1": b_dmap[(mode, comp)]["f1_p_value"],
                "ap_diff_pp": b_tmap[(mode, comp)]["ap_diff_pp"],
                "ap_seed_std_pp": p_lkp[(mode, comp)]["ap_std_diff_pp"],
                "topic_ci_ap": [b_tmap[(mode, comp)]["ap_ci_low_pp"], b_tmap[(mode, comp)]["ap_ci_high_pp"]],
                "topic_p_ap": b_tmap[(mode, comp)]["ap_p_value"],
                "topic_p_holm_ap": b_tmap[(mode, comp)]["ap_p_holm"],
            }
            for (mode, comp) in sorted(b_tmap.keys())
        },
        "esl_linear_probe_summary": {
            pf: {
                c: {
                    "f1_or_acc_mean_pct": round(float(np.mean([float(r["f1_or_acc_pct"]) for r in probe_rows if r["probe_family"] == pf and r["condition"] == c])), 3),
                    "ap_mean_pct": round(float(np.mean([float(r["ap_pct"]) for r in probe_rows if r["probe_family"] == pf and r["condition"] == c])), 3),
                    "auroc_mean_pct": round(float(np.mean([float(r["auroc_pct"]) for r in probe_rows if r["probe_family"] == pf and r["condition"] == c])), 3),
                }
                for c in probe_conds
            }
            for pf in ("esl_probe_A_participation", "esl_probe_B_participant_matched_edge", "esl_probe_C_directional_rank")
        },
        "figures": fig_man,
    }
    _atomic_write_json(report_dir / "summary.json", summary)
    print(f"[stage12:analyze] COMPLETE in {summary['analyze_seconds']:.2f}s | figures={len(fig_man)} | fairness={fairness['all_fairness_invariants_passed']}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 12 External Cross-Corpus Transfer on EventStoryLine v0.9")
    parser.add_argument("--config", type=str, default="configs/stage12.yaml")
    parser.add_argument("--phase", type=str, choices=["prepare", "pilot", "train", "analyze", "all"], default="all")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conditions", type=str, nargs="*", default=None)
    parser.add_argument("--modes", type=str, nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--folds", type=int, nargs="*", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    report_dir = REPO_ROOT / cfg["outputs"]["reports_dir"]
    proc_dir = REPO_ROOT / cfg["outputs"]["processed_dir"]
    ckpt_root = REPO_ROOT / cfg["outputs"]["checkpoints_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    exec_log = report_dir / "execution_log.json"
    device = torch.device(args.device)

    if args.phase in ("prepare", "all"):
        res = phase_prepare(cfg, REPO_ROOT, report_dir, proc_dir)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "prepare", **res})

    if args.phase in ("pilot", "all"):
        res = phase_pilot(cfg, REPO_ROOT, report_dir, proc_dir, device)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "pilot", "elapsed_seconds": res["elapsed_seconds"], "estimates": res["runtime_estimates_minutes"]})

    if args.phase in ("train", "all"):
        t0 = time.perf_counter()
        res = phase_train(cfg, REPO_ROOT, report_dir, proc_dir, ckpt_root, device, conds_filter=args.conditions, modes_filter=args.modes, seeds_filter=args.seeds, folds_filter=args.folds)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "train", "runs": len(res), "conditions": args.conditions, "modes": args.modes, "elapsed_seconds": round(time.perf_counter() - t0, 3)})

    if args.phase in ("analyze", "all"):
        res = phase_analyze(cfg, REPO_ROOT, report_dir, proc_dir, device)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "analyze", "elapsed_seconds": res["analyze_seconds"]})


if __name__ == "__main__":
    main()
