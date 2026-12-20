#!/usr/bin/env python3
"""Stage 11 Runner: Explicit Directional Causal-Relation Supervision as Auxiliary Intermediate Pre-training.

Phases:
  - ``audit``:            Pair sampling, visibility filter, and M8 constrained graph rewiring audit
                          -> ``pair_sampling_audit.json``.
  - ``pilot``:            50-update technical pilot on M7 (seed 42) + lambda=0 equivalence check
                          -> ``pilot_diagnostics.json`` (freezes ``lambda`` before main training).
  - ``train_mlm``:        Resumable 500-update joint pre-training across M2, M7, M8, M7_25pct, M8_25pct
                          (seeds 42, 137, 2026). Supports ``--seeds`` / ``--conditions`` for multi-GPU.
  - ``train_downstream``: Resumable downstream evaluation (relational_h128, frozen + finetuned)
                          strictly on ``internal_dev`` across 100%, 25% reduced, 10% reduced, and
                          25% annotation-budget-matched regimes.
  - ``analyze``:          Consolidate all CSV/JSON artifacts, fairness audit, Layer-6 repr similarity
                          & independent Probes A/B/C, 2,000-resample paired document bootstraps with
                          Holm-Bonferroni adjustment, and all 8 PNG+PDF figures.
  - ``all``:              Run ``audit -> pilot -> train_mlm -> train_downstream -> analyze``.

STRICT DATA POLICY: ``held_out_eval`` is NEVER accessed in Stage 11.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import transformers
import yaml
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_parsed_documents
from src.downstream_dataset import load_downstream_jsonl_items, load_gold_event_pairs
from src.mlm_trainer import compute_state_dict_sha256, load_train_windows_jsonl
from src.representation_analysis import (
    _load_encoder_only,
    extract_all_layer_representations,
    prepare_unmasked_windows_for_repr,
)
from src.stage8b_analysis import verify_mlm_to_downstream_transfer
from src.stage11_analysis import (
    aggregate_stage11_downstream,
    compute_stage11_paired_differences_and_bootstraps,
    enrich_stage11_downstream_row_with_distance,
    run_stage11_repr_and_independent_probes,
)
from src.stage11_plotting import generate_all_stage11_figures
from src.stage11_relational import (
    build_constrained_shuffled_relation_graphs,
    build_mention_sent_id_lookup,
    build_true_doc_relation_graphs,
    run_pair_sampling_and_shuffling_audit,
)
from src.stage11_trainer import (
    _cleanup_cuda,
    run_single_stage11_downstream,
    run_stage11_technical_pilot,
    train_stage11_joint_mlm,
)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(fieldnames) if fieldnames is not None else list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, path)


def _read_csv(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _load_fixed_eval_records(path: Path) -> List[Dict]:
    recs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs


def _build_dev_strata_lookup(fixed_eval_records: Sequence[Dict], dev_parsed_docs) -> Dict[str, Dict[str, Set[int]]]:
    """Reconstruct dev MLM target strata (true_causal_trigger / other_event_trigger / non_event)."""
    # Reuse Stage 5/8B/9B convention if stored on fixed_eval_records; otherwise derive from parsed docs
    from src.tokenization import align_documents
    from src.windowing import build_corpus_windows
    from src.masking import WindowMaskInput

    tok = AutoTokenizer.from_pretrained("distilroberta-base", add_prefix_space=True)
    aligned = align_documents(dev_parsed_docs, tok)
    wres = build_corpus_windows(aligned, tok, max_length=512, overlap_fraction=0.0)
    dwins = wres[0] if isinstance(wres, tuple) else wres
    lookup: Dict[str, Dict[str, Set[int]]] = {}
    for dw in dwins:
        wmi = WindowMaskInput.from_document_window(dw)
        c_pos: Set[int] = set(wmi.causal_event_positions)
        o_pos: Set[int] = set(wmi.other_event_positions)
        non_ev = set(wmi.eligible_positions) - c_pos - o_pos
        lookup[wmi.window_id] = {
            "true_causal": c_pos,
            "other_event": o_pos,
            "non_event": non_ev,
        }
    return lookup


def _load_subset_doc_ids(cfg: Dict, repo_root: Path) -> Dict[str, Set[str]]:
    man = json.loads((repo_root / cfg["inputs"]["stage8a_subset_manifest_json"]).read_text(encoding="utf-8"))
    dkey = str(cfg["downstream"]["subset_draw_key"])
    draw = man["draws"][dkey]["subsets"]
    return {
        "10pct": set(draw["10pct"]["doc_ids"]),
        "25pct": set(draw["25pct"]["doc_ids"]),
    }


def _append_exec_log(log_path: Path, entry: Dict[str, object]) -> None:
    if log_path.exists():
        payload = json.loads(log_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "stage": "11",
            "held_out_eval_accessed": False,
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "platform": platform.platform(),
            },
            "runs": [],
        }
    payload["runs"].append(entry)
    _atomic_write_json(log_path, payload)


def _get_frozen_lambda(cfg: Dict, report_dir: Path) -> float:
    pilot_p = report_dir / "pilot_diagnostics.json"
    if pilot_p.exists():
        p = json.loads(pilot_p.read_text(encoding="utf-8"))
        return float(p["selected_frozen_lambda"])
    return float(cfg["relational_aux"]["frozen_lambda"])


def phase_audit(cfg: Dict, repo_root: Path, report_dir: Path) -> Dict[str, object]:
    print("\n==================== STAGE 11 PHASE: PAIR SAMPLING & M8 REWIRING AUDIT ====================", flush=True)
    t0 = time.perf_counter()
    inp = cfg["inputs"]
    train_docs = load_parsed_documents(repo_root / inp["train_parsed_jsonl"])
    train_wins = load_train_windows_jsonl(repo_root / inp["train_windows_jsonl"])
    aux_cfg = cfg["relational_aux"]
    mask_cfg = cfg["masking"]

    audit = run_pair_sampling_and_shuffling_audit(
        train_windows=train_wins,
        parsed_docs=train_docs,
        seeds=cfg["seeds"]["all_seeds"],
        mlm_rate=float(mask_cfg["mlm_rate"]),
        event_budget_cap=float(mask_cfg["event_budget_cap"]),
        target_neg_per_pos=int(aux_cfg["target_neg_per_pos"]),
        max_pos_per_window=int(aux_cfg["max_pos_per_window"]),
        max_pairs_per_window=int(aux_cfg["max_pairs_per_window"]),
        distance_match_tol_tokens=int(aux_cfg["distance_match_tol_tokens"]),
        m8_swap_passes=int(aux_cfg["m8_rewire_swap_passes"]),
        num_exposures_for_coverage=5,
    )
    audit["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    audit["held_out_eval_accessed"] = False
    _atomic_write_json(report_dir / "pair_sampling_audit.json", audit)
    rw42 = audit["m8_rewiring_audits"]["seed_42"]
    print(
        f"[stage11:audit] DONE in {audit['elapsed_seconds']:.2f}s | "
        f"M8 exact true overlap={rw42['accidental_true_edge_overlap_pct']:.2f}% | "
        f"within-sent M7={rw42['true_within_sent_pct']:.1f}% vs M8={rw42['shuffled_within_sent_pct']:.1f}% | "
        f"vis retention={audit['visibility_filter_effect_seed42_exp0']['retention_ratio_pct']:.1f}%",
        flush=True,
    )
    return audit


def phase_pilot(cfg: Dict, repo_root: Path, report_dir: Path, ckpt_root: Path, device: torch.device) -> Dict[str, object]:
    print("\n==================== STAGE 11 PHASE: 50-UPDATE TECHNICAL PILOT ====================", flush=True)
    t0 = time.perf_counter()
    inp = cfg["inputs"]
    train_docs = load_parsed_documents(repo_root / inp["train_parsed_jsonl"])
    train_wins = load_train_windows_jsonl(repo_root / inp["train_windows_jsonl"])
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]))
    true_graphs = build_true_doc_relation_graphs(train_docs)
    sent_lookup = build_mention_sent_id_lookup(train_docs)

    res = run_stage11_technical_pilot(
        cfg=cfg,
        train_windows=train_wins,
        tokenizer=tok,
        true_graphs=true_graphs,
        sent_lookup=sent_lookup,
        device=device,
        pilot_dir=ckpt_root / "pilot_tmp",
    )
    res["elapsed_seconds"] = round(time.perf_counter() - t0, 3)
    _atomic_write_json(report_dir / "pilot_diagnostics.json", res)
    print(
        f"[stage11:pilot] DONE in {res['elapsed_seconds']:.2f}s | "
        f"frozen_lambda={res['selected_frozen_lambda']} | "
        f"mean_ratio={res['mean_grad_norm_ratio_at_provisional']} | "
        f"overhead={res['overhead_pct']}% | rationale: {res['selection_rationale']}",
        flush=True,
    )
    return res


def phase_train_mlm(
    cfg: Dict,
    repo_root: Path,
    report_dir: Path,
    ckpt_root: Path,
    device: torch.device,
    seeds_filter: Optional[List[int]] = None,
    conds_filter: Optional[List[str]] = None,
) -> Dict[str, object]:
    print("\n==================== STAGE 11 PHASE: INTERMEDIATE JOINT MLM TRAINING ====================", flush=True)
    inp = cfg["inputs"]
    frozen_lam = _get_frozen_lambda(cfg, report_dir)
    print(f"[stage11:mlm] Using frozen lambda={frozen_lam}", flush=True)

    train_docs = load_parsed_documents(repo_root / inp["train_parsed_jsonl"])
    dev_docs = load_parsed_documents(repo_root / inp["internal_dev_parsed_jsonl"])
    train_wins = load_train_windows_jsonl(repo_root / inp["train_windows_jsonl"])
    fixed_eval = _load_fixed_eval_records(repo_root / inp["internal_dev_fixed_mlm_masks_jsonl"])
    dev_strata = _build_dev_strata_lookup(fixed_eval, dev_docs)
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]))
    sent_lookup = build_mention_sent_id_lookup(train_docs)
    subsets = _load_subset_doc_ids(cfg, repo_root)
    docs_25 = subsets["25pct"]

    true_graphs_100 = build_true_doc_relation_graphs(train_docs)
    true_graphs_25 = build_true_doc_relation_graphs(train_docs, allowed_doc_ids=docs_25)

    seeds = seeds_filter if seeds_filter is not None else list(cfg["seeds"]["all_seeds"])
    conds = conds_filter if conds_filter is not None else list(cfg["conditions"]["all_stage11_conditions"])

    # Prepare dev repr for seed-42 divergence trajectory (M2, M7, M8)
    repr_dev_prep = None
    m0_dev_l6 = None
    if 42 in seeds and any(c in ("M2", "M7", "M8") for c in conds):
        ds_dir = repo_root / inp["downstream_dir"]
        repr_dev_prep = prepare_unmasked_windows_for_repr(
            split_name="internal_dev",
            windows_jsonl=ds_dir / "internal_dev_windows.jsonl",
            parsed_jsonl=repo_root / inp["internal_dev_parsed_jsonl"],
            max_windows=None,
            non_event_tokens_per_window=16,
            seed=42,
        )
        m0_enc = _load_encoder_only(str(cfg["model"]["base_checkpoint"]), ckpt_kind="mlm", device=device)
        m0_m, _ = extract_all_layer_representations(m0_enc, repr_dev_prep, int(tok.pad_token_id), device, batch_size=16)
        m0_dev_l6 = m0_m[6]
        del m0_enc
        _cleanup_cuda(device)

    rec_dir = report_dir / "mlm_records"
    rec_dir.mkdir(parents=True, exist_ok=True)
    completed: Dict[str, object] = {}

    for s in seeds:
        shuf_graphs_100, _ = build_constrained_shuffled_relation_graphs(
            train_docs, base_seed=int(s), swap_passes=int(cfg["relational_aux"]["m8_rewire_swap_passes"])
        )
        shuf_graphs_25, _ = build_constrained_shuffled_relation_graphs(
            train_docs, base_seed=int(s), allowed_doc_ids=docs_25,
            swap_passes=int(cfg["relational_aux"]["m8_rewire_swap_passes"]),
        )

        for cond in conds:
            rk = f"{cond}_s{int(s)}"
            cdir = ckpt_root / "mlm" / cond / f"seed{int(s)}"
            meta_p = cdir / "mlm_checkpoint_meta.json"
            rec_p = rec_dir / f"{rk}.json"

            if meta_p.exists() and rec_p.exists():
                m_cached = json.loads(meta_p.read_text(encoding="utf-8"))
                if int(m_cached.get("successful_updates", 0)) == int(cfg["mlm_training"]["max_updates"]):
                    print(f"[stage11:mlm] SKIP verified completed {rk}", flush=True)
                    completed[rk] = m_cached
                    continue

            if cond == "M2":
                lam = 0.0
                dgraphs = None
            elif cond == "M7":
                lam = frozen_lam
                dgraphs = true_graphs_100
            elif cond == "M8":
                lam = frozen_lam
                dgraphs = shuf_graphs_100
            elif cond == "M7_25pct":
                lam = frozen_lam
                dgraphs = true_graphs_25
            elif cond == "M8_25pct":
                lam = frozen_lam
                dgraphs = shuf_graphs_25
            else:
                raise ValueError(f"Unknown condition {cond!r}")

            rec_div = (int(s) == 42 and cond in ("M2", "M7", "M8"))
            meta = train_stage11_joint_mlm(
                condition=cond,
                seed=int(s),
                lambda_rel=lam,
                cfg=cfg,
                train_windows=train_wins,
                tokenizer=tok,
                fixed_eval_records=fixed_eval,
                device=device,
                checkpoint_dir=cdir,
                doc_graphs=dgraphs,
                sent_id_by_mention_id=sent_lookup,
                dev_strata_lookup=dev_strata,
                repr_dev_prep=repr_dev_prep if rec_div else None,
                m0_dev_repr_layer6=m0_dev_l6 if rec_div else None,
                record_divergence=rec_div,
            )
            _atomic_write_json(rec_p, meta)
            completed[rk] = meta
            print(
                f"[stage11:mlm] DONE {rk} ({meta['wall_seconds']:.1f}s) | "
                f"dev_CE={meta['final_validation']['mean_ce']:.4f} | "
                f"causal_acc={meta['final_validation']['stratified']['true_causal_trigger']['accuracy']*100:.2f}% | "
                f"rel_pairs={meta['total_rel_pairs']}",
                flush=True,
            )

    return completed


def phase_train_downstream(
    cfg: Dict,
    repo_root: Path,
    report_dir: Path,
    ckpt_root: Path,
    device: torch.device,
    seeds_filter: Optional[List[int]] = None,
    regimes_filter: Optional[List[str]] = None,
    modes_filter: Optional[List[str]] = None,
) -> Dict[str, object]:
    print("\n==================== STAGE 11 PHASE: DOWNSTREAM EVALUATION (internal_dev ONLY) ====================", flush=True)
    inp = cfg["inputs"]
    ds_dir = repo_root / inp["downstream_dir"]
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]))
    pad_id = int(tok.pad_token_id)

    all_train_items = load_downstream_jsonl_items(ds_dir / "train_windows.jsonl", ds_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(ds_dir / "internal_dev_windows.jsonl", ds_dir / "internal_dev_labels.jsonl")
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_parsed = load_parsed_documents(repo_root / inp["internal_dev_parsed_jsonl"])
    subsets = _load_subset_doc_ids(cfg, repo_root)

    items_by_frac = {
        1.0: all_train_items,
        0.25: [it for it in all_train_items if it["doc_id"] in subsets["25pct"]],
        0.10: [it for it in all_train_items if it["doc_id"] in subsets["10pct"]],
    }

    seeds = seeds_filter if seeds_filter is not None else list(cfg["seeds"]["all_seeds"])
    modes = modes_filter if modes_filter is not None else list(cfg["downstream"]["modes"])
    regimes = [
        r for r in cfg["downstream"]["supervision_regimes"]
        if regimes_filter is None or r["tag"] in regimes_filter
    ]

    ds_rec_dir = report_dir / "downstream_records"
    ds_rec_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = report_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    completed: Dict[str, object] = {}
    for reg in regimes:
        rtag = str(reg["tag"])
        frac = float(reg["fraction"])
        tr_items = items_by_frac[frac]
        for mode in modes:
            for cond in reg["conditions"]:
                for s in seeds:
                    rk = f"{rtag}_{mode}_{cond}_s{int(s)}"
                    rec_p = ds_rec_dir / f"{rk}.json"
                    pred_p = pred_dir / f"{rk}.jsonl"
                    ckpt_out = ckpt_root / "downstream" / rtag / cond / f"{mode}_seed{int(s)}"

                    if rec_p.exists() and pred_p.exists() and (ckpt_out / "model_state.pt").exists():
                        cached = json.loads(rec_p.read_text(encoding="utf-8"))
                        print(
                            f"[stage11:ds] SKIP cached {rk} | F1={cached['e2e_f1']*100:.2f}% AP={cached['e2e_ap']*100:.2f}%",
                            flush=True,
                        )
                        completed[rk] = cached
                        continue

                    enc_dir = ckpt_root / "mlm" / cond / f"seed{int(s)}"
                    if not (enc_dir / "config.json").exists():
                        raise FileNotFoundError(f"Missing intermediate MLM encoder: {enc_dir}")

                    row = run_single_stage11_downstream(
                        regime_tag=rtag,
                        condition=cond,
                        seed=int(s),
                        mode=mode,
                        encoder_ckpt_dir=enc_dir,
                        train_items=tr_items,
                        dev_items=dev_items,
                        dev_gold=dev_gold,
                        dev_parsed=dev_parsed,
                        pad_token_id=pad_id,
                        cfg=cfg,
                        device=device,
                        ckpt_out_dir=ckpt_out,
                        pred_out_path=pred_p,
                    )
                    # Normalize paths relative to repo_root if possible
                    for pk in ("checkpoint_dir", "predictions_path"):
                        try:
                            row[pk] = str(Path(str(row[pk])).resolve().relative_to(repo_root.resolve()))
                        except ValueError:
                            pass
                    _atomic_write_json(rec_p, row)
                    completed[rk] = row
                    print(
                        f"[stage11:ds] DONE {rk} ({row['wall_seconds']:.1f}s) | ep={row['best_epoch']} "
                        f"thr={row['threshold']:.2f} | E2E F1={row['e2e_f1']*100:.2f}% AP={row['e2e_ap']*100:.2f}% "
                        f"PM-AP={row['participant_matched_ap']*100:.2f}%",
                        flush=True,
                    )
    return completed


def phase_analyze(cfg: Dict, repo_root: Path, report_dir: Path, ckpt_root: Path, device: torch.device) -> Dict[str, object]:
    print("\n==================== STAGE 11 PHASE: ANALYSIS, PROBES, BOOTSTRAPS & 8 FIGURES ====================", flush=True)
    t0 = time.perf_counter()
    inp = cfg["inputs"]
    ds_dir = repo_root / inp["downstream_dir"]
    dev_gold = load_gold_event_pairs(ds_dir / "internal_dev_gold_event_pairs.jsonl")
    dev_parsed = load_parsed_documents(repo_root / inp["internal_dev_parsed_jsonl"])
    tok = AutoTokenizer.from_pretrained(str(cfg["model"]["base_checkpoint"]))
    frozen_lam = _get_frozen_lambda(cfg, report_dir)

    # 1. Consolidate MLM records, training_history.csv, gradient_diagnostics.csv, mlm_results.csv, fairness_audit.json
    mlm_rec_dir = report_dir / "mlm_records"
    mlm_recs: Dict[str, Dict] = {}
    for p in sorted(mlm_rec_dir.glob("*.json")):
        mlm_recs[p.stem] = json.loads(p.read_text(encoding="utf-8"))

    mlm_rows, train_hist_rows, grad_rows, div_rows = [], [], [], []
    seeds = list(cfg["seeds"]["all_seeds"])
    all_conds = list(cfg["conditions"]["all_stage11_conditions"])

    # Fairness parity verification per seed across M2, M7, M8 (and M7_25pct, M8_25pct)
    fairness_by_seed: Dict[str, Dict[str, object]] = {}
    for s in seeds:
        exp_chains = {}
        mask_chains = {}
        inp_chains = {}
        lbl_chains = {}
        aux_init_shas = {}
        for cond in all_conds:
            rk = f"{cond}_s{int(s)}"
            if rk not in mlm_recs:
                continue
            r = mlm_recs[rk]
            exp_chains[cond] = r["exposure_order_chain"]
            mask_chains[cond] = r["mlm_mask_positions_chain"]
            inp_chains[cond] = r["mlm_input_ids_chain"]
            lbl_chains[cond] = r["mlm_labels_chain"]
            if cond != "M2":
                aux_init_shas[cond] = r["aux_head_init_sha256"]
        fairness_by_seed[f"seed_{s}"] = {
            "exposure_order_identical_all": len(set(exp_chains.values())) == 1,
            "mlm_mask_positions_identical_all": len(set(mask_chains.values())) == 1,
            "mlm_input_ids_identical_all": len(set(inp_chains.values())) == 1,
            "mlm_labels_identical_all": len(set(lbl_chains.values())) == 1,
            "aux_head_init_identical_m7_m8": len(set(aux_init_shas.values())) == 1,
            "all_aux_heads_discarded": all(bool(mlm_recs[f"{c}_s{int(s)}"]["aux_head_discarded"]) for c in all_conds if f"{c}_s{int(s)}" in mlm_recs),
            "zero_skipped_updates_all": all(int(mlm_recs[f"{c}_s{int(s)}"]["skipped_updates"]) == 0 for c in all_conds if f"{c}_s{int(s)}" in mlm_recs),
        }

    for cond in all_conds:
        for s in seeds:
            rk = f"{cond}_s{int(s)}"
            if rk not in mlm_recs:
                continue
            r = mlm_recs[rk]
            fv = r["final_validation"]
            mlm_rows.append(
                {
                    "condition": cond,
                    "seed": int(s),
                    "lambda_rel": float(r["lambda_rel"]),
                    "updates": int(r["successful_updates"]),
                    "skipped_updates": int(r["skipped_updates"]),
                    "total_mlm_targets": int(r["total_mlm_targets"]),
                    "event_target_share_pct": float(r["event_target_share_pct"]),
                    "total_rel_pairs": int(r["total_rel_pairs"]),
                    "total_rel_pos": int(r["total_rel_pos"]),
                    "total_rel_neg": int(r["total_rel_neg"]),
                    "dev_mean_ce": round(float(fv["mean_ce"]), 6),
                    "dev_accuracy": round(float(fv["accuracy"]), 6),
                    "dev_ppl": round(float(fv["masked_token_perplexity"]), 4),
                    "true_causal_ce": round(float(fv["stratified"]["true_causal_trigger"]["mean_ce"]), 6),
                    "true_causal_acc": round(float(fv["stratified"]["true_causal_trigger"]["accuracy"]), 6),
                    "other_event_ce": round(float(fv["stratified"]["other_event_trigger"]["mean_ce"]), 6),
                    "other_event_acc": round(float(fv["stratified"]["other_event_trigger"]["accuracy"]), 6),
                    "non_event_ce": round(float(fv["stratified"]["non_event"]["mean_ce"]), 6),
                    "non_event_acc": round(float(fv["stratified"]["non_event"]["accuracy"]), 6),
                    "wall_seconds": round(float(r["wall_seconds"]), 2),
                    "aux_head_flops_est": int(r.get("aux_head_flops_est", 0)),
                    "peak_vram_mb": float(r.get("peak_vram_mb", 0.0)),
                    "encoder_state_sha256": r["encoder_state_sha256"],
                }
            )
            train_hist_rows.extend(r.get("train_history", []))
            grad_rows.extend(r.get("gradient_diagnostics", []))
            div_rows.extend(r.get("divergence_history", []))

    _write_csv(report_dir / "mlm_results.csv", mlm_rows)
    _write_csv(report_dir / "training_history.csv", train_hist_rows)
    _write_csv(report_dir / "gradient_diagnostics.csv", grad_rows)

    # 2. Load and enrich all 66 downstream records & predictions
    ds_rec_dir = report_dir / "downstream_records"
    pred_dir = report_dir / "predictions"
    downstream_rows: List[Dict[str, object]] = []
    agg_by_rk: Dict[str, Dict] = {}
    head_init_check: Dict[str, Set[str]] = defaultdict(set)

    for p in sorted(ds_rec_dir.glob("*.json")):
        rec = json.loads(p.read_text(encoding="utf-8"))
        rk = p.stem
        pred_p = pred_dir / f"{rk}.jsonl"
        enriched, agg = enrich_stage11_downstream_row_with_distance(rec, pred_p, dev_gold, dev_parsed)
        downstream_rows.append(enriched)
        agg_by_rk[rk] = agg
        head_init_check[f"{rec['regime_tag']}_{rec['mode']}_s{rec['seed']}"].add(str(rec["init_pair_head_sha256"]))

    fairness_audit = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "11",
        "held_out_eval_accessed": False,
        "frozen_lambda": frozen_lam,
        "mlm_parity_by_seed": fairness_by_seed,
        "downstream_init_pair_head_parity_all_groups_identical": all(len(v) == 1 for v in head_init_check.values()),
        "downstream_runs_counted": len(downstream_rows),
        "mlm_runs_counted": len(mlm_recs),
        "all_fairness_invariants_passed": (
            all(all(v.values()) for v in fairness_by_seed.values())
            and all(len(v) == 1 for v in head_init_check.values())
        ),
    }
    _atomic_write_json(report_dir / "fairness_audit.json", fairness_audit)

    ds_cols = [
        "regime_tag", "mode", "readout_tag", "condition", "seed", "best_epoch",
        "init_pair_head_sha256", "checkpoint_dir", "checkpoint_sha256", "predictions_path",
        "nonfinite_skips", "wall_seconds", "threshold",
        "e2e_f1", "e2e_ap", "e2e_precision", "e2e_recall", "e2e_f1_thr05",
        "cand_f1", "cand_ap", "tp", "fp", "fn", "tn", "unreachable_fn",
        "cause_recall", "precond_recall", "within_sent_recall", "cross_sent_recall",
        "forward_order_recall", "backward_order_recall",
        "dist_near_0_15_recall", "dist_mid_16_60_recall", "dist_far_61_plus_recall",
        "dir_rank_acc", "reverse_fpr", "both_directions_pred_pos",
        "group0_fpr", "group1_fpr", "group2_fpr",
        "participant_matched_ap", "participant_matched_f1", "participant_matched_auroc",
    ]
    _write_csv(report_dir / "downstream_results.csv", downstream_rows, fieldnames=ds_cols)

    # 3. Aggregate across seeds & stratified_results.csv & supervision_comparison.csv
    agg_rows = aggregate_stage11_downstream(downstream_rows)
    _write_csv(report_dir / "aggregate_results.csv", agg_rows)

    # Stratified results (long format)
    strat_keys = [
        ("cause_recall", "CAUSE recall"), ("precond_recall", "PRECONDITION recall"),
        ("within_sent_recall", "Intra-sentence recall"), ("cross_sent_recall", "Cross-sentence recall"),
        ("dist_near_0_15_recall", "Distance 0-15w recall"), ("dist_mid_16_60_recall", "Distance 16-60w recall"),
        ("dist_far_61_plus_recall", "Distance 61+w recall"),
        ("group0_fpr", "Group 0 FPR"), ("group1_fpr", "Group 1 FPR"), ("group2_fpr", "Group 2 FPR"),
        ("reverse_fpr", "Reverse-direction FPR"), ("dir_rank_acc", "Directional ranking accuracy"),
        ("participant_matched_ap", "Participant-matched edge AP"),
    ]
    strat_rows = []
    for ar in agg_rows:
        for sk, desc in strat_keys:
            if f"{sk}_mean_pct" not in ar:
                continue
            strat_rows.append(
                {
                    "regime_tag": ar["regime_tag"],
                    "mode": ar["mode"],
                    "condition": ar["condition"],
                    "stratum": sk,
                    "description": desc,
                    "mean_pct": ar[f"{sk}_mean_pct"],
                    "std_pp": ar[f"{sk}_std_pp"],
                    "min_pct": ar[f"{sk}_min_pct"],
                    "max_pct": ar[f"{sk}_max_pct"],
                }
            )
    _write_csv(report_dir / "stratified_results.csv", strat_rows)

    # Supervision comparison table
    sup_rows = []
    for ar in agg_rows:
        sup_rows.append(
            {
                "regime_tag": ar["regime_tag"],
                "mode": ar["mode"],
                "condition": ar["condition"],
                "e2e_f1_mean_pct": ar["e2e_f1_mean_pct"],
                "e2e_f1_std_pp": ar["e2e_f1_std_pp"],
                "e2e_ap_mean_pct": ar["e2e_ap_mean_pct"],
                "e2e_ap_std_pp": ar["e2e_ap_std_pp"],
                "participant_matched_ap_mean_pct": ar["participant_matched_ap_mean_pct"],
                "dir_rank_acc_mean_pct": ar["dir_rank_acc_mean_pct"],
                "group2_fpr_mean_pct": ar["group2_fpr_mean_pct"],
            }
        )
    _write_csv(report_dir / "supervision_comparison.csv", sup_rows)

    # 4. Paired seed differences + exact 2,000-resample paired document bootstraps (Holm-Bonferroni)
    paired_rows, boot_rows = compute_stage11_paired_differences_and_bootstraps(
        downstream_rows=downstream_rows,
        agg_by_run_key=agg_by_rk,
        dev_gold=dev_gold,
        seeds=seeds,
        num_resamples=int(cfg["evaluation"]["bootstrap_resamples"]),
        bootstrap_seed=int(cfg["evaluation"]["bootstrap_seed"]),
        num_workers=int(cfg["evaluation"].get("num_bootstrap_workers", 4)),
    )
    _write_csv(report_dir / "paired_seed_differences.csv", paired_rows)
    _write_csv(report_dir / "bootstrap_results.csv", boot_rows)

    # 5. Layer-6 representation similarity & newly initialized independent Probes A/B/C
    probe_cache = report_dir / "repr_probes_cache.json"
    if probe_cache.exists():
        rp_res = json.loads(probe_cache.read_text(encoding="utf-8"))
        print("[stage11:analyze] Reusing cached repr_probes_cache.json.", flush=True)
    else:
        ckpt_map: Dict[int, Dict[str, str]] = {int(s): {} for s in seeds}
        for s in seeds:
            for c in all_conds:
                p = ckpt_root / "mlm" / c / f"seed{int(s)}"
                if (p / "config.json").exists():
                    ckpt_map[int(s)][c] = str(p)
        rp_res = run_stage11_repr_and_independent_probes(
            ckpt_map_by_seed=ckpt_map,
            base_checkpoint=str(cfg["model"]["base_checkpoint"]),
            downstream_dir=ds_dir,
            train_parsed_jsonl=repo_root / inp["train_parsed_jsonl"],
            dev_parsed_jsonl=repo_root / inp["internal_dev_parsed_jsonl"],
            tokenizer=tok,
            device=device,
            batch_size=16,
            probe_seed=42,
            c_reg=1.0,
        )
        _atomic_write_json(probe_cache, rp_res)
    _write_csv(report_dir / "representation_similarity.csv", rp_res["representation_similarity"])
    _write_csv(report_dir / "diagnostic_probe_results.csv", rp_res["probe_results"])

    # 6. Generate all 8 publication figures (PNG + PDF)
    pair_audit = json.loads((report_dir / "pair_sampling_audit.json").read_text(encoding="utf-8"))
    hist_agg = _read_csv(repo_root / inp["stage9b_aggregate_csv"])
    fig_man = generate_all_stage11_figures(
        pair_audit=pair_audit,
        train_history_rows=train_hist_rows,
        grad_rows=grad_rows,
        div_rows=div_rows,
        downstream_rows=downstream_rows,
        agg_rows=agg_rows,
        hist_agg_rows=hist_agg,
        paired_rows=paired_rows,
        bootstrap_rows=boot_rows,
        probe_rows=rp_res["probe_results"],
        figures_dir=report_dir / "figures",
        frozen_lambda=frozen_lam,
    )

    # 7. Summary JSON
    b_avg = {
        (str(r["regime_tag"]), str(r["mode"]), str(r["comparison"])): r
        for r in boot_rows
        if str(r["seed"]) == "seed_avg"
    }
    p_map = {(str(r["regime_tag"]), str(r["mode"]), str(r["comparison"])): r for r in paired_rows}
    a_map = {(str(r["regime_tag"]), str(r["mode"]), str(r["condition"])): r for r in agg_rows}

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "11",
        "eval_split": "internal_dev",
        "held_out_eval_accessed": False,
        "frozen_lambda": frozen_lam,
        "fairness_all_passed": fairness_audit["all_fairness_invariants_passed"],
        "mlm_runs": len(mlm_recs),
        "downstream_runs": len(downstream_rows),
        "analyze_seconds": round(time.perf_counter() - t0, 3),
        "primary_full_100pct": {
            mode: {
                c: {
                    "e2e_f1_mean_pct": a_map[("full_100pct", mode, c)]["e2e_f1_mean_pct"],
                    "e2e_f1_std_pp": a_map[("full_100pct", mode, c)]["e2e_f1_std_pp"],
                    "e2e_ap_mean_pct": a_map[("full_100pct", mode, c)]["e2e_ap_mean_pct"],
                    "e2e_ap_std_pp": a_map[("full_100pct", mode, c)]["e2e_ap_std_pp"],
                    "participant_matched_ap_mean_pct": a_map[("full_100pct", mode, c)]["participant_matched_ap_mean_pct"],
                    "dir_rank_acc_mean_pct": a_map[("full_100pct", mode, c)]["dir_rank_acc_mean_pct"],
                    "group2_fpr_mean_pct": a_map[("full_100pct", mode, c)]["group2_fpr_mean_pct"],
                }
                for c in ("M2", "M7", "M8")
                if ("full_100pct", mode, c) in a_map
            }
            for mode in ("finetuned", "frozen")
        },
        "key_seed_avg_contrasts": {
            f"{reg}_{mode}_{comp}": {
                "f1_diff_pp": b_avg[(reg, mode, comp)]["f1_diff_pp"],
                "f1_seed_std_pp": p_map[(reg, mode, comp)]["f1_std_diff_pp"],
                "f1_seeds_pos": p_map[(reg, mode, comp)]["f1_seeds_favoring_b"],
                "f1_ci": [b_avg[(reg, mode, comp)]["f1_ci_low_pp"], b_avg[(reg, mode, comp)]["f1_ci_high_pp"]],
                "f1_p": b_avg[(reg, mode, comp)]["f1_p_value"],
                "f1_p_holm": b_avg[(reg, mode, comp)]["f1_p_holm"],
                "ap_diff_pp": b_avg[(reg, mode, comp)]["ap_diff_pp"],
                "ap_seed_std_pp": p_map[(reg, mode, comp)]["ap_std_diff_pp"],
                "ap_seeds_pos": p_map[(reg, mode, comp)]["ap_seeds_favoring_b"],
                "ap_ci": [b_avg[(reg, mode, comp)]["ap_ci_low_pp"], b_avg[(reg, mode, comp)]["ap_ci_high_pp"]],
                "ap_p": b_avg[(reg, mode, comp)]["ap_p_value"],
                "ap_p_holm": b_avg[(reg, mode, comp)]["ap_p_holm"],
            }
            for (reg, mode, comp) in sorted(b_avg.keys())
        },
        "divergence_history_seed42": div_rows,
        "figures": fig_man,
    }
    _atomic_write_json(report_dir / "summary.json", summary)
    print(f"[stage11:analyze] COMPLETE in {summary['analyze_seconds']:.2f}s | figures={len(fig_man)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 11 Joint MLM + Directional Relational Auxiliary Runner")
    parser.add_argument("--config", type=str, default="configs/stage11.yaml")
    parser.add_argument(
        "--phase",
        type=str,
        choices=["audit", "pilot", "train_mlm", "train_downstream", "analyze", "all"],
        default="all",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--conditions", type=str, nargs="*", default=None)
    parser.add_argument("--regimes", type=str, nargs="*", default=None)
    parser.add_argument("--modes", type=str, nargs="*", default=None)
    parser.add_argument("--work-dir", type=str, default=None, help="Optional staging root for checkpoints/reports.")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    base_root = Path(args.work_dir).resolve() if args.work_dir else REPO_ROOT
    report_dir = base_root / cfg["outputs"]["reports_dir"]
    ckpt_root = base_root / cfg["outputs"]["checkpoints_dir"]
    report_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    exec_log = report_dir / "execution_log.json"
    device = torch.device(args.device)

    if args.phase in ("audit", "all"):
        res = phase_audit(cfg, REPO_ROOT, report_dir)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "audit", "elapsed_seconds": res["elapsed_seconds"]})

    if args.phase in ("pilot", "all"):
        res = phase_pilot(cfg, REPO_ROOT, report_dir, ckpt_root, device)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "pilot", "selected_frozen_lambda": res["selected_frozen_lambda"], "elapsed_seconds": res["elapsed_seconds"]})

    if args.phase in ("train_mlm", "all"):
        t0 = time.perf_counter()
        res = phase_train_mlm(cfg, REPO_ROOT, report_dir, ckpt_root, device, seeds_filter=args.seeds, conds_filter=args.conditions)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "train_mlm", "runs": len(res), "seeds": args.seeds, "conditions": args.conditions, "elapsed_seconds": round(time.perf_counter() - t0, 3)})

    if args.phase in ("train_downstream", "all"):
        t0 = time.perf_counter()
        res = phase_train_downstream(cfg, REPO_ROOT, report_dir, ckpt_root, device, seeds_filter=args.seeds, regimes_filter=args.regimes, modes_filter=args.modes)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "train_downstream", "runs": len(res), "seeds": args.seeds, "regimes": args.regimes, "modes": args.modes, "elapsed_seconds": round(time.perf_counter() - t0, 3)})

    if args.phase in ("analyze", "all"):
        res = phase_analyze(cfg, REPO_ROOT, report_dir, ckpt_root, device)
        _append_exec_log(exec_log, {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "phase": "analyze", "elapsed_seconds": res["analyze_seconds"]})


if __name__ == "__main__":
    main()
