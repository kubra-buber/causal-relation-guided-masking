"""Stage 9B core engine: resumable 500-update multi-seed MLM trainer, seed-42 verification,
multi-seed masking audit, partner-visibility diagnostics, Layer-6 repr/probes, and
seed-level + seed-averaged paired document bootstrap analysis."""

from __future__ import annotations

import json
import math
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, PreTrainedTokenizerBase

from src.causal_pair_masking import (
    CausalPairMLMCollator,
    MatchedShuffledGraph,
    WindowCausalGraph,
    build_partner_visibility_mlm_diagnostic,
    select_causal_pair_targets_for_window,
)
from src.collator import CausalGuidedMLMCollator, FixedEvalMLMCollator
from src.dataset import ParsedDocument, load_parsed_documents
from src.diagnostic_probes import (
    _aggregate_event_level_embeddings,
    _best_f1_and_at_05,
    _build_pair_subset_indices,
    _exact_auroc,
    _extract_split_layer_mention_embeddings,
    _materialize_pair_features,
    fit_l2_logistic_regression,
)
from src.downstream_dataset import GoldEventPair, load_downstream_jsonl_items, load_gold_event_pairs
from src.downstream_trainer import query_gpu_telemetry, set_all_seeds
from src.evaluation import (
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
)
from src.masking import (
    WindowMaskInput,
    apply_mlm_corruption,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)
from src.mlm_trainer import (
    MLMTrainConfig,
    build_matched_microbatch_stream,
    build_mlm_optimizer_and_scheduler,
    compute_mlm_loss_sum,
    evaluate_fixed_mlm_masks,
    verify_mlm_model_initialization,
)
from src.representation_analysis import (
    _load_encoder_only,
    extract_all_layer_representations,
    paired_representation_metrics,
    prepare_unmasked_windows_for_repr,
)
from src.stage6_analysis import _prepare_fast_ap_arrays, _weighted_exact_ap
from src.stage8b_analysis import verify_mlm_to_downstream_transfer
from src.stage8b_audit import _evaluate_partner_visibility_single
from src.stage9a_analysis import (
    ResumableAuditState,
    _cleanup_cuda,
    _score_per_item_mlm,
    atomic_save_mlm_checkpoint,
    compute_encoder_param_distance,
)


def train_stage9b_mlm_500(
    cfg: MLMTrainConfig,
    train_windows: Sequence[WindowMaskInput],
    tokenizer: PreTrainedTokenizerBase,
    fixed_eval_records: Sequence[Dict],
    device: torch.device,
    checkpoint_dir: Path,
    shuffled_causal_map: Optional[Dict[str, Set[str]]] = None,
    graphs_by_wid: Optional[Dict[str, WindowCausalGraph]] = None,
    matched_shuffled_graphs: Optional[Dict[str, MatchedShuffledGraph]] = None,
    dev_strata_lookup: Optional[Dict[str, Dict[str, Set[int]]]] = None,
    dataset_hashes: Optional[Dict[str, str]] = None,
    resume_checkpoint_interval: int = 250,
    stop_at_update: Optional[int] = None,
) -> Dict[str, object]:
    """Resumable dedicated 500-update MLM trainer supporting all M1–M6 conditions and any seed."""
    if cfg.method not in ("M1", "M2", "M3", "M4", "M5", "M6"):
        raise ValueError(f"Unsupported method {cfg.method!r}")
    if cfg.method == "M4" and shuffled_causal_map is None:
        raise ValueError("M4 requires shuffled_causal_map.")
    if cfg.method in ("M5", "M6") and graphs_by_wid is None:
        raise ValueError(f"{cfg.method} requires graphs_by_wid.")
    if cfg.method == "M6" and matched_shuffled_graphs is None:
        raise ValueError("M6 requires matched_shuffled_graphs.")

    resume_dir = checkpoint_dir / "resume_state"
    has_resume = (resume_dir / "training_state.pt").exists() and (resume_dir / "config.json").exists()

    set_all_seeds(cfg.seed)
    if has_resume:
        model = AutoModelForMaskedLM.from_pretrained(str(resume_dir))
    else:
        model = AutoModelForMaskedLM.from_pretrained(cfg.base_checkpoint)

    init_verification = verify_mlm_model_initialization(
        model=model,
        tokenizer=tokenizer,
        expected_hidden_size=(768 if cfg.base_checkpoint == "distilroberta-base" else None),
        max_length=cfg.max_length,
    )
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    optimizer, scheduler = build_mlm_optimizer_and_scheduler(model, cfg)
    use_amp = bool(cfg.fp16 and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=float(cfg.amp_init_scale), enabled=use_amp)

    if cfg.method in ("M1", "M2", "M3", "M4"):
        collator = CausalGuidedMLMCollator(
            tokenizer=tokenizer,
            method=cfg.method,
            mlm_rate=cfg.mlm_rate,
            event_budget_cap=cfg.event_budget_cap,
            base_seed=cfg.seed,
            exposure_id=0,
            shuffled_causal_map=shuffled_causal_map,
            share_non_event_samples=cfg.share_non_event_samples,
            mask_prob=cfg.mask_prob,
            random_prob=cfg.random_prob,
            keep_prob=cfg.keep_prob,
            record_diagnostics=True,
            return_diagnostics=False,
        )
    else:
        collator = CausalPairMLMCollator(
            tokenizer=tokenizer,
            graphs_by_wid=graphs_by_wid,
            method=cfg.method,
            mlm_rate=cfg.mlm_rate,
            event_budget_cap=cfg.event_budget_cap,
            base_seed=cfg.seed,
            exposure_id=0,
            matched_shuffled_graphs=matched_shuffled_graphs,
            share_non_event_samples=cfg.share_non_event_samples,
            mask_prob=cfg.mask_prob,
            random_prob=cfg.random_prob,
            keep_prob=cfg.keep_prob,
            record_diagnostics=True,
            return_diagnostics=False,
        )

    max_groups = cfg.max_updates + cfg.max_skipped_updates_allowed + 2
    seq_lengths = [len(w.input_ids) for w in train_windows]
    mb_stream = build_matched_microbatch_stream(
        seq_lengths=seq_lengths,
        microbatch_size=cfg.microbatch_size,
        seed=cfg.seed,
        num_microbatches_needed=max_groups * cfg.grad_accum_steps,
        use_length_grouped=cfg.use_length_grouped_batching,
        pool_multiplier=cfg.length_group_pool_multiplier,
    )

    successful_updates = 0
    attempted_updates = 0
    skipped_updates = 0
    mb_cursor = 0
    validation_history: List[Dict[str, object]] = []
    train_step_history: List[Dict[str, object]] = []
    audit = ResumableAuditState(cfg.method)
    prior_wall_seconds = 0.0
    prior_val_seconds = 0.0
    peak_mem_mb = 0.0
    peak_temp_c: Optional[float] = None
    peak_power_w: Optional[float] = None

    if has_resume:
        state = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_amp and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        successful_updates = int(state["successful_updates"])
        attempted_updates = int(state["attempted_updates"])
        skipped_updates = int(state["skipped_updates"])
        mb_cursor = int(state["mb_cursor"])
        validation_history = list(state.get("validation_history", []))
        train_step_history = list(state.get("train_step_history", []))
        audit = ResumableAuditState.from_dict(state["audit_state"])
        prior_wall_seconds = float(state.get("prior_wall_seconds", 0.0))
        prior_val_seconds = float(state.get("prior_val_seconds", 0.0))
        peak_mem_mb = float(state.get("peak_gpu_allocated_mb", 0.0))
        init_verification = dict(state.get("init_verification", init_verification))
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if device.type == "cuda" and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state(state["cuda_rng_state"], device=device)
        print(
            f"[mlm:{cfg.method}:s{cfg.seed}] Resumed from update={successful_updates}/{cfg.max_updates} "
            f"(mb_cursor={mb_cursor})",
            flush=True,
        )
    else:
        if fixed_eval_records:
            val0 = evaluate_fixed_mlm_masks(
                model=model,
                fixed_eval_records=fixed_eval_records,
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
                batch_size=cfg.eval_batch_size,
                fp16=cfg.fp16,
                dev_strata_lookup=dev_strata_lookup,
            )
            prior_val_seconds += float(val0["eval_seconds"])
            validation_history.append({"method": cfg.method, "seed": cfg.seed, "update": 0, **val0})
            print(
                f"[mlm:{cfg.method}:s{cfg.seed}] update=  0/{cfg.max_updates} | "
                f"dev_CE={val0['mean_ce']:.4f} dev_acc={val0['accuracy']*100:.2f}%",
                flush=True,
            )
        set_all_seeds(cfg.seed)

    target_stop = cfg.max_updates if stop_at_update is None else min(cfg.max_updates, int(stop_at_update))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()
    t_session_start = time.perf_counter()

    def _build_state_dict_for_resume(wall_elapsed: float) -> Dict[str, object]:
        return {
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "successful_updates": successful_updates,
            "attempted_updates": attempted_updates,
            "skipped_updates": skipped_updates,
            "mb_cursor": mb_cursor,
            "validation_history": validation_history,
            "train_step_history": train_step_history,
            "audit_state": audit.to_dict(),
            "prior_wall_seconds": round(wall_elapsed, 3),
            "prior_val_seconds": round(prior_val_seconds, 3),
            "peak_gpu_allocated_mb": peak_mem_mb,
            "init_verification": init_verification,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device=device) if device.type == "cuda" else None,
        }

    model.train()
    while successful_updates < target_stop:
        if skipped_updates > cfg.max_skipped_updates_allowed:
            raise RuntimeError(
                f"[{cfg.method}:s{cfg.seed}] Exceeded max_skipped_updates_allowed={cfg.max_skipped_updates_allowed}"
            )
        t_step0 = time.perf_counter()
        group_batches: List[Tuple[Dict[str, object], int]] = []
        t_total = 0
        for g_idx in range(cfg.grad_accum_steps):
            ep, win_indices = mb_stream[mb_cursor + g_idx]
            mb_windows = [train_windows[idx] for idx in win_indices]
            collator.set_epoch(ep)
            raw_mb = collator(mb_windows)
            diag = collator.last_batch_diagnostics
            pdiags = getattr(collator, "last_pair_diagnostics", None)
            assert diag is not None
            audit.record_microbatch(raw_mb, diag, mb_windows, exposure_epoch=ep, pair_diags=pdiags)
            n_t = int((raw_mb["labels"] != -100).sum().item())
            t_total += n_t
            group_batches.append((raw_mb, n_t))
        mb_cursor += cfg.grad_accum_steps

        if t_total <= 0:
            continue

        optimizer.zero_grad(set_to_none=True)
        group_loss_sum = 0.0
        nonfinite_loss = False
        for raw_mb, n_t in group_batches:
            if n_t <= 0:
                continue
            ids = raw_mb["input_ids"].to(device, non_blocking=True)
            attn = raw_mb["attention_mask"].to(device, non_blocking=True)
            lbls = raw_mb["labels"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss_sum, _ = compute_mlm_loss_sum(model, ids, attn, lbls)
                scaled_loss = loss_sum / float(t_total)
            if not bool(torch.isfinite(loss_sum).item()):
                nonfinite_loss = True
                break
            group_loss_sum += float(loss_sum.detach().item())
            if use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        attempted_updates += 1
        step_succeeded = False
        grad_norm_val = float("nan")
        if nonfinite_loss:
            optimizer.zero_grad(set_to_none=True)
            skipped_updates += 1
        elif use_amp:
            scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            grad_norm_val = float(gn.item()) if torch.isfinite(gn) else float("nan")
            prev_scale = float(scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            if float(scaler.get_scale()) < prev_scale:
                skipped_updates += 1
            else:
                scheduler.step()
                step_succeeded = True
        else:
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            grad_norm_val = float(gn.item()) if torch.isfinite(gn) else float("nan")
            optimizer.step()
            scheduler.step()
            step_succeeded = True

        if not step_succeeded:
            continue

        successful_updates += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
            cur_mem = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
            peak_mem_mb = max(peak_mem_mb, cur_mem)
        dt_step = time.perf_counter() - t_step0
        mean_train_loss = group_loss_sum / max(1, t_total)
        lr_now = float(scheduler.get_last_lr()[0])
        train_step_history.append(
            {
                "method": cfg.method,
                "seed": cfg.seed,
                "update": successful_updates,
                "train_loss": round(mean_train_loss, 6),
                "lr": lr_now,
                "grad_norm": round(grad_norm_val, 4) if math.isfinite(grad_norm_val) else None,
                "targets_in_update": t_total,
                "step_seconds": round(dt_step, 4),
            }
        )

        if successful_updates % cfg.log_interval == 0 or successful_updates == target_stop:
            telem = query_gpu_telemetry()
            if telem.get("gpu_temperature_c") is not None:
                tc = float(telem["gpu_temperature_c"])
                peak_temp_c = tc if peak_temp_c is None else max(peak_temp_c, tc)
            if telem.get("gpu_power_draw_w") is not None:
                pw = float(telem["gpu_power_draw_w"])
                peak_power_w = pw if peak_power_w is None else max(peak_power_w, pw)
            print(
                f"[mlm:{cfg.method}:s{cfg.seed}] update={successful_updates:3d}/{cfg.max_updates} | "
                f"train_CE={mean_train_loss:.4f} lr={lr_now:.2e} targets={t_total} ({dt_step:.2f}s/upd)",
                flush=True,
            )

        if fixed_eval_records and (
            successful_updates % cfg.eval_interval == 0 or successful_updates == target_stop
        ):
            val = evaluate_fixed_mlm_masks(
                model=model,
                fixed_eval_records=fixed_eval_records,
                pad_token_id=int(tokenizer.pad_token_id),
                device=device,
                batch_size=cfg.eval_batch_size,
                fp16=cfg.fp16,
                dev_strata_lookup=dev_strata_lookup,
            )
            prior_val_seconds += float(val["eval_seconds"])
            validation_history.append({"method": cfg.method, "seed": cfg.seed, "update": successful_updates, **val})
            c_acc = (
                val["stratified"]["true_causal_trigger"]["accuracy"] * 100.0
                if "stratified" in val
                else 0.0
            )
            print(
                f"[mlm:{cfg.method}:s{cfg.seed}] EVAL update={successful_updates:3d}/{cfg.max_updates} | "
                f"dev_CE={val['mean_ce']:.4f} dev_acc={val['accuracy']*100:.2f}% causal_acc={c_acc:.2f}%",
                flush=True,
            )
            model.train()

        if (
            successful_updates < cfg.max_updates
            and ((resume_checkpoint_interval > 0 and successful_updates % resume_checkpoint_interval == 0) or successful_updates == target_stop)
        ):
            wall_now = prior_wall_seconds + (time.perf_counter() - t_session_start)
            r_meta = {
                "stage": "9B",
                "method": cfg.method,
                "seed": cfg.seed,
                "successful_updates": successful_updates,
                "attempted_updates": attempted_updates,
                "skipped_updates": skipped_updates,
                "is_resume_checkpoint": True,
            }
            atomic_save_mlm_checkpoint(
                resume_dir, model, tokenizer, r_meta, training_state=_build_state_dict_for_resume(wall_now)
            )
            model.train()

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_wall = prior_wall_seconds + (time.perf_counter() - t_session_start)
    audit_summary = audit.summarize(num_train_windows=len(train_windows))

    if successful_updates >= cfg.max_updates:
        final_meta = {
            "stage": "9B",
            "method": cfg.method,
            "seed": cfg.seed,
            "base_checkpoint": cfg.base_checkpoint,
            "successful_updates": successful_updates,
            "attempted_updates": attempted_updates,
            "skipped_updates": skipped_updates,
            "total_wall_seconds": round(total_wall, 3),
            "total_val_seconds": round(prior_val_seconds, 3),
            "config": asdict(cfg),
            "init_verification": init_verification,
            "dataset_hashes": dataset_hashes or {},
            "training_audit": audit_summary,
            "final_validation": validation_history[-1] if validation_history else None,
        }
        ckpt_sec, _, _ = atomic_save_mlm_checkpoint(
            checkpoint_dir,
            model,
            tokenizer,
            final_meta,
            training_state=None,
        )
        if resume_dir.exists():
            shutil.rmtree(resume_dir, ignore_errors=True)
        transfer_verif = verify_mlm_to_downstream_transfer(
            checkpoint_dir, init_verification["encoder_state_sha256"], device
        )
    else:
        ckpt_sec = 0.0
        transfer_verif = {}

    del model, optimizer, scheduler, scaler
    _cleanup_cuda(device)

    return {
        "method": cfg.method,
        "seed": cfg.seed,
        "checkpoint_dir": str(checkpoint_dir),
        "successful_updates": successful_updates,
        "attempted_updates": attempted_updates,
        "skipped_updates": skipped_updates,
        "total_wall_seconds": round(total_wall, 3),
        "total_val_seconds": round(prior_val_seconds, 3),
        "checkpoint_save_seconds": ckpt_sec,
        "peak_gpu_allocated_mb": peak_mem_mb,
        "peak_gpu_temp_c": peak_temp_c,
        "peak_gpu_power_w": peak_power_w,
        "init_verification": init_verification,
        "transfer_verification": transfer_verif,
        "training_audit": audit_summary,
        "validation_history": validation_history,
        "final_validation": validation_history[-1] if validation_history else None,
        "train_step_history_tail": train_step_history[-10:],
    }


def run_stage9b_masking_audit(
    train_windows: Sequence[WindowMaskInput],
    docs_by_id: Dict[str, ParsedDocument],
    graphs_by_wid: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    seeds: Sequence[int] = (42, 137, 2026),
    methods: Sequence[str] = ("M1", "M2", "M3", "M4", "M5", "M6"),
    max_updates: int = 500,
    microbatch_size: int = 8,
    grad_accum_steps: int = 4,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    mask_prob: float = 0.80,
    random_prob: float = 0.10,
    keep_prob: float = 0.10,
) -> Dict[str, object]:
    """Replay exact 500-update MLM streams for all seeds and methods and verify all fairness invariants."""
    from src.masking import build_shuffled_map_from_parsed_docs
    from src.causal_pair_masking import build_corpus_matched_shuffled_graphs

    seq_lengths = [len(w.input_ids) for w in train_windows]
    mask_id = int(tokenizer.mask_token_id)
    valid_vocab = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)
    train_docs = list(docs_by_id.values())

    # Precompute unique causal positions and edge-window lookups
    all_causal_pos: Set[Tuple[str, int]] = set()
    win_deg_map: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for w in train_windows:
        g = graphs_by_wid[w.window_id]
        in_d: Counter[str] = Counter()
        out_d: Counter[str] = Counter()
        for e in g.true_edges:
            out_d[e.source_event_id] += 1
            in_d[e.target_event_id] += 1
        win_deg_map[w.window_id] = {eid: (in_d[eid], out_d[eid]) for eid in g.causal_event_ids}
        for p in w.causal_event_positions:
            all_causal_pos.add((w.window_id, p))
    total_unique_causal = max(1, len(all_causal_pos))

    rows: List[Dict[str, object]] = []
    parity_checks: Dict[int, Dict[str, object]] = {}

    for seed in seeds:
        mb_stream = build_matched_microbatch_stream(
            seq_lengths=seq_lengths,
            microbatch_size=microbatch_size,
            seed=int(seed),
            num_microbatches_needed=max_updates * grad_accum_steps,
            use_length_grouped=True,
            pool_multiplier=32,
        )
        shuf_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=int(seed))
        m6_graphs = build_corpus_matched_shuffled_graphs(train_windows, graphs_by_wid, base_seed=int(seed))

        method_ord_hashes: Dict[str, str] = {}
        method_eq_hashes: Dict[str, str] = {}
        method_ne_hashes: Dict[str, str] = {}
        m5_sel_cache: List[Tuple[str, Set[int], List[int]]] = []
        m6_sel_cache: List[Tuple[str, Set[int], List[int]]] = []

        for method in methods:
            import hashlib

            h_ord = hashlib.sha256()
            h_eq = hashlib.sha256()
            h_ne = hashlib.sha256()
            hit_counts: Counter[Tuple[str, int]] = Counter()
            win_seen: Counter[str] = Counter()
            tot_targets = tot_event = tot_causal = tot_shuf = 0
            vis_acc: Counter[str] = Counter()
            coord_sum = prot_sum = g1_fb = unbanned_fb = 0
            violations = 0
            pair_tok_dists: List[int] = []
            pair_within_sent: List[int] = []
            src_degs: List[int] = []
            tgt_degs: List[int] = []

            for upd in range(max_updates):
                base_mb = upd * grad_accum_steps
                for g_i in range(grad_accum_steps):
                    ep, win_indices = mb_stream[base_mb + g_i]
                    for bi, wi in enumerate(win_indices):
                        w = train_windows[wi]
                        g = graphs_by_wid[w.window_id]
                        win_seen[w.window_id] += 1
                        if method in ("M1", "M2", "M3", "M4"):
                            shuf_eids = shuf_map.get(w.doc_id, set()) if method == "M4" else None
                            sel = select_targets_for_window(
                                w,
                                method,
                                base_seed=int(seed),
                                exposure_id=ep,
                                mlm_rate=mlm_rate,
                                event_budget_cap=event_budget_cap,
                                shuffled_causal_event_ids=shuf_eids,
                                share_non_event_samples=True,
                            )
                            pdiag = None
                        else:
                            shuf_g = m6_graphs[w.window_id] if method == "M6" else None
                            pdiag = select_causal_pair_targets_for_window(
                                w,
                                g,
                                method,
                                base_seed=int(seed),
                                exposure_id=ep,
                                mlm_rate=mlm_rate,
                                event_budget_cap=event_budget_cap,
                                matched_shuffled_graph=shuf_g,
                                share_non_event_samples=True,
                            )
                            sel = pdiag.selection

                        corr = apply_mlm_corruption(
                            w.input_ids,
                            sel.selected_positions,
                            mask_id,
                            valid_vocab,
                            base_seed=int(seed),
                            window_id=w.window_id,
                            exposure_id=ep,
                            mask_prob=mask_prob,
                            random_prob=random_prob,
                            keep_prob=keep_prob,
                        )
                        h_ord.update(f"{upd}:{g_i}:{bi}:{ep}:{w.window_id}\n".encode("utf-8"))
                        h_eq.update(
                            f"{w.window_id}:{ep}:{sel.common_event_quota_E}:{len(sel.selected_event_positions)}\n".encode(
                                "utf-8"
                            )
                        )
                        h_ne.update(f"{w.window_id}:{ep}:{sel.selected_non_event_positions}\n".encode("utf-8"))

                        if len(sel.selected_positions) != sel.total_budget_B:
                            violations += 1
                        if len(set(sel.selected_positions)) != len(sel.selected_positions):
                            violations += 1
                        if method != "M1" and sel.num_partial_trigger_selections > 0:
                            violations += 1
                        for p in sel.selected_positions:
                            if w.special_tokens_mask[p] != 0:
                                violations += 1

                        tot_targets += len(sel.selected_positions)
                        tot_event += len(sel.selected_event_positions)
                        tot_causal += sel.num_true_causal_tokens
                        tot_shuf += sel.num_shuffled_participant_tokens

                        c_set = set(w.causal_event_positions)
                        for p in sel.selected_positions:
                            if p in c_set:
                                hit_counts[(w.window_id, p)] += 1

                        vs = _evaluate_partner_visibility_single(
                            w, g, set(sel.selected_positions), corr.corrupted_input_ids
                        )
                        for k, v in vs.items():
                            vis_acc[k] += v

                        if pdiag is not None:
                            coord_sum += len(pdiag.coordinated_pairs)
                            prot_sum += len(pdiag.protected_positions)
                            g1_fb += pdiag.g1_fallback_pairs_selected
                            unbanned_fb += pdiag.num_unbanned_causal_fill_tokens
                            for cp in pdiag.coordinated_pairs:
                                pair_tok_dists.append(int(cp.token_distance))
                                pair_within_sent.append(int(cp.sentence_distance == 0))
                                src_degs.append(int(cp.target_true_degree))
                                tgt_degs.append(int(cp.partner_true_degree))
                            if len(g.true_edges) > 0:
                                if method == "M5":
                                    m5_sel_cache.append(
                                        (w.window_id, set(sel.selected_event_positions), list(corr.corrupted_input_ids))
                                    )
                                elif method == "M6":
                                    m6_sel_cache.append(
                                        (w.window_id, set(sel.selected_event_positions), list(corr.corrupted_input_ids))
                                    )

            method_ord_hashes[method] = h_ord.hexdigest()
            method_eq_hashes[method] = h_eq.hexdigest()
            method_ne_hashes[method] = h_ne.hexdigest()

            freqs = [hit_counts.get(k, 0) for k in all_causal_pos]
            rates = [hit_counts.get(k, 0) / max(1, win_seen[k[0]]) for k in all_causal_pos]
            n_cov = sum(1 for f in freqs if f >= 1)
            n_sat = sum(1 for r in rates if r >= 0.9999)
            m_pre = max(1, vis_acc["masked_edge_events_pre"])
            m_post = max(1, vis_acc["masked_edge_events_post"])
            t_e = max(1, vis_acc["total_undir_edges"])

            rows.append(
                {
                    "seed": int(seed),
                    "method": method,
                    "updates": max_updates,
                    "window_exposures": sum(win_seen.values()),
                    "total_mlm_targets": tot_targets,
                    "event_target_share_pct": round(100.0 * tot_event / max(1, tot_targets), 4),
                    "true_causal_target_share_pct": round(100.0 * tot_causal / max(1, tot_targets), 4),
                    "shuffled_target_share_pct": round(100.0 * tot_shuf / max(1, tot_targets), 4),
                    "unique_causal_coverage_pct": round(100.0 * n_cov / total_unique_causal, 2),
                    "mean_causal_sel_count": round(float(np.mean(freqs)), 3),
                    "saturated_100pct_rate_pct": round(100.0 * n_sat / total_unique_causal, 2),
                    "vis_any_pre_pct": round(100.0 * vis_acc["vis_any_pre"] / m_pre, 2),
                    "vis_all_pre_pct": round(100.0 * vis_acc["vis_all_pre"] / m_pre, 2),
                    "vis_any_post_pct": round(100.0 * vis_acc["vis_any_post"] / m_post, 2),
                    "vis_all_post_pct": round(100.0 * vis_acc["vis_all_post"] / m_post, 2),
                    "edges_both_masked_pre_pct": round(100.0 * vis_acc["edges_both_pre"] / t_e, 2),
                    "coordinated_pairs": coord_sum,
                    "protected_positions": prot_sum,
                    "g1_fallback_pairs": g1_fb,
                    "unbanned_causal_fb_tokens": unbanned_fb,
                    "mean_partner_tok_dist": round(float(np.mean(pair_tok_dists)), 2) if pair_tok_dists else None,
                    "within_sent_pair_pct": round(100.0 * float(np.mean(pair_within_sent)), 2) if pair_within_sent else None,
                    "mean_masked_deg": round(float(np.mean(src_degs)), 3) if src_degs else None,
                    "mean_partner_deg": round(float(np.mean(tgt_degs)), 3) if tgt_degs else None,
                    "violations": violations,
                }
            )

        # M5 vs M6 Jaccard & identical corrupted sequence rate on edge windows
        jacc_vals: List[float] = []
        ident_corr = 0
        for (w5, e5, c5), (w6, e6, c6) in zip(m5_sel_cache, m6_sel_cache):
            assert w5 == w6
            u = len(e5 | e6)
            jacc_vals.append(len(e5 & e6) / u if u > 0 else 1.0)
            if c5 == c6:
                ident_corr += 1

        parity_checks[int(seed)] = {
            "exposure_order_match_m1_m6": len(set(method_ord_hashes.values())) == 1,
            "event_quota_match_m2_m6": len({method_eq_hashes[m] for m in methods if m != "M1"}) == 1,
            "non_event_match_m2_m6": len({method_ne_hashes[m] for m in methods if m != "M1"}) == 1,
            "all_zero_violations": all(r["violations"] == 0 for r in rows if r["seed"] == int(seed)),
            "m5_vs_m6_event_jaccard_edge_wins": round(float(np.mean(jacc_vals)), 4) if jacc_vals else None,
            "m5_vs_m6_identical_corrupted_edge_pct": round(100.0 * ident_corr / max(1, len(m5_sel_cache)), 2),
        }

    return {"rows": rows, "parity_by_seed": parity_checks}


def paired_bootstrap_seed_averaged_f1_and_ap(
    preds_a_by_seed: Dict[int, Sequence[MentionPairPrediction]],
    preds_b_by_seed: Dict[int, Sequence[MentionPairPrediction]],
    gold_event_pairs: Sequence[GoldEventPair],
    thr_a_by_seed: Dict[int, float],
    thr_b_by_seed: Dict[int, float],
    aggregation: str = "mean_logit",
    num_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, float | int | bool]:
    """Paired document-level bootstrap for the 3-seed-averaged difference (B - A) in F1 & AP.

    Uses the EXACT same resampled document index matrix across both models and all seeds.
    """
    seeds = sorted(set(preds_a_by_seed.keys()) & set(preds_b_by_seed.keys()))
    if not seeds:
        raise ValueError("No common seeds provided for seed-averaged bootstrap.")

    gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in gold_event_pairs}
    gold_by_doc: Dict[str, int] = Counter(g.doc_id for g in gold_event_pairs)

    # Collect union of documents across gold and predictions
    all_docs_set: Set[str] = set(gold_by_doc.keys())
    agg_a_s: Dict[int, Dict[Tuple[str, str, str], object]] = {}
    agg_b_s: Dict[int, Dict[Tuple[str, str, str], object]] = {}
    for s in seeds:
        aa = aggregate_mention_predictions_to_event_pairs(preds_a_by_seed[s], aggregation=aggregation)
        ab = aggregate_mention_predictions_to_event_pairs(preds_b_by_seed[s], aggregation=aggregation)
        agg_a_s[s] = aa
        agg_b_s[s] = ab
        for k in aa:
            all_docs_set.add(k[0])
        for k in ab:
            all_docs_set.add(k[0])

    docs = sorted(all_docs_set)
    doc_to_idx = {d: i for i, d in enumerate(docs)}
    n_docs = len(docs)
    gold_vec = np.array([gold_by_doc.get(d, 0) for d in docs], dtype=np.float64)

    # Precompute per-seed per-doc TP/FP arrays for F1 and sorted arrays for exact AP
    per_seed_pre: Dict[int, Dict[str, object]] = {}
    obs_f1_diffs: List[float] = []
    obs_ap_diffs: List[float] = []
    tot_gold = float(gold_vec.sum())

    for s in seeds:
        aa = agg_a_s[s]
        ab = agg_b_s[s]
        ta = float(thr_a_by_seed[s])
        tb = float(thr_b_by_seed[s])
        tpa = np.zeros(n_docs, dtype=np.float64)
        fpa = np.zeros(n_docs, dtype=np.float64)
        tpb = np.zeros(n_docs, dtype=np.float64)
        fpb = np.zeros(n_docs, dtype=np.float64)

        for key, ep in aa.items():
            if ep.probability >= ta:
                di = doc_to_idx[key[0]]
                if key in gold_keys:
                    tpa[di] += 1.0
                else:
                    fpa[di] += 1.0
        for key, ep in ab.items():
            if ep.probability >= tb:
                di = doc_to_idx[key[0]]
                if key in gold_keys:
                    tpb[di] += 1.0
                else:
                    fpb[di] += 1.0

        ya, da, gea = _prepare_fast_ap_arrays(aa, gold_keys, doc_to_idx)
        yb, db, geb = _prepare_fast_ap_arrays(ab, gold_keys, doc_to_idx)
        ones = np.ones(n_docs, dtype=np.float64)
        obs_f1_a = (2.0 * tpa.sum()) / max(1.0, 2.0 * tpa.sum() + fpa.sum() + (tot_gold - tpa.sum()))
        obs_f1_b = (2.0 * tpb.sum()) / max(1.0, 2.0 * tpb.sum() + fpb.sum() + (tot_gold - tpb.sum()))
        obs_ap_a = _weighted_exact_ap(ya, da, gea, ones, tot_gold)
        obs_ap_b = _weighted_exact_ap(yb, db, geb, ones, tot_gold)
        obs_f1_diffs.append(obs_f1_b - obs_f1_a)
        obs_ap_diffs.append(obs_ap_b - obs_ap_a)

        per_seed_pre[s] = {
            "tpa": tpa,
            "fpa": fpa,
            "tpb": tpb,
            "fpb": fpb,
            "ya": ya,
            "da": da,
            "gea": gea,
            "yb": yb,
            "db": db,
            "geb": geb,
        }

    rng = np.random.default_rng(seed)
    boot_f1_diffs = np.empty(num_resamples, dtype=np.float64)
    boot_ap_diffs = np.empty(num_resamples, dtype=np.float64)

    for b in range(num_resamples):
        draw = rng.integers(0, n_docs, size=n_docs)
        counts = np.bincount(draw, minlength=n_docs).astype(np.float64)
        b_tot_gold = float(np.dot(counts, gold_vec))
        f1_sum = 0.0
        ap_sum = 0.0
        for s in seeds:
            ps = per_seed_pre[s]
            tp_a = float(np.dot(counts, ps["tpa"]))
            fp_a = float(np.dot(counts, ps["fpa"]))
            tp_b = float(np.dot(counts, ps["tpb"]))
            fp_b = float(np.dot(counts, ps["fpb"]))
            f1_a = (2.0 * tp_a) / max(1.0, tp_a + fp_a + b_tot_gold) if b_tot_gold > 0 else 0.0
            f1_b = (2.0 * tp_b) / max(1.0, tp_b + fp_b + b_tot_gold) if b_tot_gold > 0 else 0.0
            ap_a = _weighted_exact_ap(ps["ya"], ps["da"], ps["gea"], counts, b_tot_gold)
            ap_b = _weighted_exact_ap(ps["yb"], ps["db"], ps["geb"], counts, b_tot_gold)
            f1_sum += (f1_b - f1_a)
            ap_sum += (ap_b - ap_a)
        boot_f1_diffs[b] = f1_sum / len(seeds)
        boot_ap_diffs[b] = ap_sum / len(seeds)

    alpha = 1.0 - confidence_level
    f1_lo, f1_hi = np.percentile(boot_f1_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    ap_lo, ap_hi = np.percentile(boot_ap_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    p_f1 = float(min(1.0, 2.0 * min(np.mean(boot_f1_diffs <= 0.0), np.mean(boot_f1_diffs >= 0.0))))
    p_ap = float(min(1.0, 2.0 * min(np.mean(boot_ap_diffs <= 0.0), np.mean(boot_ap_diffs >= 0.0))))

    return {
        "num_seeds": len(seeds),
        "num_docs": n_docs,
        "num_resamples": num_resamples,
        "obs_f1_diff_pp": round(float(np.mean(obs_f1_diffs)) * 100.0, 4),
        "f1_ci_low_pp": round(float(f1_lo) * 100.0, 4),
        "f1_ci_high_pp": round(float(f1_hi) * 100.0, 4),
        "f1_p_value": round(p_f1, 4),
        "f1_ci_includes_zero": bool(f1_lo <= 0.0 <= f1_hi),
        "obs_ap_diff_pp": round(float(np.mean(obs_ap_diffs)) * 100.0, 4),
        "ap_ci_low_pp": round(float(ap_lo) * 100.0, 4),
        "ap_ci_high_pp": round(float(ap_hi) * 100.0, 4),
        "ap_p_value": round(p_ap, 4),
        "ap_ci_includes_zero": bool(ap_lo <= 0.0 <= ap_hi),
    }


def aggregate_downstream_across_seeds(
    downstream_rows: Sequence[Dict[str, object]],
) -> List[Dict[str, object]]:
    """Aggregate per-seed downstream metrics into mean, std, min, max per (mode, readout, condition)."""
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for r in downstream_rows:
        grouped[(str(r["mode"]), str(r["readout_tag"]), str(r["condition"]))].append(r)

    metrics = [
        "e2e_f1",
        "e2e_ap",
        "e2e_precision",
        "e2e_recall",
        "e2e_f1_thr05",
        "cand_f1",
        "cand_ap",
        "participant_matched_ap",
        "dir_rank_acc",
        "cause_recall",
        "precond_recall",
        "within_sent_recall",
        "cross_sent_recall",
    ]
    agg_rows: List[Dict[str, object]] = []
    for (mode, rtag, cond), rs in sorted(grouped.items()):
        rs_s = sorted(rs, key=lambda x: int(x["seed"]))
        row: Dict[str, object] = {
            "mode": mode,
            "readout_tag": rtag,
            "condition": cond,
            "num_seeds": len(rs_s),
            "seeds": ",".join(str(int(x["seed"])) for x in rs_s),
            "epochs_by_seed": ",".join(str(int(x["best_epoch"])) for x in rs_s),
            "thresholds_by_seed": ",".join(f"{float(x['threshold']):.2f}" for x in rs_s),
        }
        for m in metrics:
            vals = np.array([float(x[m]) * 100.0 for x in rs_s], dtype=np.float64)
            row[f"{m}_mean_pct"] = round(float(np.mean(vals)), 4)
            row[f"{m}_std_pp"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
            row[f"{m}_min_pct"] = round(float(np.min(vals)), 4)
            row[f"{m}_max_pct"] = round(float(np.max(vals)), 4)
        agg_rows.append(row)
    return agg_rows


def compute_paired_seed_differences(
    downstream_rows: Sequence[Dict[str, object]],
    comparisons: Sequence[Sequence[str]],
    seeds: Sequence[int] = (42, 137, 2026),
) -> List[Dict[str, object]]:
    """Compute per-seed and 3-seed summary paired differences (B - A) for every comparison."""
    lookup: Dict[Tuple[str, str, int, str], Dict[str, object]] = {}
    modes_readouts: Set[Tuple[str, str]] = set()
    for r in downstream_rows:
        key = (str(r["mode"]), str(r["readout_tag"]), int(r["seed"]), str(r["condition"]))
        lookup[key] = r
        modes_readouts.add((str(r["mode"]), str(r["readout_tag"])))

    out: List[Dict[str, object]] = []
    for mode, rtag in sorted(modes_readouts):
        for cond_b, cond_a in comparisons:
            f1_diffs: List[float] = []
            ap_diffs: List[float] = []
            pm_diffs: List[float] = []
            seed_used: List[int] = []
            for s in seeds:
                ra = lookup.get((mode, rtag, int(s), cond_a))
                rb = lookup.get((mode, rtag, int(s), cond_b))
                if ra is None or rb is None:
                    continue
                seed_used.append(int(s))
                f1_diffs.append((float(rb["e2e_f1"]) - float(ra["e2e_f1"])) * 100.0)
                ap_diffs.append((float(rb["e2e_ap"]) - float(ra["e2e_ap"])) * 100.0)
                pm_diffs.append((float(rb["participant_matched_ap"]) - float(ra["participant_matched_ap"])) * 100.0)
            if not f1_diffs:
                continue
            f1_arr = np.array(f1_diffs, dtype=np.float64)
            ap_arr = np.array(ap_diffs, dtype=np.float64)
            pm_arr = np.array(pm_diffs, dtype=np.float64)
            row: Dict[str, object] = {
                "mode": mode,
                "readout_tag": rtag,
                "comparison": f"{cond_b} - {cond_a}",
                "cond_b": cond_b,
                "cond_a": cond_a,
                "num_seeds": len(seed_used),
                "f1_mean_diff_pp": round(float(np.mean(f1_arr)), 4),
                "f1_std_diff_pp": round(float(np.std(f1_arr, ddof=1)) if len(f1_arr) > 1 else 0.0, 4),
                "f1_min_diff_pp": round(float(np.min(f1_arr)), 4),
                "f1_max_diff_pp": round(float(np.max(f1_arr)), 4),
                "f1_seeds_favoring_b": int(np.sum(f1_arr > 0.0)),
                "ap_mean_diff_pp": round(float(np.mean(ap_arr)), 4),
                "ap_std_diff_pp": round(float(np.std(ap_arr, ddof=1)) if len(ap_arr) > 1 else 0.0, 4),
                "ap_min_diff_pp": round(float(np.min(ap_arr)), 4),
                "ap_max_diff_pp": round(float(np.max(ap_arr)), 4),
                "ap_seeds_favoring_b": int(np.sum(ap_arr > 0.0)),
                "pm_ap_mean_diff_pp": round(float(np.mean(pm_arr)), 4),
                "pm_ap_std_diff_pp": round(float(np.std(pm_arr, ddof=1)) if len(pm_arr) > 1 else 0.0, 4),
            }
            for s, df1, dap in zip(seed_used, f1_diffs, ap_diffs):
                row[f"f1_diff_seed{s}_pp"] = round(df1, 4)
                row[f"ap_diff_seed{s}_pp"] = round(dap, 4)
            out.append(row)
    return out


def evaluate_stage9b_partner_visibility(
    ckpt_entries: Sequence[Tuple[str, int, str]],  # (condition, seed, ckpt_path)
    dev_windows: Sequence[WindowMaskInput],
    dev_graphs: Dict[str, WindowCausalGraph],
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    diag_seed: int = 999,
    proximity_max_tok_diff: int = 15,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
) -> Dict[str, object]:
    """Partner-visibility MLM diagnostic across M0 + (M1-M6 x 3 seeds) on all_paired & proximity_matched."""
    diag_sets = build_partner_visibility_mlm_diagnostic(dev_windows, dev_graphs, tokenizer, seed=diag_seed)
    true_recs = diag_sets["true_partner_visible"]
    ctrl_recs = diag_sets["matched_partner_visible"]
    pad_id = int(tokenizer.pad_token_id)

    n = len(true_recs)
    doc_ids = [str(r["doc_id"]) for r in true_recs]
    masks: Dict[str, np.ndarray] = {
        "all_paired": np.ones(n, dtype=bool),
        "proximity_matched_common_support": np.array(
            [
                (bool(r["true_partner_within_sent"]) == bool(r["ctrl_partner_within_sent"]))
                and abs(int(r["true_partner_tok_dist"]) - int(r["ctrl_partner_tok_dist"])) <= proximity_max_tok_diff
                for r in true_recs
            ],
            dtype=bool,
        ),
    }

    per_ckpt_scores: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    rows: List[Dict[str, object]] = []

    for cond, s, cpath in ckpt_entries:
        model = AutoModelForMaskedLM.from_pretrained(cpath).to(device)
        lt, ct, nt = _score_per_item_mlm(model, true_recs, pad_id, device)
        lc, cc, _ = _score_per_item_mlm(model, ctrl_recs, pad_id, device)
        del model
        _cleanup_cuda(device)
        per_ckpt_scores[(cond, int(s))] = (lt, ct, nt, lc, cc)

        for stratum, mask in masks.items():
            idx = np.where(mask)[0]
            tot_tok = float(nt[idx].sum())
            if tot_tok <= 0:
                continue
            ce_t = float(lt[idx].sum() / tot_tok)
            ce_c = float(lc[idx].sum() / tot_tok)
            acc_t = float(ct[idx].sum() / tot_tok)
            acc_c = float(cc[idx].sum() / tot_tok)
            rows.append(
                {
                    "condition": cond,
                    "seed": int(s),
                    "stratum": stratum,
                    "num_paired_items": int(idx.size),
                    "num_scored_tokens": int(tot_tok),
                    "true_partner_vis_ce": round(ce_t, 6),
                    "matched_partner_vis_ce": round(ce_c, 6),
                    "partner_sensitivity_ce": round(ce_c - ce_t, 6),
                    "true_partner_vis_acc": round(acc_t, 6),
                    "matched_partner_vis_acc": round(acc_c, 6),
                    "partner_sensitivity_acc_pp": round((acc_t - acc_c) * 100.0, 4),
                }
            )

    # Paired doc bootstrap for M5 - M6 per seed AND seed-averaged
    doc_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, did in enumerate(doc_ids):
        doc_to_indices[did].append(i)
    unique_docs = sorted(doc_to_indices.keys())
    rng = np.random.default_rng(bootstrap_seed)

    seeds_m56 = sorted({s for c, s, _ in ckpt_entries if c == "M5"} & {s for c, s, _ in ckpt_entries if c == "M6"})
    contrasts: List[Dict[str, object]] = []
    for stratum in ("all_paired", "proximity_matched_common_support"):
        mask = masks[stratum]
        docs_in_stratum = [d for d in unique_docs if any(mask[i] for i in doc_to_indices[d])]
        n_d = len(docs_in_stratum)
        if n_d < 5 or not seeds_m56:
            continue
        draws = rng.integers(0, n_d, size=(bootstrap_resamples, n_d))
        seed_boot_diffs: List[np.ndarray] = []

        for s in seeds_m56:
            lt5, _, nt5, lc5, _ = per_ckpt_scores[("M5", s)]
            lt6, _, nt6, lc6, _ = per_ckpt_scores[("M6", s)]
            dv = np.zeros((n_d, 3), dtype=np.float64)
            for di, did in enumerate(docs_in_stratum):
                arr_i = np.array([i for i in doc_to_indices[did] if mask[i]], dtype=np.int64)
                dv[di, 0] = float(nt5[arr_i].sum())
                dv[di, 1] = float((lc5[arr_i] - lt5[arr_i]).sum())
                dv[di, 2] = float((lc6[arr_i] - lt6[arr_i]).sum())
            tot_n = dv[:, 0].sum()
            sens5 = float(dv[:, 1].sum() / tot_n)
            sens6 = float(dv[:, 2].sum() / tot_n)
            obs_diff = sens5 - sens6
            b_diffs = np.empty(bootstrap_resamples, dtype=np.float64)
            for b in range(bootstrap_resamples):
                sub = dv[draws[b]]
                b_diffs[b] = (sub[:, 1].sum() - sub[:, 2].sum()) / max(1.0, sub[:, 0].sum())
            seed_boot_diffs.append(b_diffs)
            lo, hi = np.percentile(b_diffs, [2.5, 97.5])
            p_two = float(min(1.0, 2.0 * min(np.mean(b_diffs <= 0.0), np.mean(b_diffs >= 0.0))))
            contrasts.append(
                {
                    "seed": str(s),
                    "stratum": stratum,
                    "num_docs": int(n_d),
                    "num_items": int(mask.sum()),
                    "m5_partner_sensitivity_ce": round(sens5, 6),
                    "m6_partner_sensitivity_ce": round(sens6, 6),
                    "m5_minus_m6_sensitivity_ce": round(obs_diff, 6),
                    "ci_low": round(float(lo), 6),
                    "ci_high": round(float(hi), 6),
                    "p_value_two_sided": round(p_two, 4),
                }
            )

        if len(seed_boot_diffs) > 1:
            avg_b = np.mean(np.stack(seed_boot_diffs, axis=0), axis=0)
            avg_obs = float(np.mean([c["m5_minus_m6_sensitivity_ce"] for c in contrasts if c["stratum"] == stratum]))
            lo, hi = np.percentile(avg_b, [2.5, 97.5])
            p_two = float(min(1.0, 2.0 * min(np.mean(avg_b <= 0.0), np.mean(avg_b >= 0.0))))
            contrasts.append(
                {
                    "seed": "seed_avg",
                    "stratum": stratum,
                    "num_docs": int(n_d),
                    "num_items": int(mask.sum()),
                    "m5_partner_sensitivity_ce": round(
                        float(np.mean([c["m5_partner_sensitivity_ce"] for c in contrasts if c["stratum"] == stratum and c["seed"] != "seed_avg"])),
                        6,
                    ),
                    "m6_partner_sensitivity_ce": round(
                        float(np.mean([c["m6_partner_sensitivity_ce"] for c in contrasts if c["stratum"] == stratum and c["seed"] != "seed_avg"])),
                        6,
                    ),
                    "m5_minus_m6_sensitivity_ce": round(avg_obs, 6),
                    "ci_low": round(float(lo), 6),
                    "ci_high": round(float(hi), 6),
                    "p_value_two_sided": round(p_two, 4),
                }
            )

    return {"results": rows, "m5_vs_m6_contrasts": contrasts}


def run_stage9b_repr_and_probes(
    ckpt_map_by_seed: Dict[int, Dict[str, str]],
    base_checkpoint: str,
    downstream_dir: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    batch_size: int = 16,
    probe_seed: int = 42,
    c_reg: float = 1.0,
) -> Dict[str, object]:
    """Run Layer-6 representation distances (M3 vs M2/M4, M5 vs M6) and Probes A/B/C across all seeds."""
    pad_id = int(tokenizer.pad_token_id)
    dev_prep = prepare_unmasked_windows_for_repr(
        split_name="internal_dev",
        windows_jsonl=downstream_dir / "internal_dev_windows.jsonl",
        parsed_jsonl=dev_parsed_jsonl,
        max_windows=None,
        non_event_tokens_per_window=16,
        seed=probe_seed,
    )
    train_items = load_downstream_jsonl_items(downstream_dir / "train_windows.jsonl", downstream_dir / "train_labels.jsonl")
    dev_items = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl", downstream_dir / "internal_dev_labels.jsonl"
    )
    tr_doc_by_id = {d.doc_id: d for d in load_parsed_documents(train_parsed_jsonl)}
    dv_doc_by_id = {d.doc_id: d for d in load_parsed_documents(dev_parsed_jsonl)}
    tr_gold = load_gold_event_pairs(downstream_dir / "train_gold_event_pairs.jsonl")
    dv_gold = load_gold_event_pairs(downstream_dir / "internal_dev_gold_event_pairs.jsonl")
    tr_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in tr_gold}
    dv_gold_keys = {(g.doc_id, g.src_event_id, g.tgt_event_id) for g in dv_gold}

    tr_pm_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "participant_matched", max_neg_per_pos=5, seed=probe_seed
    )
    dv_pm_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "participant_matched", max_neg_per_pos=None, seed=probe_seed
    )
    tr_rev_specs = _build_pair_subset_indices(
        train_items, tr_doc_by_id, tr_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=probe_seed
    )
    dv_rev_specs = _build_pair_subset_indices(
        dev_items, dv_doc_by_id, dv_gold_keys, "reverse_direction", max_neg_per_pos=None, seed=probe_seed
    )

    m0_enc = _load_encoder_only(base_checkpoint, ckpt_kind="mlm", device=device)
    m0_dev_m, m0_dev_ne = extract_all_layer_representations(m0_enc, dev_prep, pad_id, device, batch_size=batch_size)
    tr_embs_m0 = _extract_split_layer_mention_embeddings(m0_enc, train_items, [6], pad_id, device, batch_size=batch_size)
    dv_embs_m0 = _extract_split_layer_mention_embeddings(m0_enc, dev_items, [6], pad_id, device, batch_size=batch_size)
    del m0_enc
    _cleanup_cuda(device)

    probe_rows: List[Dict[str, object]] = []
    repr_rows: List[Dict[str, object]] = []

    def _run_probes_for_embs(seed_label: int, cond: str, tr_e: np.ndarray, dv_e: np.ndarray) -> None:
        # Probe A: Causal participation AP
        xtr_ev, ytr_ev = _aggregate_event_level_embeddings(train_items, tr_e, tr_doc_by_id, mode="mean")
        xdv_ev, ydv_ev = _aggregate_event_level_embeddings(dev_items, dv_e, dv_doc_by_id, mode="mean")
        _, probs_ev = fit_l2_logistic_regression(xtr_ev, ytr_ev, xdv_ev, c_reg=c_reg, max_iter=500, device=device)
        f1_a = _best_f1_and_at_05(probs_ev, ydv_ev)
        probe_rows.append(
            {
                "seed": seed_label,
                "condition": cond,
                "probe_family": "probe_A_participation_event_mean",
                "layer": 6,
                "f1_tuned_pct": round(float(f1_a["f1_tuned"]) * 100.0, 4),
                "ap_pct": round(float(compute_average_precision(probs_ev.tolist(), ydv_ev.tolist())) * 100.0, 4),
                "auroc_pct": round(float(_exact_auroc(probs_ev, ydv_ev)) * 100.0, 4),
            }
        )
        # Probe B: Participant-matched causal edge AP (event-level aggregated, matching Stage 7/8B/9A)
        xtr_pm, ytr_pm = _materialize_pair_features(tr_e, tr_pm_specs)
        xdv_pm, _ = _materialize_pair_features(dv_e, dv_pm_specs)
        logits_pm, _ = fit_l2_logistic_regression(xtr_pm, ytr_pm, xdv_pm, c_reg=c_reg, max_iter=500, device=device)
        mp_pm = [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_pm_specs, logits_pm)]
        agg_pm = aggregate_mention_predictions_to_event_pairs(mp_pm, aggregation="mean_logit")
        pm_keys = sorted(agg_pm.keys())
        pm_probs = np.array([agg_pm[k].probability for k in pm_keys], dtype=np.float64)
        pm_y = np.array([1 if k in dv_gold_keys else 0 for k in pm_keys], dtype=np.int64)
        f1_b = _best_f1_and_at_05(pm_probs, pm_y)
        probe_rows.append(
            {
                "seed": seed_label,
                "condition": cond,
                "probe_family": "probe_B_participant_matched_edge",
                "layer": 6,
                "f1_tuned_pct": round(float(f1_b["f1_tuned"]) * 100.0, 4),
                "ap_pct": round(float(compute_average_precision(pm_probs.tolist(), pm_y.tolist())) * 100.0, 4),
                "auroc_pct": round(float(_exact_auroc(pm_probs, pm_y)) * 100.0, 4),
            }
        )
        # Probe C: Reverse-direction rank accuracy (event-level aggregated, matching Stage 7/8B/9A)
        xtr_rv, ytr_rv = _materialize_pair_features(tr_e, tr_rev_specs)
        xdv_rv, _ = _materialize_pair_features(dv_e, dv_rev_specs)
        logits_rv, _ = fit_l2_logistic_regression(xtr_rv, ytr_rv, xdv_rv, c_reg=c_reg, max_iter=500, device=device)
        mp_rv = [MentionPairPrediction(sp[3], sp[4], sp[5], float(lg), sp[6]) for sp, lg in zip(dv_rev_specs, logits_rv)]
        agg_rv = aggregate_mention_predictions_to_event_pairs(mp_rv, aggregation="mean_logit")
        rv_keys = sorted(agg_rv.keys())
        rv_probs = np.array([agg_rv[k].probability for k in rv_keys], dtype=np.float64)
        rv_y = np.array([1 if k in dv_gold_keys else 0 for k in rv_keys], dtype=np.int64)
        n_dt = n_ok = 0
        for k in rv_keys:
            if k in dv_gold_keys:
                rk = (k[0], k[2], k[1])
                if rk in agg_rv:
                    n_dt += 1
                    if agg_rv[k].aggregated_logit > agg_rv[rk].aggregated_logit:
                        n_ok += 1
        dir_acc = n_ok / max(1, n_dt)
        probe_rows.append(
            {
                "seed": seed_label,
                "condition": cond,
                "probe_family": "probe_C_reverse_direction",
                "layer": 6,
                "f1_tuned_pct": round(dir_acc * 100.0, 4),
                "ap_pct": round(float(compute_average_precision(rv_probs.tolist(), rv_y.tolist())) * 100.0, 4),
                "auroc_pct": round(float(_exact_auroc(rv_probs, rv_y)) * 100.0, 4),
            }
        )

    _run_probes_for_embs(0, "M0", tr_embs_m0[6], dv_embs_m0[6])

    groups = ("true_causal_trigger", "other_event_trigger", "non_event_token")
    for s in sorted(ckpt_map_by_seed.keys()):
        s_dev_m: Dict[str, Dict[int, np.ndarray]] = {"M0": m0_dev_m}
        s_dev_ne: Dict[str, Dict[int, np.ndarray]] = {"M0": m0_dev_ne}
        for cond in sorted(ckpt_map_by_seed[s].keys()):
            cpath = ckpt_map_by_seed[s][cond]
            enc = _load_encoder_only(cpath, ckpt_kind="mlm", device=device)
            s_dev_m[cond], s_dev_ne[cond] = extract_all_layer_representations(
                enc, dev_prep, pad_id, device, batch_size=batch_size
            )
            tr_e = _extract_split_layer_mention_embeddings(enc, train_items, [6], pad_id, device, batch_size=batch_size)
            dv_e = _extract_split_layer_mention_embeddings(enc, dev_items, [6], pad_id, device, batch_size=batch_size)
            del enc
            _cleanup_cuda(device)
            _run_probes_for_embs(s, cond, tr_e[6], dv_e[6])

        for a, b in (("M3", "M2"), ("M3", "M4"), ("M5", "M6"), ("M5", "M2"), ("M3", "M0"), ("M5", "M0"), ("M2", "M0")):
            if a not in s_dev_m or b not in s_dev_m:
                continue
            for grp in groups:
                if grp == "non_event_token":
                    xa, xb = s_dev_ne[a][6], s_dev_ne[b][6]
                else:
                    mask = dev_prep.mention_groups[grp]
                    xa, xb = s_dev_m[a][6][mask], s_dev_m[b][6][mask]
                pm = paired_representation_metrics(xa, xb, cka_max_samples=3000, seed=probe_seed)
                repr_rows.append(
                    {
                        "seed": int(s),
                        "model_a": a,
                        "model_b": b,
                        "layer": 6,
                        "group": grp,
                        "cosine_mean": round(float(pm["cosine_mean"]), 6),
                        "rel_l2_mean": round(float(pm["rel_l2_mean"]), 6),
                        "linear_cka": round(float(pm["linear_cka"]), 6),
                    }
                )

    return {"probe_results": probe_rows, "representation_similarity": repr_rows}
