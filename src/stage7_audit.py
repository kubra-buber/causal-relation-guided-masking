"""Stage 7 independent implementation audit: data, masking, optimization, checkpoints, & evaluation.

Strictly read-only with respect to all Stage 1-6 artifacts and checkpoints.
Never accesses or loads held_out_eval data.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoModelForMaskedLM, PreTrainedTokenizerBase

from src.collator import CausalGuidedMLMCollator
from src.dataset import ParsedDocument, load_parsed_documents, load_raw_jsonl, parse_document
from src.downstream_collator import DownstreamCausalityCollator
from src.downstream_dataset import (
    DownstreamCausalityDataset,
    GoldEventPair,
    build_downstream_for_document,
    load_downstream_jsonl_items,
    load_gold_event_pairs,
)
from src.downstream_model import EventCausalityClassifier
from src.downstream_trainer import (
    DownstreamTrainConfig,
    build_optimizer_and_scheduler,
    load_predictions_jsonl,
    set_all_seeds,
)
from src.evaluation import (
    EventPairPrediction,
    MentionPairPrediction,
    aggregate_mention_predictions_to_event_pairs,
    compute_average_precision,
    evaluate_event_level_predictions,
    select_best_threshold_on_dev,
)
from src.masking import (
    MAIN_METHODS,
    WindowMaskInput,
    apply_mlm_corruption,
    build_shuffled_map_from_parsed_docs,
    compute_common_event_quota,
    get_valid_random_vocab_ids,
    select_targets_for_window,
)
from src.mlm_trainer import (
    MLMTrainConfig,
    build_matched_microbatch_stream,
    build_mlm_optimizer_and_scheduler,
    compute_file_sha256,
    compute_mlm_loss_sum,
    compute_state_dict_sha256,
    load_train_windows_jsonl,
)
from src.stage6_analysis import (
    compute_directional_discrimination,
    compute_participant_group_fpr_and_matched_edge_metrics,
    paired_bootstrap_f1_and_ap,
)
from src.tokenization import align_document
from src.windowing import build_document_windows


def compute_encoder_no_pooler_sha256(encoder: nn.Module) -> str:
    """Compute SHA-256 over all encoder tensors excluding unused pooler.dense.{weight,bias}."""
    h = hashlib.sha256()
    sd = encoder.state_dict()
    for name in sorted(sd.keys()):
        if name.startswith("pooler."):
            continue
        t = sd[name].detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


# =============================================================================
# Section 4 — Data and Annotation Correctness Audit
# =============================================================================


def audit_data_and_annotations(
    raw_train_jsonl: Path,
    splits_manifest_json: Path,
    train_parsed_jsonl: Path,
    dev_parsed_jsonl: Path,
    downstream_dir: Path,
    stage6_event_preds_m3_path: Path,
    tokenizer: PreTrainedTokenizerBase,
    seed: int = 42,
    num_traced_relations: int = 8,
) -> Dict[str, object]:
    """Independently audit MAVEN-ERE parsing, direction semantics, alignment, splits, and leakage."""
    split_manifest = json.loads(splits_manifest_json.read_text(encoding="utf-8"))
    splits = split_manifest["splits"]
    train_ids = set(splits["train"])
    dev_ids = set(splits["internal_dev"])
    held_out_ids = set(splits["held_out_eval"])

    disjoint_checks = {
        "train_count": len(train_ids),
        "internal_dev_count": len(dev_ids),
        "held_out_id_count_from_manifest_only": len(held_out_ids),
        "train_dev_overlap": len(train_ids & dev_ids),
        "train_heldout_overlap": len(train_ids & held_out_ids),
        "dev_heldout_overlap": len(dev_ids & held_out_ids),
        "all_disjoint": (
            len(train_ids & dev_ids) == 0
            and len(train_ids & held_out_ids) == 0
            and len(dev_ids & held_out_ids) == 0
        ),
    }

    train_docs = load_parsed_documents(train_parsed_jsonl)
    dev_docs = load_parsed_documents(dev_parsed_jsonl)
    train_doc_ids_actual = {d.doc_id for d in train_docs}
    dev_doc_ids_actual = {d.doc_id for d in dev_docs}
    disjoint_checks["train_parsed_matches_manifest"] = bool(train_doc_ids_actual == train_ids)
    disjoint_checks["dev_parsed_matches_manifest"] = bool(dev_doc_ids_actual == dev_ids)

    # Load raw MAVEN-ERE train.jsonl (official train split, which is the source of train + internal_dev)
    raw_docs = load_raw_jsonl(raw_train_jsonl)
    raw_by_id = {str(d["id"]): d for d in raw_docs}

    # Aggregate annotation semantics & potential supervision-weakening structural checks
    train_stats = _compute_annotation_structure_stats(train_docs, raw_by_id)
    dev_stats = _compute_annotation_structure_stats(dev_docs, raw_by_id)

    # Verify zero leakage of event_id or causal flags in downstream windows/labels/collator
    dev_win_items = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl", labels_path=None
    )
    dev_win_with_lbls = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl",
        labels_path=downstream_dir / "internal_dev_labels.jsonl",
    )
    dev_gold = load_gold_event_pairs(downstream_dir / "internal_dev_gold_event_pairs.jsonl")

    forbidden_keys = {
        "is_causal_participant",
        "causal_role",
        "pair_labels",
        "pair_relation_types",
        "causal_relations",
        "event_type",
    }
    model_facing_keys = set(dev_win_items[0].keys())
    ds = DownstreamCausalityDataset(dev_win_with_lbls[:8], include_labels=True)
    collator = DownstreamCausalityCollator(
        pad_token_id=int(tokenizer.pad_token_id),
        include_labels=True,
        record_metadata=True,
        return_metadata=False,
    )
    sample_batch = collator([ds[i] for i in range(4)])
    expected_batch_keys = {
        "input_ids",
        "attention_mask",
        "mention_spans",
        "mention_mask",
        "pair_src_idx",
        "pair_tgt_idx",
        "pair_mask",
        "pair_labels",
    }
    # Check MLM collator batch keys too
    first_tok = align_document(train_docs[0], tokenizer)
    first_wins = build_document_windows(first_tok, tokenizer, max_length=512, overlap_fraction=0.0)
    mlm_collator = CausalGuidedMLMCollator(tokenizer=tokenizer, method="M3", base_seed=seed)
    mlm_batch = mlm_collator([first_wins[0]])

    leakage_checks = {
        "downstream_windows_file_forbidden_keys_present": sorted(model_facing_keys & forbidden_keys),
        "downstream_batch_keys_exact": set(sample_batch.keys()) == expected_batch_keys,
        "downstream_batch_tensor_only": all(isinstance(v, torch.Tensor) for v in sample_batch.values()),
        "mlm_batch_keys_exact": set(mlm_batch.keys()) == {"input_ids", "attention_mask", "labels"},
        "mlm_batch_tensor_only": all(isinstance(v, torch.Tensor) for v in mlm_batch.values()),
        "downstream_uses_unmasked_tokens": bool(
            (sample_batch["input_ids"] == int(tokenizer.mask_token_id)).sum().item() == 0
        ),
    }

    # Load M3 fine-tuned event predictions on internal_dev for end-to-end relation tracing
    m3_ev_preds: Dict[Tuple[str, str, str], Dict] = {}
    with stage6_event_preds_m3_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                m3_ev_preds[(d["doc_id"], d["src_event_id"], d["tgt_event_id"])] = d

    # Trace representative real causal relations from raw JSON -> parsed -> tokenized -> windowed -> masking -> downstream -> eval
    traced_examples = _trace_representative_relations(
        train_docs=train_docs,
        dev_docs=dev_docs,
        raw_by_id=raw_by_id,
        dev_gold=dev_gold,
        m3_ev_preds=m3_ev_preds,
        tokenizer=tokenizer,
        seed=seed,
        max_examples=num_traced_relations,
    )

    # Verify independent re-parsing of 50 raw docs matches saved train_parsed.jsonl exactly
    reparse_mismatches = 0
    for doc in train_docs[:25] + dev_docs[:25]:
        raw = raw_by_id[doc.doc_id]
        reparsed = parse_document(raw, split=doc.split)
        if (
            len(reparsed.mentions) != len(doc.mentions)
            or len(reparsed.causal_relations) != len(doc.causal_relations)
            or [(r.relation_type, r.source_event_id, r.target_event_id) for r in reparsed.causal_relations]
            != [(r.relation_type, r.source_event_id, r.target_event_id) for r in doc.causal_relations]
            or [m.is_causal_participant for m in reparsed.mentions]
            != [m.is_causal_participant for m in doc.mentions]
        ):
            reparse_mismatches += 1

    # Verify downstream label alignment & reverse-direction label semantics across all dev windows
    dev_gold_set = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in dev_gold}
    dev_label_errors = 0
    reverse_positive_check_count = 0
    reverse_negative_check_count = 0
    same_event_pairs_found = 0
    total_dev_mention_pairs = 0

    for item in dev_win_with_lbls:
        did = item["doc_id"]
        for s_eid, t_eid, lbl in zip(
            item["pair_src_event_ids"], item["pair_tgt_event_ids"], item["pair_labels"]
        ):
            total_dev_mention_pairs += 1
            if s_eid == t_eid:
                same_event_pairs_found += 1
            expected = 1 if (did, s_eid, t_eid) in dev_gold_set else 0
            if int(lbl) != expected:
                dev_label_errors += 1
            if expected == 1:
                if (did, t_eid, s_eid) in dev_gold_set:
                    reverse_positive_check_count += 1
                else:
                    reverse_negative_check_count += 1

    return {
        "split_disjointness": disjoint_checks,
        "reparse_50_docs_mismatches": reparse_mismatches,
        "leakage_checks": leakage_checks,
        "train_annotation_structure": train_stats,
        "dev_annotation_structure": dev_stats,
        "dev_downstream_pair_verification": {
            "total_mention_pairs_checked": total_dev_mention_pairs,
            "same_event_pairs_found": same_event_pairs_found,
            "label_mismatches_against_gold": dev_label_errors,
            "positive_pairs_with_gold_reverse": reverse_positive_check_count,
            "positive_pairs_with_negative_reverse": reverse_negative_check_count,
        },
        "traced_relations": traced_examples,
    }


def _compute_annotation_structure_stats(
    docs: Sequence[ParsedDocument], raw_by_id: Dict[str, Dict]
) -> Dict[str, object]:
    n_events = 0
    n_causal_events = 0
    n_mentions = 0
    n_causal_mentions = 0
    n_multi_mention_events = 0
    n_multi_mention_causal_events = 0
    extra_mentions_from_coref_propagation = 0
    n_cause_rels = 0
    n_precond_rels = 0
    dual_type_pairs = 0
    bidirectional_pairs = 0
    self_loops = 0
    total_issues = 0
    issue_types: Counter = Counter()

    for doc in docs:
        total_issues += len(doc.issues)
        for iss in doc.issues:
            issue_types[iss.issue_type] += 1
        for ev in doc.events.values():
            n_events += 1
            m_cnt = len(ev.mentions)
            n_mentions += m_cnt
            if m_cnt > 1:
                n_multi_mention_events += 1
            if ev.is_causal_participant:
                n_causal_events += 1
                n_causal_mentions += m_cnt
                if m_cnt > 1:
                    n_multi_mention_causal_events += 1
                    extra_mentions_from_coref_propagation += m_cnt - 1

        pair_types: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
        for r in doc.causal_relations:
            if r.relation_type == "CAUSE":
                n_cause_rels += 1
            elif r.relation_type == "PRECONDITION":
                n_precond_rels += 1
            if r.source_event_id == r.target_event_id:
                self_loops += 1
            pair_types[(r.source_event_id, r.target_event_id)].add(r.relation_type)

        for (s, t), rts in pair_types.items():
            if len(rts) > 1:
                dual_type_pairs += 1
            if (t, s) in pair_types:
                bidirectional_pairs += 1

    return {
        "num_docs": len(docs),
        "num_events": n_events,
        "num_causal_events": n_causal_events,
        "causal_event_rate_pct": round(100.0 * n_causal_events / max(1, n_events), 3),
        "num_mentions": n_mentions,
        "num_causal_mentions": n_causal_mentions,
        "causal_mention_rate_pct": round(100.0 * n_causal_mentions / max(1, n_mentions), 3),
        "multi_mention_events": n_multi_mention_events,
        "multi_mention_causal_events": n_multi_mention_causal_events,
        "extra_causal_mentions_via_coref_chain": extra_mentions_from_coref_propagation,
        "cause_relations": n_cause_rels,
        "precondition_relations": n_precond_rels,
        "dual_cause_and_precond_directed_pairs": dual_type_pairs,
        "bidirectional_causal_directed_pairs": bidirectional_pairs,
        "self_loop_causal_relations": self_loops,
        "parser_issues_total": total_issues,
        "parser_issue_breakdown": dict(issue_types),
    }


def _trace_representative_relations(
    train_docs: Sequence[ParsedDocument],
    dev_docs: Sequence[ParsedDocument],
    raw_by_id: Dict[str, Dict],
    dev_gold: Sequence[GoldEventPair],
    m3_ev_preds: Dict[Tuple[str, str, str], Dict],
    tokenizer: PreTrainedTokenizerBase,
    seed: int,
    max_examples: int = 8,
) -> List[Dict[str, object]]:
    """Trace diverse real causal relations end-to-end from raw JSON through eval."""
    gold_by_doc: Dict[str, List[GoldEventPair]] = defaultdict(list)
    for gp in dev_gold:
        gold_by_doc[gp.doc_id].append(gp)

    dev_by_id = {d.doc_id: d for d in dev_docs}
    selected: List[Tuple[str, ParsedDocument, str, str, str]] = []  # (tag, doc, rel_type, src, tgt)

    # 1-2: Train docs with CAUSE and PRECONDITION + multi-mention coref
    for doc in train_docs:
        if any(x[0] == "train_cause_coref" for x in selected):
            break
        for r in doc.causal_relations:
            if r.relation_type == "CAUSE" and len(doc.events[r.source_event_id].mentions) >= 2:
                selected.append(("train_cause_coref", doc, r.relation_type, r.source_event_id, r.target_event_id))
                break

    for doc in train_docs:
        if any(x[0] == "train_precondition_cross_sent" for x in selected):
            break
        for r in doc.causal_relations:
            if r.relation_type == "PRECONDITION":
                s_m = doc.events[r.source_event_id].mentions[0]
                t_m = doc.events[r.target_event_id].mentions[0]
                if s_m.sent_id != t_m.sent_id:
                    selected.append(("train_precondition_cross_sent", doc, r.relation_type, r.source_event_id, r.target_event_id))
                    break

    # 3-6: Dev docs: within-sent CAUSE, cross-sent PRECONDITION, backward-order, unreachable cross-window
    want_dev = [
        ("dev_within_sent_cause", lambda gp, d: gp.is_reachable and "CAUSE" in gp.relation_types and gp.is_within_sentence),
        ("dev_cross_sent_precond", lambda gp, d: gp.is_reachable and "PRECONDITION" in gp.relation_types and not gp.is_within_sentence and gp.min_sentence_distance <= 3),
        (
            "dev_backward_order",
            lambda gp, d: gp.is_reachable
            and min(m.doc_word_offset[0] for m in d.events[gp.src_event_id].mentions)
            > min(m.doc_word_offset[0] for m in d.events[gp.tgt_event_id].mentions),
        ),
        ("dev_unreachable_cross_window", lambda gp, d: not gp.is_reachable and gp.unreachable_reason == "cross_window_split"),
    ]
    used_keys: Set[Tuple[str, str, str]] = set()
    for tag, pred_fn in want_dev:
        for gp in dev_gold:
            k = (gp.doc_id, gp.src_event_id, gp.tgt_event_id)
            if k in used_keys:
                continue
            d = dev_by_id[gp.doc_id]
            if pred_fn(gp, d):
                selected.append((tag, d, "+".join(gp.relation_types), gp.src_event_id, gp.tgt_event_id))
                used_keys.add(k)
                break

    shuf_train = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)
    traced: List[Dict[str, object]] = []
    for tag, doc, rel_type, src_eid, tgt_eid in selected[:max_examples]:
        raw = raw_by_id[doc.doc_id]
        # Verify relation exists verbatim in raw JSON
        raw_pairs_for_type = []
        for rt in rel_type.split("+"):
            raw_pairs_for_type.extend(raw.get("causal_relations", {}).get(rt, []))
        raw_verified = any(str(p[0]) == src_eid and str(p[1]) == tgt_eid for p in raw_pairs_for_type)

        td = align_document(doc, tokenizer)
        wins = build_document_windows(td, tokenizer, max_length=512, overlap_fraction=0.0)
        ds_recs, ds_gold = build_downstream_for_document(td, wins)
        gp_match = [g for g in ds_gold if g.src_event_id == src_eid and g.tgt_event_id == tgt_eid][0]

        # Check downstream forward and reverse pair labels
        fwd_pairs = [p for r in ds_recs for p in r.pairs if p.src_event_id == src_eid and p.tgt_event_id == tgt_eid]
        rev_pairs = [p for r in ds_recs for p in r.pairs if p.src_event_id == tgt_eid and p.tgt_event_id == src_eid]

        # Check M2/M3/M4 masking on window containing first src mention (for train docs)
        mask_trace = None
        if doc.split == "train" and wins:
            w0 = wins[0]
            shuf_eids = shuf_train.get(doc.doc_id, set())
            mask_trace = {}
            for m in ("M2", "M3", "M4"):
                sel = select_targets_for_window(
                    w0, method=m, base_seed=seed, exposure_id=0,
                    shuffled_causal_event_ids=(shuf_eids if m == "M4" else None),
                )
                mask_trace[m] = {
                    "E": sel.common_event_quota_E,
                    "true_causal_toks": sel.num_true_causal_tokens,
                    "src_event_selected": src_eid in sel.selected_event_ids,
                    "tgt_event_selected": tgt_eid in sel.selected_event_ids,
                }

        s_ev = doc.events[src_eid]
        t_ev = doc.events[tgt_eid]
        s_sent = s_ev.mentions[0].sent_id
        t_sent = t_ev.mentions[0].sent_id
        m3_fwd = m3_ev_preds.get((doc.doc_id, src_eid, tgt_eid))
        m3_rev = m3_ev_preds.get((doc.doc_id, tgt_eid, src_eid))

        traced.append(
            {
                "trace_tag": tag,
                "split": doc.split,
                "doc_id": doc.doc_id,
                "title": doc.title,
                "relation_type": rel_type,
                "raw_json_verified": raw_verified,
                "src_event_id": src_eid,
                "src_triggers": [m.trigger_word for m in s_ev.mentions],
                "src_causal_role": s_ev.causal_role,
                "tgt_event_id": tgt_eid,
                "tgt_triggers": [m.trigger_word for m in t_ev.mentions],
                "tgt_causal_role": t_ev.causal_role,
                "context": (
                    doc.sentences_text[s_sent]
                    if s_sent == t_sent
                    else f"[S{s_sent}] {doc.sentences_text[s_sent]} || [S{t_sent}] {doc.sentences_text[t_sent]}"
                ),
                "num_windows": len(wins),
                "is_reachable": gp_match.is_reachable,
                "unreachable_reason": gp_match.unreachable_reason,
                "downstream_fwd_pairs": len(fwd_pairs),
                "downstream_fwd_labels_all_1": all(p.label == 1 for p in fwd_pairs) if fwd_pairs else None,
                "downstream_rev_pairs": len(rev_pairs),
                "downstream_rev_labels_all_0": all(p.label == 0 for p in rev_pairs) if rev_pairs else None,
                "masking_trace_w0": mask_trace,
                "stage6_m3_ft_fwd_prob": round(float(m3_fwd["probability"]), 4) if m3_fwd else None,
                "stage6_m3_ft_rev_prob": round(float(m3_rev["probability"]), 4) if m3_rev else None,
            }
        )
    return traced


# =============================================================================
# Section 5 — Independent Masking Audit & Exposure Concentration Diagnostic
# =============================================================================


def audit_masking_and_exposure_concentration(
    train_parsed_jsonl: Path,
    train_windows_jsonl: Path,
    stage5_cfg: Dict,
    stage5_masking_audit_csv: Path,
    tokenizer: PreTrainedTokenizerBase,
    spotcheck_windows: int = 200,
) -> Dict[str, object]:
    """Verify all 12 masking invariants AND reconstruct exact Stage 5 exposure concentration."""
    seed = int(stage5_cfg["training"]["seed"])
    mlm_rate = float(stage5_cfg["masking"]["mlm_rate"])
    ev_cap = float(stage5_cfg["masking"]["event_budget_cap"])
    share_ne = bool(stage5_cfg["masking"]["share_non_event_samples"])
    m_prob = float(stage5_cfg["masking"]["corruption"]["mask_prob"])
    r_prob = float(stage5_cfg["masking"]["corruption"]["random_prob"])
    k_prob = float(stage5_cfg["masking"]["corruption"]["keep_prob"])
    mb_size = int(stage5_cfg["training"]["microbatch_size"])
    grad_accum = int(stage5_cfg["training"]["grad_accum_steps"])
    max_updates = int(stage5_cfg["training"]["max_updates"])
    use_lg = bool(stage5_cfg["training"]["use_length_grouped_batching"])
    pool_mult = int(stage5_cfg["training"]["length_group_pool_multiplier"])

    train_docs = load_parsed_documents(train_parsed_jsonl)
    train_windows = load_train_windows_jsonl(train_windows_jsonl)
    m4_shuffled_map = build_shuffled_map_from_parsed_docs(train_docs, base_seed=seed)

    # 1. Independent invariant spot-check on 200 windows + M4 doc-level shuffle verification
    doc_by_id = {d.doc_id: d for d in train_docs}
    m4_count_exact = True
    m4_coref_consistent = True
    m4_overlap_rates: List[float] = []
    for doc in train_docs:
        true_c = {eid for eid, ev in doc.events.items() if ev.is_causal_participant}
        shuf_c = m4_shuffled_map.get(doc.doc_id, set())
        if len(shuf_c) != len(true_c):
            m4_count_exact = False
        if not shuf_c.issubset(set(doc.events.keys())):
            m4_coref_consistent = False
        if true_c:
            m4_overlap_rates.append(len(true_c & shuf_c) / len(true_c))

    valid_vocab = get_valid_random_vocab_ids(int(tokenizer.vocab_size), tokenizer.all_special_ids)
    mask_tok_id = int(tokenizer.mask_token_id)

    inv_counts = Counter()
    for w in train_windows[:spotcheck_windows]:
        shuf_eids = m4_shuffled_map.get(w.doc_id, set())
        sels = {}
        for m in MAIN_METHODS:
            sels[m] = select_targets_for_window(
                w, method=m, base_seed=seed, exposure_id=0,
                mlm_rate=mlm_rate, event_budget_cap=ev_cap,
                shuffled_causal_event_ids=(shuf_eids if m == "M4" else None),
                share_non_event_samples=share_ne,
            )
            corr = apply_mlm_corruption(
                input_ids=w.input_ids,
                selected_positions=sels[m].selected_positions,
                mask_token_id=mask_tok_id,
                valid_random_token_ids=valid_vocab,
                base_seed=seed,
                window_id=w.window_id,
                exposure_id=0,
                mask_prob=m_prob,
                random_prob=r_prob,
                keep_prob=k_prob,
            )
            sel_set = set(sels[m].selected_positions)
            for pos, lbl in enumerate(corr.labels):
                if pos in sel_set:
                    if lbl != w.input_ids[pos]:
                        inv_counts["label_orig_mismatch"] += 1
                else:
                    if lbl != -100:
                        inv_counts["unselected_not_minus100"] += 1
                    if corr.corrupted_input_ids[pos] != w.input_ids[pos]:
                        inv_counts["unselected_corrupted"] += 1
            if m in ("M2", "M3", "M4") and sels[m].num_partial_trigger_selections > 0:
                inv_counts["partial_trigger_violation"] += 1

        # Verify M1 independence from annotations (zeroing out annotations must yield identical M1!)
        w_stripped = WindowMaskInput(
            window_id=w.window_id,
            doc_id=w.doc_id,
            input_ids=w.input_ids,
            attention_mask=w.attention_mask,
            special_tokens_mask=w.special_tokens_mask,
            eligible_positions=w.eligible_positions,
            all_event_positions=(),
            causal_event_positions=(),
            other_event_positions=(),
            partial_event_positions=(),
            complete_mentions=(),
        )
        sel_m1_clean = select_targets_for_window(w_stripped, method="M1", base_seed=seed, exposure_id=0, mlm_rate=mlm_rate, event_budget_cap=ev_cap)
        if sel_m1_clean.selected_positions != sels["M1"].selected_positions:
            inv_counts["m1_annotation_dependence"] += 1

        # Verify M2 independence from causal flags (flipping causal flags must yield identical M2!)
        flipped_mentions = tuple(
            type(ms)(
                mention_id=ms.mention_id,
                event_id=ms.event_id,
                window_subword_span=ms.window_subword_span,
                positions=ms.positions,
                is_true_causal=(not ms.is_true_causal),
                causal_role=ms.causal_role,
                event_type=ms.event_type,
                trigger_word=ms.trigger_word,
            )
            for ms in w.complete_mentions
        )
        w_flipped = WindowMaskInput(
            window_id=w.window_id,
            doc_id=w.doc_id,
            input_ids=w.input_ids,
            attention_mask=w.attention_mask,
            special_tokens_mask=w.special_tokens_mask,
            eligible_positions=w.eligible_positions,
            all_event_positions=w.all_event_positions,
            causal_event_positions=w.other_event_positions,
            other_event_positions=w.causal_event_positions,
            partial_event_positions=w.partial_event_positions,
            complete_mentions=flipped_mentions,
        )
        sel_m2_flip = select_targets_for_window(w_flipped, method="M2", base_seed=seed, exposure_id=0, mlm_rate=mlm_rate, event_budget_cap=ev_cap, share_non_event_samples=share_ne)
        if sel_m2_flip.selected_positions != sels["M2"].selected_positions:
            inv_counts["m2_causal_dependence"] += 1

        # Verify M2 == M3 == M4 exact event quota & exact non-event positions
        if not (
            len(sels["M2"].selected_event_positions)
            == len(sels["M3"].selected_event_positions)
            == len(sels["M4"].selected_event_positions)
        ):
            inv_counts["m234_event_quota_mismatch"] += 1
        if not (
            sels["M2"].selected_non_event_positions
            == sels["M3"].selected_non_event_positions
            == sels["M4"].selected_non_event_positions
        ):
            inv_counts["m234_non_event_mismatch"] += 1
        # Verify M3 achieves >= M2 true causal tokens on every single window
        if sels["M3"].num_true_causal_tokens < sels["M2"].num_true_causal_tokens:
            inv_counts["m3_suboptimal_causal"] += 1

    # 2. Exact deterministic reconstruction of Stage 5's 500-update (2,000 microbatch, 15,980 window) exposure stream
    seq_lengths = [len(w.input_ids) for w in train_windows]
    num_mbs = max_updates * grad_accum  # 2,000 microbatches (0 AMP skips verified in Stage 5)
    mb_stream = build_matched_microbatch_stream(
        seq_lengths=seq_lengths,
        microbatch_size=mb_size,
        seed=seed,
        num_microbatches_needed=num_mbs,
        use_length_grouped=use_lg,
        pool_multiplier=pool_mult,
    )

    # Precompute corpus metadata for exposure concentration stratification:
    # causal relation degree, CAUSE vs PRECONDITION, trigger word frequency across train corpus
    event_degree: Dict[Tuple[str, str], int] = Counter()
    event_rel_cat: Dict[Tuple[str, str], str] = {}
    trigger_lemma_freq: Counter = Counter()
    mention_info: Dict[str, Dict] = {}

    for doc in train_docs:
        for r in doc.causal_relations:
            event_degree[(doc.doc_id, r.source_event_id)] += 1
            event_degree[(doc.doc_id, r.target_event_id)] += 1
        for ev in doc.events.values():
            if ev.participates_in_cause and ev.participates_in_precondition:
                rcat = "both_cause_and_precond"
            elif ev.participates_in_cause:
                rcat = "cause_only"
            elif ev.participates_in_precondition:
                rcat = "precondition_only"
            else:
                rcat = "non_causal"
            event_rel_cat[(doc.doc_id, ev.event_id)] = rcat
            for m in ev.mentions:
                lw = m.trigger_word.lower().strip()
                trigger_lemma_freq[lw] += 1
                mention_info[m.mention_id] = {
                    "doc_id": doc.doc_id,
                    "event_id": ev.event_id,
                    "trigger_word_lower": lw,
                    "is_true_causal": ev.is_causal_participant,
                    "rel_cat": rcat,
                    "degree": event_degree[(doc.doc_id, ev.event_id)],
                }

    # Frequency threshold for common vs rare causal triggers (top 20% frequency vs bottom 50% by mention frequency)
    all_causal_freqs = sorted(
        trigger_lemma_freq[info["trigger_word_lower"]]
        for info in mention_info.values()
        if info["is_true_causal"]
    )
    freq_p25 = float(np.percentile(all_causal_freqs, 25)) if all_causal_freqs else 1.0
    freq_p75 = float(np.percentile(all_causal_freqs, 75)) if all_causal_freqs else 10.0

    # Inventory of all unique positions & mentions across all train_windows
    total_unique_eligible_pos = sum(len(w.eligible_positions) for w in train_windows)
    total_unique_event_pos = sum(len(w.all_event_positions) for w in train_windows)
    total_unique_causal_pos = sum(len(w.causal_event_positions) for w in train_windows)
    total_unique_other_ev_pos = sum(len(w.other_event_positions) for w in train_windows)

    window_exposure_count: Counter = Counter()
    mention_window_exposure_count: Counter = Counter()
    all_complete_mentions_in_windows: Dict[str, Tuple[str, int, bool]] = {}  # mid -> (wid, n_subwords, is_causal)
    causal_pos_to_window: Dict[Tuple[str, int], str] = {}

    for w in train_windows:
        for p in w.causal_event_positions:
            causal_pos_to_window[(w.window_id, p)] = w.window_id
        for ms in w.complete_mentions:
            all_complete_mentions_in_windows[ms.mention_id] = (w.window_id, len(ms.positions), ms.is_true_causal)

    # Check how many windows have causal_tokens <= E (where M3 deterministically saturates ALL causal triggers!)
    n_win_with_causal = 0
    n_win_causal_le_E = 0
    for w in train_windows:
        _, _, E = compute_common_event_quota(w, mlm_rate=mlm_rate, event_budget_cap=ev_cap)
        n_c = len(w.causal_event_positions)
        if n_c > 0:
            n_win_with_causal += 1
            if n_c <= E:
                n_win_causal_le_E += 1

    # Load logged Stage 5 audit CSV for exact cross-verification
    logged_s5 = {}
    with stage5_masking_audit_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            logged_s5[row["method"]] = row

    exposure_rows: List[Dict[str, object]] = []
    exposure_details: Dict[str, Dict[str, object]] = {}

    # Track per-window exposures first (identical across M1-M4)
    for ep, win_indices in mb_stream:
        for idx in win_indices:
            w = train_windows[idx]
            window_exposure_count[w.window_id] += 1
            for ms in w.complete_mentions:
                mention_window_exposure_count[ms.mention_id] += 1

    for method in MAIN_METHODS:
        pos_sel_counts: Counter = Counter()
        causal_pos_sel_counts: Counter = Counter()
        other_ev_pos_sel_counts: Counter = Counter()
        non_ev_pos_sel_counts: Counter = Counter()
        mention_sel_counts: Counter = Counter()
        trigger_len_counts: Counter = Counter()

        exp_order_h = hashlib.sha256()
        ev_quota_h = hashlib.sha256()
        ne_pos_h = hashlib.sha256()
        tot_targets = 0
        tot_event = 0
        tot_true_causal = 0

        mb_i = 0
        for ep, win_indices in mb_stream:
            mb_i += 1
            for bi, idx in enumerate(win_indices):
                w = train_windows[idx]
                shuf_eids = m4_shuffled_map.get(w.doc_id, set()) if method == "M4" else None
                sel = select_targets_for_window(
                    w, method=method, base_seed=seed, exposure_id=ep,
                    mlm_rate=mlm_rate, event_budget_cap=ev_cap,
                    shuffled_causal_event_ids=shuf_eids,
                    share_non_event_samples=share_ne,
                )
                exp_order_h.update(f"{mb_i}:{bi}:{ep}:{w.window_id}\n".encode("utf-8"))
                ev_quota_h.update(f"{w.window_id}:{ep}:{sel.common_event_quota_E}:{len(sel.selected_event_positions)}\n".encode("utf-8"))
                ne_pos_h.update(f"{w.window_id}:{ep}:{sel.selected_non_event_positions}\n".encode("utf-8"))

                tot_targets += len(sel.selected_positions)
                tot_event += sel.num_true_causal_tokens + sel.num_other_event_tokens
                tot_true_causal += sel.num_true_causal_tokens

                c_set = set(w.causal_event_positions)
                o_set = set(w.other_event_positions)
                for p in sel.selected_positions:
                    pk = (w.window_id, p)
                    pos_sel_counts[pk] += 1
                    if p in c_set:
                        causal_pos_sel_counts[pk] += 1
                    elif p in o_set:
                        other_ev_pos_sel_counts[pk] += 1
                    else:
                        non_ev_pos_sel_counts[pk] += 1

                for mid in sel.selected_mention_ids:
                    mention_sel_counts[mid] += 1
                for tlen in sel.selected_trigger_lengths:
                    trigger_len_counts[min(tlen, 3)] += 1  # 1, 2, 3+

        # Verify exact match with logged Stage 5 training_masking_audit.csv!
        log_row = logged_s5[method]
        reconstruct_matches_logged = (
            tot_targets == int(log_row["total_mlm_targets"])
            and tot_event == int(log_row["total_event_targets"])
            and tot_true_causal == int(log_row["total_true_causal_tokens"])
            and exp_order_h.hexdigest() == log_row["exposure_order_sha256"]
            and ev_quota_h.hexdigest() == log_row["event_quota_sha256"]
            and ne_pos_h.hexdigest() == log_row["non_event_positions_sha256"]
        )

        # Causal position selection frequency stats across ALL corpus causal positions (including 0-count)
        causal_pos_freqs = np.array(
            [causal_pos_sel_counts.get(pk, 0) for pk in causal_pos_to_window], dtype=np.int64
        )
        causal_pos_rates = np.array(
            [
                causal_pos_sel_counts.get(pk, 0) / max(1, window_exposure_count[wid])
                for pk, wid in causal_pos_to_window.items()
            ],
            dtype=np.float64,
        )
        n_causal_pos_ever = int((causal_pos_freqs > 0).sum())
        n_causal_pos_always = int((causal_pos_rates >= 0.9999).sum())

        # Causal mention-level selection rate stratified by word freq, relation type, and degree
        strata_rates: Dict[str, List[float]] = defaultdict(list)
        mention_freq_hist: Counter = Counter()
        for mid, (wid, _, is_c) in all_complete_mentions_in_windows.items():
            if not is_c:
                continue
            n_exp = max(1, mention_window_exposure_count[mid])
            n_sel = mention_sel_counts.get(mid, 0)
            rate = n_sel / n_exp
            mention_freq_hist[n_sel] += 1
            info = mention_info.get(mid)
            if info is None:
                continue
            strata_rates[f"rel_{info['rel_cat']}"].append(rate)
            deg = info["degree"]
            if deg == 1:
                strata_rates["deg_1"].append(rate)
            elif deg == 2:
                strata_rates["deg_2"].append(rate)
            elif deg <= 4:
                strata_rates["deg_3_4"].append(rate)
            else:
                strata_rates["deg_5_plus"].append(rate)
            wf = trigger_lemma_freq[info["trigger_word_lower"]]
            if wf <= freq_p25:
                strata_rates["wordfreq_rare_q1"].append(rate)
            elif wf >= freq_p75:
                strata_rates["wordfreq_common_q4"].append(rate)
            else:
                strata_rates["wordfreq_mid_q23"].append(rate)

        tlen_tot = max(1, sum(trigger_len_counts.values()))
        row = {
            "method": method,
            "source_basis": "reconstructed_verified_sha256_exact_match_stage5",
            "reconstruct_matches_stage5_logged": reconstruct_matches_logged,
            "total_mlm_targets": tot_targets,
            "total_event_targets": tot_event,
            "total_true_causal_targets": tot_true_causal,
            "unique_positions_selected": len(pos_sel_counts),
            "unique_positions_coverage_pct": round(100.0 * len(pos_sel_counts) / max(1, total_unique_eligible_pos), 3),
            "unique_causal_pos_selected": n_causal_pos_ever,
            "total_corpus_causal_pos": total_unique_causal_pos,
            "unique_causal_pos_coverage_pct": round(100.0 * n_causal_pos_ever / max(1, total_unique_causal_pos), 3),
            "causal_pos_selected_every_exposure_count": n_causal_pos_always,
            "causal_pos_selected_every_exposure_pct": round(100.0 * n_causal_pos_always / max(1, total_unique_causal_pos), 3),
            "causal_pos_mean_sel_count": round(float(causal_pos_freqs.mean()), 4),
            "causal_pos_median_sel_count": round(float(np.median(causal_pos_freqs)), 4),
            "causal_pos_p90_sel_count": round(float(np.percentile(causal_pos_freqs, 90)), 4),
            "causal_pos_max_sel_count": int(causal_pos_freqs.max()),
            "causal_pos_mean_sel_rate": round(float(causal_pos_rates.mean()), 4),
            "unique_other_ev_pos_selected": len(other_ev_pos_sel_counts),
            "unique_other_ev_coverage_pct": round(100.0 * len(other_ev_pos_sel_counts) / max(1, total_unique_other_ev_pos), 3),
            "sel_rate_cause_only": round(float(np.mean(strata_rates["rel_cause_only"])), 4),
            "sel_rate_precond_only": round(float(np.mean(strata_rates["rel_precondition_only"])), 4),
            "sel_rate_both_cause_precond": round(float(np.mean(strata_rates["rel_both_cause_and_precond"])), 4),
            "sel_rate_deg_1": round(float(np.mean(strata_rates["deg_1"])), 4),
            "sel_rate_deg_2": round(float(np.mean(strata_rates["deg_2"])), 4),
            "sel_rate_deg_3_4": round(float(np.mean(strata_rates["deg_3_4"])), 4),
            "sel_rate_deg_5_plus": round(float(np.mean(strata_rates["deg_5_plus"])), 4),
            "sel_rate_rare_words_q1": round(float(np.mean(strata_rates["wordfreq_rare_q1"])), 4),
            "sel_rate_mid_words_q23": round(float(np.mean(strata_rates["wordfreq_mid_q23"])), 4),
            "sel_rate_common_words_q4": round(float(np.mean(strata_rates["wordfreq_common_q4"])), 4),
            "trigger_len_1_pct": round(100.0 * trigger_len_counts[1] / tlen_tot, 3),
            "trigger_len_2_pct": round(100.0 * trigger_len_counts[2] / tlen_tot, 3),
            "trigger_len_3plus_pct": round(100.0 * trigger_len_counts[3] / tlen_tot, 3),
        }
        exposure_rows.append(row)
        exposure_details[method] = {
            "summary": row,
            "causal_mention_selection_count_histogram": {str(k): int(v) for k, v in sorted(mention_freq_hist.items())},
            "causal_pos_selection_count_histogram": {
                str(k): int(v) for k, v in sorted(Counter(causal_pos_freqs.tolist()).items())
            },
        }

    return {
        "spotcheck_windows": spotcheck_windows,
        "invariant_violations": dict(inv_counts),
        "all_invariants_zero_violations": sum(inv_counts.values()) == 0,
        "m4_doc_level_shuffle_audit": {
            "preserves_exact_causal_event_count_all_docs": m4_count_exact,
            "all_shuffled_ids_valid_doc_events": m4_coref_consistent,
            "mean_natural_overlap_with_true_causal": round(float(np.mean(m4_overlap_rates)), 4),
        },
        "window_causal_saturation_analysis": {
            "windows_with_any_causal_trigger": n_win_with_causal,
            "windows_where_causal_tokens_le_E": n_win_causal_le_E,
            "pct_causal_windows_fully_saturated_by_M3": round(
                100.0 * n_win_causal_le_E / max(1, n_win_with_causal), 2
            ),
        },
        "exposure_concentration_rows": exposure_rows,
        "exposure_concentration_details": exposure_details,
    }


# =============================================================================
# Section 6 — Intermediate MLM Optimization Audit
# =============================================================================


def audit_mlm_optimization(
    mlm_ckpt_map: Dict[str, str],
    train_windows_jsonl: Path,
    stage5_cfg: Dict,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
) -> Dict[str, object]:
    """Inspect Stage 5 training states AND run a read-only diagnostic gradient/step test on a real batch."""
    # 1. Inspect saved training_state.pt & mlm_checkpoint_meta.json across M1-M4
    saved_states_audit: Dict[str, Dict] = {}
    starting_shas = set()
    for method in ("M1", "M2", "M3", "M4"):
        cdir = Path(mlm_ckpt_map[method])
        meta = json.loads((cdir / "mlm_checkpoint_meta.json").read_text(encoding="utf-8"))
        tstate = torch.load(cdir / "training_state.pt", map_location="cpu", weights_only=False)
        opt_sd = tstate["optimizer_state_dict"]
        sched_sd = tstate["scheduler_state_dict"]
        scaler_sd = tstate.get("scaler_state_dict") or {}

        init_sha = meta["init_verification"]["full_state_sha256"]
        starting_shas.add(init_sha)
        pgs = [
            {
                "num_params": len(g["params"]),
                "lr_final": g["lr"],
                "initial_lr": g.get("initial_lr"),
                "weight_decay": g["weight_decay"],
            }
            for g in opt_sd["param_groups"]
        ]
        # Verify every optimizer state tensor has step == 500
        opt_steps = sorted({int(v["step"].item()) for v in opt_sd["state"].values() if "step" in v})

        saved_states_audit[method] = {
            "starting_full_state_sha256": init_sha,
            "starting_encoder_state_sha256": meta["init_verification"]["encoder_state_sha256"],
            "weights_tied_runtime_at_init": meta["init_verification"]["weights_tied_runtime"],
            "successful_updates": int(tstate["successful_updates"]),
            "attempted_updates": int(tstate["attempted_updates"]),
            "skipped_updates": int(tstate["skipped_updates"]),
            "mb_cursor": int(tstate["mb_cursor"]),
            "scheduler_last_epoch": int(sched_sd.get("last_epoch", -1)),
            "final_amp_scale": float(scaler_sd.get("scale", 0.0)),
            "optimizer_param_groups": pgs,
            "optimizer_param_step_counts_unique": opt_steps,
            "num_params_with_adam_state": len(opt_sd["state"]),
        }

    # 2. Controlled read-only diagnostic forward/backward/step test on a real training batch
    train_windows = load_train_windows_jsonl(train_windows_jsonl)
    set_all_seeds(42)
    model = AutoModelForMaskedLM.from_pretrained(mlm_ckpt_map["M0"]).to(device)
    model.train()

    in_emb = model.get_input_embeddings().weight
    out_emb = model.get_output_embeddings().weight
    weights_tied = bool(in_emb.data_ptr() == out_emb.data_ptr())

    tcfg = MLMTrainConfig(
        method="M3",
        base_checkpoint=mlm_ckpt_map["M0"],
        lr=float(stage5_cfg["training"]["lr"]),
        weight_decay=float(stage5_cfg["training"]["weight_decay"]),
        warmup_ratio=float(stage5_cfg["training"]["warmup_ratio"]),
        max_updates=int(stage5_cfg["training"]["max_updates"]),
        fp16=bool(stage5_cfg["training"]["fp16"]),
        amp_init_scale=float(stage5_cfg["training"]["amp_init_scale"]),
    )
    optimizer, scheduler = build_mlm_optimizer_and_scheduler(model, tcfg)
    # Set peak LR directly for this 1-step diagnostic (avoiding lr=0 at warmup step 0)
    for pg in optimizer.param_groups:
        pg["lr"] = tcfg.lr
    peak_lr = float(optimizer.param_groups[0]["lr"])

    collator = CausalGuidedMLMCollator(tokenizer=tokenizer, method="M3", base_seed=42, exposure_id=0)
    mb1 = collator(train_windows[:4])
    mb2 = collator(train_windows[4:8])
    t_total = int((mb1["labels"] != -100).sum().item() + (mb2["labels"] != -100).sum().item())

    before_params = {n: p.detach().cpu().clone() for n, p in model.named_parameters()}
    use_amp = bool(device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=float(tcfg.amp_init_scale), enabled=use_amp)

    optimizer.zero_grad(set_to_none=True)
    total_loss_val = 0.0
    for raw_mb in (mb1, mb2):
        ids = raw_mb["input_ids"].to(device)
        attn = raw_mb["attention_mask"].to(device)
        lbls = raw_mb["labels"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss_sum, n_t = compute_mlm_loss_sum(model, ids, attn, lbls)
        scaled = loss_sum / float(t_total)
        scaler.scale(scaled).backward()
        total_loss_val += float(loss_sum.item())

    scaler.unscale_(optimizer)
    grad_norm_total = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())

    grad_summary = {}
    zero_grad_params = []
    none_grad_params = []
    for name, p in model.named_parameters():
        if p.grad is None:
            none_grad_params.append(name)
        else:
            gn = float(p.grad.detach().float().norm().item())
            if gn == 0.0:
                zero_grad_params.append(name)
            grp = _mlm_param_group(name)
            grad_summary[grp] = grad_summary.get(grp, 0.0) + gn * gn
    grad_norms_by_group = {k: round(math.sqrt(v), 6) for k, v in sorted(grad_summary.items())}

    prev_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    step_succeeded = (not use_amp) or (scaler.get_scale() >= prev_scale)

    changed_params = 0
    unchanged_params = []
    encoder_delta_l2_sq = 0.0
    lm_head_delta_l2_sq = 0.0
    for name, p in model.named_parameters():
        diff = (p.detach().cpu() - before_params[name]).float()
        dn = float(diff.norm().item())
        if dn > 0.0:
            changed_params += 1
        else:
            unchanged_params.append(name)
        if name.startswith("roberta."):
            encoder_delta_l2_sq += dn * dn
        else:
            lm_head_delta_l2_sq += dn * dn

    del model, optimizer, scheduler, before_params
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "all_four_runs_identical_starting_weights": len(starting_shas) == 1,
        "saved_training_states": saved_states_audit,
        "diagnostic_gradient_test": {
            "weights_tied_runtime": weights_tied,
            "batch_total_targets": t_total,
            "mean_mlm_loss": round(total_loss_val / max(1, t_total), 6),
            "loss_is_finite": math.isfinite(total_loss_val),
            "peak_lr_tested": peak_lr,
            "total_grad_norm_pre_clip": round(grad_norm_total, 6),
            "step_succeeded": step_succeeded,
            "none_grad_params": none_grad_params,
            "zero_grad_params": zero_grad_params,
            "grad_norms_by_group": grad_norms_by_group,
            "num_params_changed_after_1_step": changed_params,
            "unchanged_params_after_1_step": unchanged_params,
            "encoder_step_delta_l2": round(math.sqrt(encoder_delta_l2_sq), 6),
            "lm_head_step_delta_l2": round(math.sqrt(lm_head_delta_l2_sq), 6),
        },
    }


def _mlm_param_group(name: str) -> str:
    if name.startswith("lm_head."):
        return "lm_head"
    if "embeddings" in name:
        return "roberta.embeddings"
    if "encoder.layer." in name:
        parts = name.split(".")
        idx = parts.index("layer") + 1
        return f"roberta.layer_{parts[idx]}"
    return "roberta.other"


# =============================================================================
# Sections 7 & 8 — Checkpoint Provenance, Transfer, and Parameter-Space Audit
# =============================================================================


def _layer_and_component(param_name: str) -> Tuple[str, str]:
    """Classify an encoder parameter name (without 'roberta.' prefix) into (layer, component)."""
    if param_name.startswith("embeddings."):
        if "word_embeddings" in param_name:
            return "embeddings", "word_embeddings"
        if "position_embeddings" in param_name:
            return "embeddings", "position_embeddings"
        if "LayerNorm" in param_name:
            return "embeddings", "layernorm"
        return "embeddings", "token_type_embeddings"
    if param_name.startswith("encoder.layer."):
        parts = param_name.split(".")
        layer_id = f"layer_{parts[2]}"
        if ".attention." in param_name:
            if "LayerNorm" in param_name:
                return layer_id, "layernorm"
            return layer_id, "attention"
        if ".intermediate." in param_name or ".output." in param_name:
            if "LayerNorm" in param_name:
                return layer_id, "layernorm"
            return layer_id, "ffn"
        return layer_id, "other"
    return "other", "other"


def _extract_encoder_tensors_no_pooler(encoder: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().float().clone()
        for k, v in encoder.state_dict().items()
        if not k.startswith("pooler.")
    }


def _compute_param_distance_metrics(
    sd_a: Dict[str, torch.Tensor],
    sd_b: Dict[str, torch.Tensor],
    keys: Sequence[str],
) -> Dict[str, float]:
    diff_sq = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    dot_ab = 0.0
    numel = 0
    max_abs = 0.0
    for k in keys:
        ta = sd_a[k].reshape(-1).double()
        tb = sd_b[k].reshape(-1).double()
        d = ta - tb
        diff_sq += float(torch.dot(d, d).item())
        norm_a_sq += float(torch.dot(ta, ta).item())
        norm_b_sq += float(torch.dot(tb, tb).item())
        dot_ab += float(torch.dot(ta, tb).item())
        numel += int(ta.numel())
        m = float(d.abs().max().item())
        if m > max_abs:
            max_abs = m
    abs_l2 = math.sqrt(diff_sq)
    norm_a = math.sqrt(norm_a_sq)
    norm_b = math.sqrt(norm_b_sq)
    rel_l2 = abs_l2 / max(1e-12, norm_b)
    cos = dot_ab / max(1e-12, norm_a * norm_b)
    rms = math.sqrt(diff_sq / max(1, numel))
    return {
        "num_params": int(numel),
        "abs_l2_diff": abs_l2,
        "rel_l2_diff": rel_l2,
        "cosine_similarity": cos,
        "rms_change": rms,
        "max_abs_diff": max_abs,
    }


def audit_checkpoints_and_parameter_distances(
    mlm_ckpt_map: Dict[str, str],
    frozen_ckpt_map: Dict[str, str],
    finetuned_ckpt_map: Dict[str, str],
    stage5_manifest_path: Path,
    stage6_fairness_path: Path,
    seed: int = 42,
) -> Dict[str, object]:
    """Verify every checkpoint's provenance/transfer AND compute full layer/group parameter distances."""
    s5_manifest = json.loads(stage5_manifest_path.read_text(encoding="utf-8"))
    s6_fairness = json.loads(stage6_fairness_path.read_text(encoding="utf-8"))

    conds = ["M0", "M1", "M2", "M3", "M4"]
    pre_ft_sds: Dict[str, Dict[str, torch.Tensor]] = {}
    post_ft_sds: Dict[str, Dict[str, torch.Tensor]] = {}
    ckpt_rows: List[Dict[str, object]] = []

    # 1. Load M0 + Stage 5 MLM encoders (roberta) and verify direct transfer into EventCausalityClassifier
    pre_enc_shas: Dict[str, str] = {}
    init_head_shas: Dict[str, str] = {}
    transfer_checks: Dict[str, Dict] = {}

    for c in conds:
        src_path = mlm_ckpt_map[c]
        mlm_m = AutoModelForMaskedLM.from_pretrained(src_path)
        enc_sha = compute_encoder_no_pooler_sha256(mlm_m.roberta)
        pre_enc_shas[c] = enc_sha
        pre_ft_sds[c] = _extract_encoder_tensors_no_pooler(mlm_m.roberta)

        # Freshly instantiate EventCausalityClassifier with seed=42 to verify exact transfer
        set_all_seeds(seed)
        clf = EventCausalityClassifier(
            encoder_checkpoint=src_path,
            mlp_hidden_size=256,
            mlp_dropout=0.1,
            freeze_encoder=False,
            pretrained=True,
        )
        clf_enc_sha = compute_encoder_no_pooler_sha256(clf.encoder)
        head_sha = compute_state_dict_sha256(clf.pair_head)
        init_head_shas[c] = head_sha
        clf_sd = _extract_encoder_tensors_no_pooler(clf.encoder)
        max_tensor_diff = max(
            float((pre_ft_sds[c][k] - clf_sd[k]).abs().max().item()) for k in pre_ft_sds[c]
        )
        has_lm_head = any("lm_head" in n for n, _ in clf.named_parameters())

        expected_sha = (
            s5_manifest["starting_encoder_state_sha256"]
            if c == "M0"
            else s5_manifest["checkpoints"][c]["transfer_verification"]["reloaded_encoder_state_sha256"]
        )
        file_sha = (
            compute_file_sha256(Path(src_path) / "model.safetensors")
            if c != "M0"
            else "hf_hub:distilroberta-base"
        )
        transfer_checks[c] = {
            "expected_manifest_sha_match": enc_sha == expected_sha,
            "mlm_to_downstream_sha_exact": enc_sha == clf_enc_sha,
            "mlm_to_downstream_max_abs_tensor_diff": max_tensor_diff,
            "lm_head_discarded": not has_lm_head,
            "init_pair_head_sha256": head_sha,
            "init_pair_head_matches_stage6_fairness": head_sha == s6_fairness["shared_init_pair_head_sha256"],
        }
        ckpt_rows.append(
            {
                "stage": "stage5_mlm" if c != "M0" else "pretrained_base",
                "condition": c,
                "mode": "mlm_encoder",
                "checkpoint_path": src_path,
                "weights_file_sha256": file_sha,
                "encoder_no_pooler_sha256": enc_sha,
                "pair_head_sha256": head_sha + " (fresh_init)",
                "differs_from_M0_encoder": enc_sha != pre_enc_shas["M0"],
                "matches_own_pre_ft_encoder": True,
                "mlm_to_downstream_max_tensor_diff": max_tensor_diff,
                "lm_head_present": has_lm_head,
            }
        )
        del mlm_m, clf
        gc.collect()

    # 2. Load Stage 4/6 Frozen downstream checkpoints & verify encoder unchanged, pair_head trained & distinct
    frozen_head_shas: Dict[str, str] = {}
    for c in conds:
        fdir = Path(frozen_ckpt_map[c])
        f_file_sha = compute_file_sha256(fdir / "model_state.pt")
        f_cfg = json.loads((fdir / "model_config.json").read_text(encoding="utf-8"))
        f_bundle = torch.load(fdir / "model_state.pt", map_location="cpu", weights_only=True)
        f_model, _ = EventCausalityClassifier.load_checkpoint(fdir, device="cpu")
        f_enc_sha = compute_encoder_no_pooler_sha256(f_model.encoder)
        f_head_sha = compute_state_dict_sha256(f_model.pair_head)
        frozen_head_shas[c] = f_head_sha
        ckpt_rows.append(
            {
                "stage": "stage4_6_downstream",
                "condition": c,
                "mode": "frozen",
                "checkpoint_path": str(fdir),
                "weights_file_sha256": f_file_sha,
                "encoder_no_pooler_sha256": f_enc_sha,
                "pair_head_sha256": f_head_sha,
                "differs_from_M0_encoder": f_enc_sha != pre_enc_shas["M0"],
                "matches_own_pre_ft_encoder": f_enc_sha == pre_enc_shas[c],
                "mlm_to_downstream_max_tensor_diff": 0.0 if f_enc_sha == pre_enc_shas[c] else -1.0,
                "lm_head_present": any("lm_head" in n for n, _ in f_model.named_parameters()),
                "saved_full_state_flag": bool(f_bundle.get("full_state", True)),
                "config_encoder_checkpoint": f_cfg["encoder_checkpoint"],
            }
        )
        del f_model, f_bundle
        gc.collect()

    # 3. Load Stage 4/6 Fine-tuned downstream checkpoints & verify encoder updated from own pre-FT init
    ft_enc_shas: Dict[str, str] = {}
    ft_head_shas: Dict[str, str] = {}
    for c in conds:
        ftdir = Path(finetuned_ckpt_map[c])
        ft_file_sha = compute_file_sha256(ftdir / "model_state.pt")
        ft_cfg = json.loads((ftdir / "model_config.json").read_text(encoding="utf-8"))
        ft_model, _ = EventCausalityClassifier.load_checkpoint(ftdir, device="cpu")
        ft_enc_sha = compute_encoder_no_pooler_sha256(ft_model.encoder)
        ft_head_sha = compute_state_dict_sha256(ft_model.pair_head)
        ft_enc_shas[c] = ft_enc_sha
        ft_head_shas[c] = ft_head_sha
        post_ft_sds[c] = _extract_encoder_tensors_no_pooler(ft_model.encoder)

        ckpt_rows.append(
            {
                "stage": "stage4_6_downstream",
                "condition": c,
                "mode": "finetuned",
                "checkpoint_path": str(ftdir),
                "weights_file_sha256": ft_file_sha,
                "encoder_no_pooler_sha256": ft_enc_sha,
                "pair_head_sha256": ft_head_sha,
                "differs_from_M0_encoder": ft_enc_sha != pre_enc_shas["M0"],
                "matches_own_pre_ft_encoder": ft_enc_sha == pre_enc_shas[c],
                "mlm_to_downstream_max_tensor_diff": -1.0,
                "lm_head_present": any("lm_head" in n for n, _ in ft_model.named_parameters()),
                "saved_full_state_flag": True,
                "config_encoder_checkpoint": ft_cfg["encoder_checkpoint"],
            }
        )
        del ft_model
        gc.collect()

    # 4. Parameter-space distances (Section 8)
    all_keys = sorted(pre_ft_sds["M0"].keys())
    by_layer: Dict[str, List[str]] = defaultdict(list)
    by_comp: Dict[str, List[str]] = defaultdict(list)
    for k in all_keys:
        lay, comp = _layer_and_component(k)
        by_layer[lay].append(k)
        by_comp[comp].append(k)

    group_specs: List[Tuple[str, str, List[str]]] = [("all", "all_encoder", all_keys)]
    for lay in ["embeddings", "layer_0", "layer_1", "layer_2", "layer_3", "layer_4", "layer_5"]:
        if lay in by_layer:
            group_specs.append(("layer", lay, by_layer[lay]))
    for comp in ["word_embeddings", "position_embeddings", "attention", "ffn", "layernorm"]:
        if comp in by_comp:
            group_specs.append(("component", comp, by_comp[comp]))

    comparisons: List[Tuple[str, str, str, Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = [
        # Stage 5 intermediate MLM vs M0
        ("pre_ft_vs_m0", "M1", "M0", pre_ft_sds["M1"], pre_ft_sds["M0"]),
        ("pre_ft_vs_m0", "M2", "M0", pre_ft_sds["M2"], pre_ft_sds["M0"]),
        ("pre_ft_vs_m0", "M3", "M0", pre_ft_sds["M3"], pre_ft_sds["M0"]),
        ("pre_ft_vs_m0", "M4", "M0", pre_ft_sds["M4"], pre_ft_sds["M0"]),
        # Stage 5 pairwise among M1-M4
        ("pre_ft_pairwise", "M3", "M2", pre_ft_sds["M3"], pre_ft_sds["M2"]),
        ("pre_ft_pairwise", "M3", "M4", pre_ft_sds["M3"], pre_ft_sds["M4"]),
        ("pre_ft_pairwise", "M2", "M4", pre_ft_sds["M2"], pre_ft_sds["M4"]),
        ("pre_ft_pairwise", "M2", "M1", pre_ft_sds["M2"], pre_ft_sds["M1"]),
        ("pre_ft_pairwise", "M3", "M1", pre_ft_sds["M3"], pre_ft_sds["M1"]),
        # Fine-tuned vs M0
        ("post_ft_vs_m0", "FT_M0", "M0", post_ft_sds["M0"], pre_ft_sds["M0"]),
        ("post_ft_vs_m0", "FT_M1", "M0", post_ft_sds["M1"], pre_ft_sds["M0"]),
        ("post_ft_vs_m0", "FT_M2", "M0", post_ft_sds["M2"], pre_ft_sds["M0"]),
        ("post_ft_vs_m0", "FT_M3", "M0", post_ft_sds["M3"], pre_ft_sds["M0"]),
        ("post_ft_vs_m0", "FT_M4", "M0", post_ft_sds["M4"], pre_ft_sds["M0"]),
        # Fine-tuned pairwise
        ("post_ft_pairwise", "FT_M3", "FT_M2", post_ft_sds["M3"], post_ft_sds["M2"]),
        ("post_ft_pairwise", "FT_M3", "FT_M4", post_ft_sds["M3"], post_ft_sds["M4"]),
        ("post_ft_pairwise", "FT_M2", "FT_M4", post_ft_sds["M2"], post_ft_sds["M4"]),
        ("post_ft_pairwise", "FT_M3", "FT_M0", post_ft_sds["M3"], post_ft_sds["M0"]),
        ("post_ft_pairwise", "FT_M1", "FT_M0", post_ft_sds["M1"], post_ft_sds["M0"]),
        # Own fine-tuning drift (FT_Mi vs PreFT_Mi)
        ("ft_drift_from_init", "FT_M0", "M0", post_ft_sds["M0"], pre_ft_sds["M0"]),
        ("ft_drift_from_init", "FT_M1", "M1", post_ft_sds["M1"], pre_ft_sds["M1"]),
        ("ft_drift_from_init", "FT_M2", "M2", post_ft_sds["M2"], pre_ft_sds["M2"]),
        ("ft_drift_from_init", "FT_M3", "M3", post_ft_sds["M3"], pre_ft_sds["M3"]),
        ("ft_drift_from_init", "FT_M4", "M4", post_ft_sds["M4"], pre_ft_sds["M4"]),
    ]

    param_dist_rows: List[Dict[str, object]] = []
    for family, model_a, model_b, sd_a, sd_b in comparisons:
        for grp_type, grp_name, keys in group_specs:
            m = _compute_param_distance_metrics(sd_a, sd_b, keys)
            param_dist_rows.append(
                {
                    "comparison_family": family,
                    "model_a": model_a,
                    "model_b": model_b,
                    "group_type": grp_type,
                    "group_name": grp_name,
                    "num_params": m["num_params"],
                    "abs_l2_diff": round(m["abs_l2_diff"], 6),
                    "rel_l2_diff": round(m["rel_l2_diff"], 8),
                    "cosine_similarity": round(m["cosine_similarity"], 8),
                    "rms_change": round(m["rms_change"], 8),
                    "max_abs_diff": round(m["max_abs_diff"], 6),
                }
            )

    summary_checks = {
        "all_5_pre_ft_encoders_distinct": len(set(pre_enc_shas.values())) == 5,
        "all_4_mlm_encoders_differ_from_M0": all(pre_enc_shas[c] != pre_enc_shas["M0"] for c in ("M1", "M2", "M3", "M4")),
        "all_5_init_pair_heads_identical": len(set(init_head_shas.values())) == 1,
        "all_5_frozen_encoders_match_pre_ft": all(
            r["matches_own_pre_ft_encoder"] for r in ckpt_rows if r["mode"] == "frozen"
        ),
        "all_5_frozen_pair_heads_distinct": len(set(frozen_head_shas.values())) == 5,
        "all_5_finetuned_encoders_updated_from_pre_ft": all(
            not r["matches_own_pre_ft_encoder"] for r in ckpt_rows if r["mode"] == "finetuned"
        ),
        "all_5_finetuned_encoders_distinct": len(set(ft_enc_shas.values())) == 5,
        "all_5_finetuned_pair_heads_distinct": len(set(ft_head_shas.values())) == 5,
        "all_transfer_checks_bit_exact": all(
            v["mlm_to_downstream_sha_exact"]
            and v["mlm_to_downstream_max_abs_tensor_diff"] == 0.0
            and v["lm_head_discarded"]
            and v["expected_manifest_sha_match"]
            for v in transfer_checks.values()
        ),
    }

    return {
        "summary_checks": summary_checks,
        "transfer_checks": transfer_checks,
        "checkpoint_verification_rows": ckpt_rows,
        "parameter_distance_rows": param_dist_rows,
    }


# =============================================================================
# Section 12 — Downstream Implementation Audit (Forward/Backward Diagnostics)
# =============================================================================


def audit_downstream_model_and_gradients(
    m3_mlm_ckpt: str,
    downstream_dir: Path,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
) -> Dict[str, object]:
    """Run controlled read-only forward/backward checks for downstream pooling, ordering, LRs, & gradients."""
    dev_items = load_downstream_jsonl_items(
        downstream_dir / "internal_dev_windows.jsonl",
        labels_path=downstream_dir / "internal_dev_labels.jsonl",
    )
    ds = DownstreamCausalityDataset(dev_items[:8], include_labels=True)
    collator = DownstreamCausalityCollator(
        pad_token_id=int(tokenizer.pad_token_id), include_labels=True
    )
    batch = collator([ds[i] for i in range(4)])
    batch_dev = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

    # 1. Verify vectorized pool_mentions against explicit Python reference loop
    set_all_seeds(42)
    clf = EventCausalityClassifier(
        encoder_checkpoint=m3_mlm_ckpt,
        mlp_hidden_size=256,
        mlp_dropout=0.1,
        freeze_encoder=False,
        pretrained=True,
    ).to(device)
    clf.eval()
    with torch.no_grad():
        hidden = clf.encoder(
            input_ids=batch_dev["input_ids"], attention_mask=batch_dev["attention_mask"]
        ).last_hidden_state
        vec_pooled = clf.pool_mentions(hidden, batch_dev["mention_spans"], batch_dev["mention_mask"])

    max_pool_err = 0.0
    for bi in range(hidden.shape[0]):
        for mi in range(batch_dev["mention_spans"].shape[1]):
            if batch_dev["mention_mask"][bi, mi]:
                s, e = batch_dev["mention_spans"][bi, mi].tolist()
                ref = hidden[bi, s:e].mean(dim=0)
                err = float((vec_pooled[bi, mi] - ref).abs().max().item())
                max_pool_err = max(max_pool_err, err)
            else:
                err = float(vec_pooled[bi, mi].abs().max().item())
                max_pool_err = max(max_pool_err, err)

    # 2. Verify directional asymmetry: [h_src; h_tgt] != [h_tgt; h_src]
    with torch.no_grad():
        h_a = vec_pooled[0, 0:1]
        h_b = vec_pooled[0, 1:2]
        logit_ab = float(clf.score_flat_pairs(h_a, h_b).item())
        logit_ba = float(clf.score_flat_pairs(h_b, h_a).item())
    direction_asymmetric = abs(logit_ab - logit_ba) > 1e-6

    # 3. Verify fine-tuned gradient flow, differential LRs, and unused pooler.dense behavior
    clf.train()
    cfg_ft = DownstreamTrainConfig(
        mode="finetune", lr_encoder=2e-5, lr_head=1e-3, weight_decay=0.01, pos_weight=10.0
    )
    opt_ft, _ = build_optimizer_and_scheduler(clf, cfg_ft, total_optimizer_steps=100)
    opt_lrs = sorted({g["lr"] for g in opt_ft.param_groups})
    opt_ft.zero_grad(set_to_none=True)
    out = clf(
        input_ids=batch_dev["input_ids"],
        attention_mask=batch_dev["attention_mask"],
        mention_spans=batch_dev["mention_spans"],
        mention_mask=batch_dev["mention_mask"],
        pair_src_idx=batch_dev["pair_src_idx"],
        pair_tgt_idx=batch_dev["pair_tgt_idx"],
        pair_mask=batch_dev["pair_mask"],
        pair_labels=batch_dev["pair_labels"],
        pos_weight=10.0,
    )
    out["loss_mean"].backward()
    enc_with_grad = [n for n, p in clf.encoder.named_parameters() if p.grad is not None and p.grad.norm().item() > 0]
    enc_none_grad = [n for n, p in clf.encoder.named_parameters() if p.grad is None]
    head_with_grad = [n for n, p in clf.pair_head.named_parameters() if p.grad is not None and p.grad.norm().item() > 0]

    # 4. Verify frozen mode: encoder stays eval(), zero encoder params in optimizer, zero encoder grads
    clf_fr = EventCausalityClassifier(
        encoder_checkpoint=m3_mlm_ckpt,
        mlp_hidden_size=256,
        mlp_dropout=0.1,
        freeze_encoder=True,
        pretrained=True,
    ).to(device)
    clf_fr.train()
    frozen_enc_eval_mode = not clf_fr.encoder.training
    cfg_fr = DownstreamTrainConfig(mode="frozen", lr_head=1e-3, weight_decay=0.01, pos_weight=10.0)
    opt_fr, _ = build_optimizer_and_scheduler(clf_fr, cfg_fr, total_optimizer_steps=100)
    out_fr = clf_fr(
        input_ids=batch_dev["input_ids"],
        attention_mask=batch_dev["attention_mask"],
        mention_spans=batch_dev["mention_spans"],
        mention_mask=batch_dev["mention_mask"],
        pair_src_idx=batch_dev["pair_src_idx"],
        pair_tgt_idx=batch_dev["pair_tgt_idx"],
        pair_mask=batch_dev["pair_mask"],
        pair_labels=batch_dev["pair_labels"],
        pos_weight=10.0,
    )
    out_fr["loss_mean"].backward()
    frozen_enc_any_grad = any(p.grad is not None for p in clf_fr.encoder.parameters())
    frozen_head_all_grad = all(p.grad is not None and p.grad.norm().item() > 0 for p in clf_fr.pair_head.parameters())

    del clf, clf_fr, opt_ft, opt_fr
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "max_pooling_reference_abs_error": max_pool_err,
        "pooling_exact": max_pool_err < 1e-5,
        "directional_concat_asymmetric": direction_asymmetric,
        "finetune_differential_lrs": opt_lrs,
        "finetune_encoder_params_with_nonzero_grad": len(enc_with_grad),
        "finetune_encoder_params_with_none_grad": enc_none_grad,
        "finetune_head_params_with_nonzero_grad": len(head_with_grad),
        "frozen_encoder_stays_in_eval_mode": frozen_enc_eval_mode,
        "frozen_encoder_zero_grads": not frozen_enc_any_grad,
        "frozen_head_all_nonzero_grads": frozen_head_all_grad,
    }


# =============================================================================
# Section 13 — Independent Evaluation & Prediction Agreement Audit
# =============================================================================


def audit_evaluation_and_prediction_agreement(
    pred_paths_by_mode: Dict[str, Dict[str, str]],
    dev_gold_path: Path,
    dev_parsed_path: Path,
    stage6_baseline_csv: Path,
    stage6_group_fpr_csv: Path,
    stage6_dir_csv: Path,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, object]:
    """Independently recompute Stage 6 metrics from raw mention predictions & quantify agreement."""
    dev_gold = load_gold_event_pairs(dev_gold_path)
    dev_parsed = load_parsed_documents(dev_parsed_path)
    gold_keys = {(gp.doc_id, gp.src_event_id, gp.tgt_event_id) for gp in dev_gold}
    doc_by_id = {d.doc_id: d for d in dev_parsed}

    # Load Stage 6 saved CSVs for cross-checking
    s6_base: Dict[Tuple[str, str, str], Dict] = {}
    with stage6_baseline_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s6_base[(row["mode"], row["condition"], row["threshold_type"])] = row

    s6_dir: Dict[Tuple[str, str], Dict] = {}
    with stage6_dir_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s6_dir[(row["mode"], row["condition"])] = row

    conds = ["M0", "M1", "M2", "M3", "M4"]
    recomputed_rows: List[Dict[str, object]] = []
    agreement_rows: List[Dict[str, object]] = []
    discrepancies: List[str] = []
    consistency_checks: Dict[str, object] = {}

    for mode in ("frozen", "finetuned"):
        mention_preds: Dict[str, List[MentionPairPrediction]] = {}
        agg_preds: Dict[str, Dict[Tuple[str, str, str], EventPairPrediction]] = {}
        dev_thrs: Dict[str, float] = {}

        ref_cand_keys: Optional[List[Tuple[str, str, str]]] = None
        ref_gold_vec: Optional[np.ndarray] = None

        for c in conds:
            mp = load_predictions_jsonl(Path(pred_paths_by_mode[mode][c]))
            mention_preds[c] = mp
            agg = aggregate_mention_predictions_to_event_pairs(mp, aggregation="mean_logit")
            agg_preds[c] = agg
            keys = sorted(agg.keys())
            gvec = np.array([1 if k in gold_keys else 0 for k in keys], dtype=np.int64)
            if ref_cand_keys is None:
                ref_cand_keys = keys
                ref_gold_vec = gvec
            else:
                if keys != ref_cand_keys:
                    discrepancies.append(f"{mode}:{c} candidate key mismatch!")
                if not np.array_equal(gvec, ref_gold_vec):
                    discrepancies.append(f"{mode}:{c} gold label vector mismatch!")

            thr_sel = select_best_threshold_on_dev(mp, dev_gold, split_name="internal_dev", aggregation="mean_logit")
            thr = float(thr_sel["best_threshold"])
            dev_thrs[c] = thr
            ev_t = evaluate_event_level_predictions(mp, dev_gold, threshold=thr, aggregation="mean_logit")
            ev_05 = evaluate_event_level_predictions(mp, dev_gold, threshold=0.50, aggregation="mean_logit")
            pm = compute_participant_group_fpr_and_matched_edge_metrics(agg, dev_gold, dev_parsed, threshold=thr)
            dd = compute_directional_discrimination(agg, dev_gold, threshold=thr)

            # Verify exact agreement with Stage 6 saved CSVs
            ref_row = s6_base[(mode, c, "dev_tuned")]
            ref_f1 = float(ref_row["e2e_f1"])
            ref_ap = float(ref_row["e2e_pr_auc_ap"])
            ref_tp = int(ref_row["e2e_tp"])
            ref_fp = int(ref_row["e2e_fp"])
            ref_fn = int(ref_row["e2e_fn"])
            e2e = ev_t["end_to_end"]
            cr = ev_t["candidate_restricted"]

            f1_diff = abs(e2e["f1"] - ref_f1)
            ap_diff = abs(e2e["pr_auc_ap"] - ref_ap)
            counts_match = (e2e["tp"] == ref_tp and e2e["fp"] == ref_fp and e2e["fn"] == ref_fn)
            if f1_diff > 1e-5 or ap_diff > 1e-5 or not counts_match:
                discrepancies.append(
                    f"{mode}:{c} recomputed mismatch vs Stage 6 CSV: dF1={f1_diff:.2e}, dAP={ap_diff:.2e}, counts={counts_match}"
                )

            # Confusion matrix internal consistency check:
            # tp + fn == total_gold (3505), fp + tn == total_neg_candidates (168546), unreachable_fn == 53
            cm_ok = (
                e2e["tp"] + e2e["fn"] == len(gold_keys)
                and e2e["fp"] + e2e["tn"] == len(keys) - int(gvec.sum())
                and e2e["unreachable_gold_positives_fn"] == len(gold_keys) - int(gvec.sum())
                and e2e["fn"] == cr["fn"] + e2e["unreachable_gold_positives_fn"]
            )
            if not cm_ok:
                discrepancies.append(f"{mode}:{c} confusion matrix inconsistency!")

            # Verify AP scaling by unreachable positives: E2E AP == cand_AP * (reachable_gold / total_gold)
            coverage = int(gvec.sum()) / len(gold_keys)
            ap_ratio_err = abs(e2e["pr_auc_ap"] - cr["pr_auc_ap"] * coverage)
            if ap_ratio_err > 1e-9:
                discrepancies.append(f"{mode}:{c} E2E AP != cand AP * coverage (err={ap_ratio_err:.2e})")

            recomputed_rows.append(
                {
                    "mode": mode,
                    "condition": c,
                    "threshold_dev": thr,
                    "e2e_precision": round(e2e["precision"], 6),
                    "e2e_recall": round(e2e["recall"], 6),
                    "e2e_f1": round(e2e["f1"], 6),
                    "e2e_ap": round(e2e["pr_auc_ap"], 6),
                    "e2e_f1_thr05": round(ev_05["end_to_end"]["f1"], 6),
                    "cand_f1": round(cr["f1"], 6),
                    "cand_ap": round(cr["pr_auc_ap"], 6),
                    "tp": e2e["tp"],
                    "fp": e2e["fp"],
                    "fn": e2e["fn"],
                    "tn": e2e["tn"],
                    "unreachable_fn": e2e["unreachable_gold_positives_fn"],
                    "participant_matched_ap": round(pm["participant_matched_subset"]["pr_auc_ap"], 6),
                    "participant_matched_f1": round(pm["participant_matched_subset"]["f1"], 6),
                    "group0_fpr": round(pm["groups"]["group_0_neither_causal"]["fpr_dev_thr"], 6),
                    "group1_fpr": round(pm["groups"]["group_1_one_causal"]["fpr_dev_thr"], 6),
                    "group2_fpr": round(pm["groups"]["group_2_both_causal"]["fpr_dev_thr"], 6),
                    "dir_rank_acc": round(dd["correct_direction_rank_rate"], 6),
                    "rev_fpr_dev_thr": round(dd["reverse_fpr_dev_thr"], 6),
                    "matches_stage6_csv_exact": bool(f1_diff <= 1e-5 and ap_diff <= 1e-5 and counts_match),
                    "cm_and_ap_coverage_consistent": bool(cm_ok and ap_ratio_err <= 1e-9),
                }
            )

        assert ref_cand_keys is not None and ref_gold_vec is not None
        # Precompute arrays for all pairwise agreement/correlation diagnostics
        logits_by_c = {c: np.array([agg_preds[c][k].aggregated_logit for k in ref_cand_keys], dtype=np.float64) for c in conds}
        probs_by_c = {c: np.array([agg_preds[c][k].probability for k in ref_cand_keys], dtype=np.float64) for c in conds}
        g2_mask = np.array(
            [
                (k not in gold_keys)
                and doc_by_id[k[0]].events[k[1]].is_causal_participant
                and doc_by_id[k[0]].events[k[2]].is_causal_participant
                for k in ref_cand_keys
            ],
            dtype=bool,
        )
        pos_mask = ref_gold_vec == 1

        # Also check matched-top-K positive prediction count (matching M3's predicted-positive count!)
        k_match = int((probs_by_c["M3"] >= dev_thrs["M3"]).sum())
        topk_mask_by_c = {}
        for c in conds:
            order = np.argsort(-probs_by_c[c], kind="mergesort")
            mask = np.zeros(len(ref_cand_keys), dtype=bool)
            mask[order[:k_match]] = True
            topk_mask_by_c[c] = mask

        pairs_to_compare = [
            ("M3", "M2"), ("M3", "M4"), ("M2", "M4"),
            ("M2", "M1"), ("M3", "M1"), ("M1", "M0"),
            ("M2", "M0"), ("M3", "M0"), ("M4", "M0"), ("M4", "M1"),
        ]
        for cb, ca in pairs_to_compare:
            la, lb = logits_by_c[ca], logits_by_c[cb]
            pa, pb = probs_by_c[ca], probs_by_c[cb]
            r_logit = float(pearsonr(la, lb).statistic)
            rho_logit = float(spearmanr(la, lb).statistic)
            r_prob = float(pearsonr(pa, pb).statistic)
            r_pos_logit = float(pearsonr(la[pos_mask], lb[pos_mask]).statistic)
            r_g2_logit = float(pearsonr(la[g2_mask], lb[g2_mask]).statistic)
            exact_identical_scores = bool(np.allclose(la, lb, atol=1e-9))

            ya = pa >= dev_thrs[ca]
            yb = pb >= dev_thrs[cb]
            agree = float(np.mean(ya == yb))
            inter = int((ya & yb).sum())
            union = int((ya | yb).sum())
            jacc_dev = inter / max(1, union)

            # Cohen's kappa
            p_yes_a = float(ya.mean())
            p_yes_b = float(yb.mean())
            p_exp = p_yes_a * p_yes_b + (1.0 - p_yes_a) * (1.0 - p_yes_b)
            kappa_dev = (agree - p_exp) / max(1e-12, 1.0 - p_exp)

            # TP and FP turnover (Model B vs Model A at dev thresholds)
            b_tp_a_fn = int((yb & ~ya & pos_mask).sum())
            a_tp_b_fn = int((ya & ~yb & pos_mask).sum())
            b_fp_a_tn = int((yb & ~ya & ~pos_mask).sum())
            a_fp_b_tn = int((ya & ~yb & ~pos_mask).sum())

            # Matched predicted-positive-count (top-K) Jaccard & TP turnover
            ka = topk_mask_by_c[ca]
            kb = topk_mask_by_c[cb]
            jacc_topk = int((ka & kb).sum()) / max(1, int((ka | kb).sum()))
            topk_b_tp_a_fn = int((kb & ~ka & pos_mask).sum())
            topk_a_tp_b_fn = int((ka & ~kb & pos_mask).sum())

            agreement_rows.append(
                {
                    "mode": mode,
                    "model_b": cb,
                    "model_a": ca,
                    "scores_identical": exact_identical_scores,
                    "pearson_r_logits_all": round(r_logit, 6),
                    "spearman_rho_logits_all": round(rho_logit, 6),
                    "pearson_r_probs_all": round(r_prob, 6),
                    "pearson_r_logits_gold_pos": round(r_pos_logit, 6),
                    "pearson_r_logits_group2_neg": round(r_g2_logit, 6),
                    "mean_abs_logit_diff": round(float(np.mean(np.abs(lb - la))), 6),
                    "dev_thr_b": dev_thrs[cb],
                    "dev_thr_a": dev_thrs[ca],
                    "binary_agreement_dev_thr": round(agree, 6),
                    "cohen_kappa_dev_thr": round(kappa_dev, 6),
                    "pos_pred_jaccard_dev_thr": round(jacc_dev, 6),
                    "b_tp_a_fn_dev_thr": b_tp_a_fn,
                    "a_tp_b_fn_dev_thr": a_tp_b_fn,
                    "b_fp_a_tn_dev_thr": b_fp_a_tn,
                    "a_fp_b_tn_dev_thr": a_fp_b_tn,
                    "matched_topk_k": k_match,
                    "pos_pred_jaccard_matched_topk": round(jacc_topk, 6),
                    "b_tp_a_fn_matched_topk": topk_b_tp_a_fn,
                    "a_tp_b_fn_matched_topk": topk_a_tp_b_fn,
                }
            )

        # Spot-check primary M3 vs M2 and M3 vs M4 bootstrap reproduction
        boot_32 = paired_bootstrap_f1_and_ap(
            mention_preds["M2"], mention_preds["M3"], dev_gold,
            threshold_a=dev_thrs["M2"], threshold_b=dev_thrs["M3"],
            num_resamples=bootstrap_resamples, seed=seed,
        )
        boot_34 = paired_bootstrap_f1_and_ap(
            mention_preds["M4"], mention_preds["M3"], dev_gold,
            threshold_a=dev_thrs["M4"], threshold_b=dev_thrs["M3"],
            num_resamples=bootstrap_resamples, seed=seed,
        )
        consistency_checks[mode] = {
            "num_candidate_event_pairs": len(ref_cand_keys),
            "num_reachable_gold_pos": int(ref_gold_vec.sum()),
            "num_total_gold_pos": len(gold_keys),
            "num_unreachable_gold_pos": len(gold_keys) - int(ref_gold_vec.sum()),
            "no_identical_score_vectors_across_conditions": all(
                not r["scores_identical"] for r in agreement_rows if r["mode"] == mode
            ),
            "bootstrap_M3_minus_M2": {
                "f1_diff_pp": boot_32["f1_diff_pp"],
                "f1_ci_pp": [boot_32["f1_ci_low_pp"], boot_32["f1_ci_high_pp"]],
                "ap_diff_pp": boot_32["ap_diff_pp"],
                "ap_ci_pp": [boot_32["ap_ci_low_pp"], boot_32["ap_ci_high_pp"]],
            },
            "bootstrap_M3_minus_M4": {
                "f1_diff_pp": boot_34["f1_diff_pp"],
                "f1_ci_pp": [boot_34["f1_ci_low_pp"], boot_34["f1_ci_high_pp"]],
                "ap_diff_pp": boot_34["ap_diff_pp"],
                "ap_ci_pp": [boot_34["ap_ci_low_pp"], boot_34["ap_ci_high_pp"]],
            },
        }

    return {
        "discrepancies": discrepancies,
        "all_recomputed_exact_match": len(discrepancies) == 0,
        "consistency_checks": consistency_checks,
        "recomputed_metrics_rows": recomputed_rows,
        "prediction_agreement_rows": agreement_rows,
    }
