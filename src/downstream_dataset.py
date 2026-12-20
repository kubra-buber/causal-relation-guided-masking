"""Downstream directional event-causality dataset construction and PyTorch Dataset.

Key guarantees:
- Reuses Stage 1 parsing, DistilRoBERTa-base alignment, and L=512 O=0% windowing unchanged.
- Generates ordered mention pairs (m_i, m_j) only when BOTH complete trigger spans occur
  in the same window and belong to DISTINCT parent events (no self-pairs or within-event pairs).
- Separates model-facing window/candidate data from gold supervision labels and diagnostic metadata.
- Tracks ALL document-level gold causal event pairs, including unreachable cross-window pairs,
  so end-to-end event-level evaluation always counts unreachable gold positives as false negatives.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

from src.dataset import ParsedDocument, compute_sha256
from src.tokenization import DEFAULT_MODEL_NAME, TokenizedDocument, align_documents
from src.windowing import DocumentWindow, build_corpus_windows


@dataclass(frozen=True)
class DownstreamMention:
    """One complete event mention visible inside a downstream input window."""

    mention_idx: int  # 0..M-1 within window
    mention_id: str
    event_id: str
    sent_id: int
    window_subword_span: Tuple[int, int]  # Half-open [start, end) in window input_ids
    doc_subword_span: Tuple[int, int]
    trigger_word: str
    event_type: Optional[str] = None


@dataclass(frozen=True)
class DownstreamPair:
    """One ordered mention-level directional candidate pair (src -> tgt)."""

    pair_id: str
    src_idx: int
    tgt_idx: int
    src_mention_id: str
    tgt_mention_id: str
    src_event_id: str
    tgt_event_id: str
    label: int  # 1 if CAUSE or PRECONDITION (src_event -> tgt_event), else 0
    relation_types: Tuple[str, ...]  # e.g. (), ("CAUSE",), ("PRECONDITION",), or dual
    token_distance: int  # signed: tgt_start - src_start (in window subwords)
    abs_token_distance: int  # non-negative gap between spans (0 if adjacent/overlapping)
    sentence_distance: int  # signed: tgt_sent_id - src_sent_id
    abs_sentence_distance: int
    is_forward: bool  # True if src appears before tgt in window


@dataclass(frozen=True)
class GoldEventPair:
    """One unique directed document-level gold causal event pair (CAUSE or PRECONDITION)."""

    doc_id: str
    src_event_id: str
    tgt_event_id: str
    relation_types: Tuple[str, ...]  # deduplicated sorted types for this ordered event pair
    is_reachable: bool
    unreachable_reason: str  # "reachable", "cross_window_split", "endpoint_partial_only", "missing_mentions"
    num_candidate_mention_pairs: int
    is_within_sentence: bool
    min_sentence_distance: int
    min_subword_distance: int
    src_num_mentions: int
    tgt_num_mentions: int
    is_multi_mention_pair: bool


@dataclass
class DownstreamWindowRecord:
    """Complete downstream representation for one unmasked input window."""

    window_id: str
    doc_id: str
    split: str
    window_index: int
    max_length: int
    overlap_fraction: float
    doc_subword_span: Tuple[int, int]
    input_ids: List[int]  # Original UNMASKED DistilRoBERTa token IDs (incl. <s>, </s>)
    attention_mask: List[int]
    mentions: List[DownstreamMention] = field(default_factory=list)
    pairs: List[DownstreamPair] = field(default_factory=list)

    def to_model_facing_dict(self) -> Dict:
        """Strictly model-facing serialization (NO gold causal labels or relation types)."""
        return {
            "window_id": self.window_id,
            "doc_id": self.doc_id,
            "split": self.split,
            "window_index": self.window_index,
            "max_length": self.max_length,
            "overlap_fraction": self.overlap_fraction,
            "doc_subword_span": list(self.doc_subword_span),
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "mention_spans": [list(m.window_subword_span) for m in self.mentions],
            "mention_ids": [m.mention_id for m in self.mentions],
            "mention_event_ids": [m.event_id for m in self.mentions],
            "mention_sent_ids": [m.sent_id for m in self.mentions],
            "pair_ids": [p.pair_id for p in self.pairs],
            "pair_src_idx": [p.src_idx for p in self.pairs],
            "pair_tgt_idx": [p.tgt_idx for p in self.pairs],
            "pair_src_event_ids": [p.src_event_id for p in self.pairs],
            "pair_tgt_event_ids": [p.tgt_event_id for p in self.pairs],
        }

    def to_label_and_diagnostic_dict(self) -> Dict:
        """Separated supervision labels and offline diagnostic metadata."""
        return {
            "window_id": self.window_id,
            "doc_id": self.doc_id,
            "split": self.split,
            "mention_metadata": [
                {
                    "mention_idx": m.mention_idx,
                    "mention_id": m.mention_id,
                    "event_id": m.event_id,
                    "sent_id": m.sent_id,
                    "window_subword_span": list(m.window_subword_span),
                    "doc_subword_span": list(m.doc_subword_span),
                    "trigger_word": m.trigger_word,
                    "event_type": m.event_type,
                }
                for m in self.mentions
            ],
            "pair_ids": [p.pair_id for p in self.pairs],
            "pair_labels": [p.label for p in self.pairs],
            "pair_relation_types": [list(p.relation_types) for p in self.pairs],
            "pair_token_distances": [p.token_distance for p in self.pairs],
            "pair_abs_token_distances": [p.abs_token_distance for p in self.pairs],
            "pair_sentence_distances": [p.sentence_distance for p in self.pairs],
            "pair_abs_sentence_distances": [p.abs_sentence_distance for p in self.pairs],
            "pair_is_forward": [p.is_forward for p in self.pairs],
        }


def _span_gap(span_a: Tuple[int, int], span_b: Tuple[int, int]) -> int:
    if span_a[1] <= span_b[0]:
        return span_b[0] - span_a[1]
    if span_b[1] <= span_a[0]:
        return span_a[0] - span_b[1]
    return 0


def build_downstream_for_document(
    tok_doc: TokenizedDocument,
    doc_windows: Sequence[DocumentWindow],
    causal_relation_types: Sequence[str] = ("CAUSE", "PRECONDITION"),
) -> Tuple[List[DownstreamWindowRecord], List[GoldEventPair]]:
    """Build directional mention-level candidate windows and document-level gold event pairs."""
    doc = tok_doc.doc
    allowed_rel_types = set(causal_relation_types)

    # Deduplicate gold ordered event pairs (preserving multiple relation types if any exist).
    gold_pair_types: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for rel in doc.causal_relations:
        if rel.relation_type in allowed_rel_types and rel.source_event_id != rel.target_event_id:
            gold_pair_types[(rel.source_event_id, rel.target_event_id)].add(rel.relation_type)

    # Map event_id -> aligned subword spans & sentence IDs for gold distance computation
    ev_aligned: Dict[str, List[Tuple[int, Tuple[int, int]]]] = defaultdict(list)
    for am in tok_doc.aligned_mentions:
        ev_aligned[am.mention.event_id].append((am.mention.sent_id, am.subword_span))

    # Build window records & track reachable candidate mention pairs per ordered event pair
    window_records: List[DownstreamWindowRecord] = []
    event_pair_cand_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    seen_complete_eids: Set[str] = set()
    seen_partial_eids: Set[str] = set()
    seen_pair_ids: Set[str] = set()

    for win in doc_windows:
        seen_complete_eids.update(win.complete_event_ids)
        seen_partial_eids.update(win.partial_event_ids)

        # Deterministic ordering of complete mentions inside the window
        sorted_wms = sorted(
            win.complete_mentions,
            key=lambda wm: (wm.window_subword_span[0], wm.window_subword_span[1], wm.mention_id),
        )
        mentions: List[DownstreamMention] = [
            DownstreamMention(
                mention_idx=idx,
                mention_id=wm.mention_id,
                event_id=wm.event_id,
                sent_id=wm.sent_id,
                window_subword_span=wm.window_subword_span,
                doc_subword_span=wm.doc_subword_span,
                trigger_word=wm.trigger_word,
                event_type=wm.event_type,
            )
            for idx, wm in enumerate(sorted_wms)
        ]

        pairs: List[DownstreamPair] = []
        n_m = len(mentions)
        for i in range(n_m):
            m_src = mentions[i]
            for j in range(n_m):
                if i == j:
                    continue
                m_tgt = mentions[j]
                # Exclude within-event (same coreference chain) pairs!
                if m_src.event_id == m_tgt.event_id:
                    continue

                ep_key = (m_src.event_id, m_tgt.event_id)
                rel_types = tuple(sorted(gold_pair_types.get(ep_key, ())))
                label = 1 if rel_types else 0
                event_pair_cand_counts[ep_key] += 1

                pair_id = f"{win.window_id}::{m_src.mention_id}::{m_tgt.mention_id}"
                assert pair_id not in seen_pair_ids, f"Duplicate pair_id generated: {pair_id}"
                seen_pair_ids.add(pair_id)

                tok_dist = m_tgt.window_subword_span[0] - m_src.window_subword_span[0]
                abs_tok_dist = _span_gap(m_src.window_subword_span, m_tgt.window_subword_span)
                sent_dist = m_tgt.sent_id - m_src.sent_id
                abs_sent_dist = abs(sent_dist)

                pairs.append(
                    DownstreamPair(
                        pair_id=pair_id,
                        src_idx=i,
                        tgt_idx=j,
                        src_mention_id=m_src.mention_id,
                        tgt_mention_id=m_tgt.mention_id,
                        src_event_id=m_src.event_id,
                        tgt_event_id=m_tgt.event_id,
                        label=label,
                        relation_types=rel_types,
                        token_distance=tok_dist,
                        abs_token_distance=abs_tok_dist,
                        sentence_distance=sent_dist,
                        abs_sentence_distance=abs_sent_dist,
                        is_forward=(m_src.window_subword_span[0] < m_tgt.window_subword_span[0]),
                    )
                )

        window_records.append(
            DownstreamWindowRecord(
                window_id=win.window_id,
                doc_id=win.doc_id,
                split=win.split,
                window_index=win.window_index,
                max_length=win.max_length,
                overlap_fraction=win.overlap_fraction,
                doc_subword_span=win.doc_subword_span,
                input_ids=list(win.input_ids),
                attention_mask=list(win.attention_mask),
                mentions=mentions,
                pairs=pairs,
            )
        )

    # Construct complete document-level gold event pair inventory (including unreachable positives!)
    gold_event_pairs: List[GoldEventPair] = []
    for (src_eid, tgt_eid) in sorted(gold_pair_types.keys()):
        rtypes = tuple(sorted(gold_pair_types[(src_eid, tgt_eid)]))
        cand_cnt = event_pair_cand_counts.get((src_eid, tgt_eid), 0)
        is_reach = cand_cnt > 0

        src_ams = ev_aligned.get(src_eid, [])
        tgt_ams = ev_aligned.get(tgt_eid, [])
        if is_reach:
            reason = "reachable"
        elif not src_ams or not tgt_ams:
            reason = "missing_mentions"
        elif (src_eid in seen_complete_eids) and (tgt_eid in seen_complete_eids):
            reason = "cross_window_split"
        elif (src_eid in seen_partial_eids) or (tgt_eid in seen_partial_eids):
            reason = "endpoint_partial_only"
        else:
            reason = "missing_mentions"

        min_sd = None
        min_sub_gap = None
        for s1, sp1 in src_ams:
            for s2, sp2 in tgt_ams:
                sd = abs(s1 - s2)
                if min_sd is None or sd < min_sd:
                    min_sd = sd
                gap = _span_gap(sp1, sp2)
                if min_sub_gap is None or gap < min_sub_gap:
                    min_sub_gap = gap

        src_m_cnt = len(doc.events[src_eid].mentions) if src_eid in doc.events else 0
        tgt_m_cnt = len(doc.events[tgt_eid].mentions) if tgt_eid in doc.events else 0

        gold_event_pairs.append(
            GoldEventPair(
                doc_id=doc.doc_id,
                src_event_id=src_eid,
                tgt_event_id=tgt_eid,
                relation_types=rtypes,
                is_reachable=is_reach,
                unreachable_reason=reason,
                num_candidate_mention_pairs=cand_cnt,
                is_within_sentence=(min_sd == 0),
                min_sentence_distance=min_sd if min_sd is not None else -1,
                min_subword_distance=min_sub_gap if min_sub_gap is not None else -1,
                src_num_mentions=src_m_cnt,
                tgt_num_mentions=tgt_m_cnt,
                is_multi_mention_pair=(src_m_cnt > 1 or tgt_m_cnt > 1),
            )
        )

    return window_records, gold_event_pairs


def build_downstream_split(
    parsed_docs: Sequence[ParsedDocument],
    tokenizer: PreTrainedTokenizerBase,
    model_name: str = DEFAULT_MODEL_NAME,
    max_length: int = 512,
    overlap_fraction: float = 0.0,
    causal_relation_types: Sequence[str] = ("CAUSE", "PRECONDITION"),
) -> Tuple[List[DownstreamWindowRecord], List[GoldEventPair]]:
    """Build downstream window records and document-level gold event pairs for an entire split."""
    tok_docs = align_documents(parsed_docs, tokenizer, model_name=model_name)
    _, windows_by_doc = build_corpus_windows(
        tok_docs, tokenizer, max_length=max_length, overlap_fraction=overlap_fraction
    )

    all_records: List[DownstreamWindowRecord] = []
    all_gold_pairs: List[GoldEventPair] = []
    for td in tok_docs:
        doc_wins = windows_by_doc.get(td.doc.doc_id, [])
        win_recs, gold_pairs = build_downstream_for_document(
            td, doc_wins, causal_relation_types=causal_relation_types
        )
        all_records.extend(win_recs)
        all_gold_pairs.extend(gold_pairs)

    return all_records, all_gold_pairs


def save_downstream_split(
    split_name: str,
    window_records: Sequence[DownstreamWindowRecord],
    gold_event_pairs: Sequence[GoldEventPair],
    out_dir: Path,
) -> Dict[str, Dict]:
    """Persist separated model-facing windows, supervision labels, and gold event pairs + SHA-256."""
    out_dir.mkdir(parents=True, exist_ok=True)
    win_path = out_dir / f"{split_name}_windows.jsonl"
    lbl_path = out_dir / f"{split_name}_labels.jsonl"
    gold_path = out_dir / f"{split_name}_gold_event_pairs.jsonl"

    with win_path.open("w", encoding="utf-8") as fw, lbl_path.open("w", encoding="utf-8") as fl:
        for rec in window_records:
            fw.write(json.dumps(rec.to_model_facing_dict()) + "\n")
            fl.write(json.dumps(rec.to_label_and_diagnostic_dict()) + "\n")

    with gold_path.open("w", encoding="utf-8") as fg:
        for gp in gold_event_pairs:
            d = asdict(gp)
            d["relation_types"] = list(gp.relation_types)
            fg.write(json.dumps(d) + "\n")

    return {
        "windows_file": {
            "path": str(win_path),
            "sha256": compute_sha256(win_path),
            "size_bytes": win_path.stat().st_size,
            "num_records": len(window_records),
        },
        "labels_file": {
            "path": str(lbl_path),
            "sha256": compute_sha256(lbl_path),
            "size_bytes": lbl_path.stat().st_size,
            "num_records": len(window_records),
        },
        "gold_event_pairs_file": {
            "path": str(gold_path),
            "sha256": compute_sha256(gold_path),
            "size_bytes": gold_path.stat().st_size,
            "num_records": len(gold_event_pairs),
        },
    }


def load_gold_event_pairs(path: Path) -> List[GoldEventPair]:
    """Load document-level gold event pairs from JSONL."""
    pairs: List[GoldEventPair] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            d = json.loads(stripped)
            d["relation_types"] = tuple(d["relation_types"])
            pairs.append(GoldEventPair(**d))
    return pairs


def load_downstream_jsonl_items(
    windows_path: Path,
    labels_path: Optional[Path] = None,
) -> List[Dict]:
    """Load model-facing window dicts, optionally joining supervision labels by window_id.

    Keep ``labels_path=None`` for pure inference / held-out evaluation inputs so gold
    labels are never attached to model-facing items.
    """
    items: List[Dict] = []
    with windows_path.open("r", encoding="utf-8") as fw:
        for line in fw:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))

    if labels_path is not None:
        labels_by_wid: Dict[str, Dict] = {}
        with labels_path.open("r", encoding="utf-8") as fl:
            for line in fl:
                stripped = line.strip()
                if stripped:
                    ld = json.loads(stripped)
                    labels_by_wid[ld["window_id"]] = ld
        for item in items:
            wid = item["window_id"]
            if wid not in labels_by_wid:
                raise KeyError(f"Missing label record for window_id={wid!r}")
            ld = labels_by_wid[wid]
            if ld["pair_ids"] != item["pair_ids"]:
                raise ValueError(f"Pair ID alignment mismatch for window_id={wid!r}")
            item["pair_labels"] = ld["pair_labels"]
    return items


class DownstreamCausalityDataset(Dataset):
    """PyTorch Dataset yielding one unmasked window and its ordered mention pairs per item.

    Never attaches causal participation flags, gold relation types, event types, or
    shuffled labels to model-facing items.
    """

    def __init__(
        self,
        items: Sequence[Dict | DownstreamWindowRecord],
        include_labels: bool = True,
        skip_empty_pair_windows: bool = False,
    ) -> None:
        self.include_labels = bool(include_labels)
        normalized: List[Dict] = []
        for raw in items:
            if isinstance(raw, DownstreamWindowRecord):
                d = raw.to_model_facing_dict()
                if self.include_labels:
                    d["pair_labels"] = [p.label for p in raw.pairs]
            elif isinstance(raw, dict):
                # Strip any unexpected diagnostic/leakage keys defensively
                d = {
                    "window_id": raw["window_id"],
                    "doc_id": raw["doc_id"],
                    "split": raw.get("split", "unknown"),
                    "input_ids": list(raw["input_ids"]),
                    "attention_mask": list(raw["attention_mask"]),
                    "mention_spans": [list(sp) for sp in raw["mention_spans"]],
                    "mention_ids": list(raw["mention_ids"]),
                    "mention_event_ids": list(raw["mention_event_ids"]),
                    "pair_ids": list(raw["pair_ids"]),
                    "pair_src_idx": list(raw["pair_src_idx"]),
                    "pair_tgt_idx": list(raw["pair_tgt_idx"]),
                    "pair_src_event_ids": list(raw["pair_src_event_ids"]),
                    "pair_tgt_event_ids": list(raw["pair_tgt_event_ids"]),
                }
                if self.include_labels and "pair_labels" in raw:
                    d["pair_labels"] = list(raw["pair_labels"])
            else:
                raise TypeError(f"Unsupported item type: {type(raw).__name__}")

            if skip_empty_pair_windows and len(d["pair_src_idx"]) == 0:
                continue
            normalized.append(d)

        self.items = normalized

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict:
        return self.items[idx]
