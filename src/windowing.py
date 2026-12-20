"""Deterministic, annotation-independent input window construction for DistilRoBERTa."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

from transformers import PreTrainedTokenizerBase

from src.tokenization import AlignedMention, TokenizedDocument


def round_half_up(value: float) -> int:
    """Explicit deterministic rounding convention: half-up for non-negative values."""
    if value < 0:
        raise ValueError(f"round_half_up expects non-negative value, got {value}")
    return int(math.floor(value + 0.5))


@dataclass(frozen=True)
class WindowMention:
    """An AlignedMention projected into a specific input window."""

    mention_id: str
    event_id: str
    event_type: str | None
    sent_id: int
    trigger_word: str
    is_causal_participant: bool
    causal_role: str
    doc_subword_span: Tuple[int, int]  # Original doc subword [start, end)
    window_subword_span: Tuple[int, int]  # Window-local [start, end) (clipped if partial)
    is_complete: bool


@dataclass
class DocumentWindow:
    """A single model-ready input window with explicit trigger and eligibility index sets."""

    window_id: str
    doc_id: str
    split: str
    window_index: int
    max_length: int
    overlap_fraction: float
    doc_subword_span: Tuple[int, int]  # Half-open [start, end) in doc.input_ids
    input_ids: List[int]  # Includes leading <s> and trailing </s>
    attention_mask: List[int]
    special_tokens_mask: List[int]
    # Window-local sorted index lists (strictly excluding special/padding tokens)
    eligible_positions: List[int]
    all_event_positions: List[int]
    causal_event_positions: List[int]
    other_event_positions: List[int]
    partial_event_positions: List[int]
    partial_causal_positions: List[int]
    overlap_event_positions: List[int]
    cross_category_overlap_positions: List[int]
    complete_mentions: List[WindowMention] = field(default_factory=list)
    partial_mentions: List[WindowMention] = field(default_factory=list)
    complete_event_ids: Set[str] = field(default_factory=set)
    complete_causal_event_ids: Set[str] = field(default_factory=set)
    partial_event_ids: Set[str] = field(default_factory=set)

    @property
    def seq_len(self) -> int:
        return len(self.input_ids)

    @property
    def num_eligible_tokens(self) -> int:
        return len(self.eligible_positions)

    def to_compact_dict(self) -> Dict:
        """Compact JSON-serializable representation reusable in Stage 2."""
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
            "special_tokens_mask": self.special_tokens_mask,
            "eligible_positions": self.eligible_positions,
            "all_event_positions": self.all_event_positions,
            "causal_event_positions": self.causal_event_positions,
            "other_event_positions": self.other_event_positions,
            "partial_event_positions": self.partial_event_positions,
            "complete_mentions": [
                {
                    "mention_id": wm.mention_id,
                    "event_id": wm.event_id,
                    "is_causal_participant": wm.is_causal_participant,
                    "causal_role": wm.causal_role,
                    "window_subword_span": list(wm.window_subword_span),
                }
                for wm in self.complete_mentions
            ],
            "partial_mentions": [
                {
                    "mention_id": wm.mention_id,
                    "event_id": wm.event_id,
                    "is_causal_participant": wm.is_causal_participant,
                    "window_subword_span": list(wm.window_subword_span),
                }
                for wm in self.partial_mentions
            ],
        }


def compute_window_geometry(max_length: int, overlap_fraction: float) -> Tuple[int, int, int]:
    """Return ``(content_length, overlap_tokens, stride)`` for a window configuration.

    ``max_length`` includes the 2 required DistilRoBERTa boundary tokens (``<s>`` and ``</s>``).
    ``overlap_tokens = round_half_up(content_length * overlap_fraction)``.
    For L=128/256/512 and overlap=0.25, content_length=126/254/510,
    overlap_tokens=32/64/128, stride=94/190/382.
    """
    if max_length < 4:
        raise ValueError(f"max_length must be >= 4, got {max_length}")
    if not (0.0 <= overlap_fraction < 1.0):
        raise ValueError(f"overlap_fraction must be in [0.0, 1.0), got {overlap_fraction}")

    content_length = max_length - 2
    overlap_tokens = round_half_up(content_length * overlap_fraction)
    if overlap_tokens >= content_length:
        overlap_tokens = content_length - 1
    stride = content_length - overlap_tokens
    return content_length, overlap_tokens, stride


def build_document_windows(
    tok_doc: TokenizedDocument,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 256,
    overlap_fraction: float = 0.0,
) -> List[DocumentWindow]:
    """Slice a TokenizedDocument into deterministic, annotation-independent windows.

    - Window boundaries depend ONLY on ``len(tok_doc.input_ids)``, ``max_length``,
      and ``overlap_fraction`` — never on event or causal annotations.
    - Never truncates or discards remaining document tokens.
    - Special tokens (``<s>``, ``</s>``, ``<pad>``) are strictly excluded from
      ``eligible_positions`` and all trigger index sets.
    - Complete triggers (entire subword span inside the window) are tracked in
      ``all_event_positions`` / ``causal_event_positions`` / ``other_event_positions``
      with causal-precedence deduplication for overlapping spans.
    - Boundary-crossing partial triggers are tracked separately in ``partial_mentions``
      and ``partial_event_positions``.
    """
    content_length, _, stride = compute_window_geometry(max_length, overlap_fraction)
    cls_id = int(tokenizer.cls_token_id)
    sep_id = int(tokenizer.sep_token_id)
    special_id_set = {
        int(x)
        for x in (
            tokenizer.cls_token_id,
            tokenizer.sep_token_id,
            tokenizer.pad_token_id,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
        )
        if x is not None
    }

    doc_ids = tok_doc.input_ids
    total_subwords = len(doc_ids)

    # Compute pure positional spans independent of annotations.
    spans: List[Tuple[int, int]] = []
    if total_subwords == 0:
        spans.append((0, 0))
    else:
        start = 0
        while start < total_subwords:
            end = min(start + content_length, total_subwords)
            spans.append((start, end))
            if end == total_subwords:
                break
            start += stride

    overlap_pct = int(round(overlap_fraction * 100))
    windows: List[DocumentWindow] = []

    for win_idx, (doc_s, doc_e) in enumerate(spans):
        slice_ids = doc_ids[doc_s:doc_e]
        win_input_ids = [cls_id] + slice_ids + [sep_id]
        seq_len = len(win_input_ids)
        assert seq_len <= max_length, f"Window length {seq_len} exceeds max_length={max_length}"

        attention_mask = [1] * seq_len
        special_tokens_mask = [
            1 if (i == 0 or i == seq_len - 1 or tok_id in special_id_set) else 0
            for i, tok_id in enumerate(win_input_ids)
        ]
        eligible_set = {i for i, is_spec in enumerate(special_tokens_mask) if is_spec == 0}

        complete_mentions: List[WindowMention] = []
        partial_mentions: List[WindowMention] = []
        complete_event_ids: Set[str] = set()
        complete_causal_event_ids: Set[str] = set()
        partial_event_ids: Set[str] = set()

        all_ev_pos: Set[int] = set()
        causal_pos: Set[int] = set()
        noncausal_pos: Set[int] = set()
        pos_mention_counts: Dict[int, int] = {}
        partial_ev_pos: Set[int] = set()
        partial_causal_pos: Set[int] = set()

        for am in tok_doc.aligned_mentions:
            m_s, m_e = am.subword_span
            # Does mention intersect this window at all?
            if m_e <= doc_s or m_s >= doc_e:
                continue

            is_complete = (m_s >= doc_s) and (m_e <= doc_e)
            # Shift by +1 because index 0 is <s>.
            loc_s = max(m_s, doc_s) - doc_s + 1
            loc_e = min(m_e, doc_e) - doc_s + 1

            wm = WindowMention(
                mention_id=am.mention.mention_id,
                event_id=am.mention.event_id,
                event_type=am.mention.event_type,
                sent_id=am.mention.sent_id,
                trigger_word=am.mention.trigger_word,
                is_causal_participant=am.mention.is_causal_participant,
                causal_role=am.mention.causal_role,
                doc_subword_span=(m_s, m_e),
                window_subword_span=(loc_s, loc_e),
                is_complete=is_complete,
            )

            valid_positions = [p for p in range(loc_s, loc_e) if p in eligible_set]

            if is_complete:
                complete_mentions.append(wm)
                complete_event_ids.add(wm.event_id)
                if wm.is_causal_participant:
                    complete_causal_event_ids.add(wm.event_id)
                for p in valid_positions:
                    all_ev_pos.add(p)
                    pos_mention_counts[p] = pos_mention_counts.get(p, 0) + 1
                    if wm.is_causal_participant:
                        causal_pos.add(p)
                    else:
                        noncausal_pos.add(p)
            else:
                partial_mentions.append(wm)
                partial_event_ids.add(wm.event_id)
                for p in valid_positions:
                    partial_ev_pos.add(p)
                    if wm.is_causal_participant:
                        partial_causal_pos.add(p)

        # Causal-precedence union for complete trigger positions.
        other_pos = all_ev_pos - causal_pos
        overlap_pos = {p for p, c in pos_mention_counts.items() if c > 1}
        cross_cat_pos = causal_pos & noncausal_pos

        # Sanity invariants.
        assert all_ev_pos.issubset(eligible_set)
        assert causal_pos.isdisjoint(other_pos)
        assert (causal_pos | other_pos) == all_ev_pos

        win_id = f"{tok_doc.doc.doc_id}__L{max_length}_O{overlap_pct:02d}_W{win_idx:03d}"
        windows.append(
            DocumentWindow(
                window_id=win_id,
                doc_id=tok_doc.doc.doc_id,
                split=tok_doc.doc.split,
                window_index=win_idx,
                max_length=max_length,
                overlap_fraction=overlap_fraction,
                doc_subword_span=(doc_s, doc_e),
                input_ids=win_input_ids,
                attention_mask=attention_mask,
                special_tokens_mask=special_tokens_mask,
                eligible_positions=sorted(eligible_set),
                all_event_positions=sorted(all_ev_pos),
                causal_event_positions=sorted(causal_pos),
                other_event_positions=sorted(other_pos),
                partial_event_positions=sorted(partial_ev_pos),
                partial_causal_positions=sorted(partial_causal_pos),
                overlap_event_positions=sorted(overlap_pos),
                cross_category_overlap_positions=sorted(cross_cat_pos),
                complete_mentions=complete_mentions,
                partial_mentions=partial_mentions,
                complete_event_ids=complete_event_ids,
                complete_causal_event_ids=complete_causal_event_ids,
                partial_event_ids=partial_event_ids,
            )
        )

    return windows


def build_corpus_windows(
    tok_docs: Sequence[TokenizedDocument],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 256,
    overlap_fraction: float = 0.0,
) -> Tuple[List[DocumentWindow], Dict[str, List[DocumentWindow]]]:
    """Build windows for all TokenizedDocuments, returning both flat list and per-doc map."""
    all_windows: List[DocumentWindow] = []
    by_doc: Dict[str, List[DocumentWindow]] = {}
    for td in tok_docs:
        doc_wins = build_document_windows(
            td,
            tokenizer=tokenizer,
            max_length=max_length,
            overlap_fraction=overlap_fraction,
        )
        all_windows.extend(doc_wins)
        by_doc[td.doc.doc_id] = doc_wins
    return all_windows, by_doc
