"""DistilRoBERTa-base fast tokenization and word-to-subword trigger alignment."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from src.dataset import AnnotationIssue, EventMention, ParsedDocument

DEFAULT_MODEL_NAME = "distilroberta-base"


@dataclass
class AlignedMention:
    """An EventMention aligned to document-level model subword positions."""

    mention: EventMention
    subword_span: Tuple[int, int]  # Document-level half-open [start, end)
    subword_tokens: List[str]
    decoded_text: str

    @property
    def num_words(self) -> int:
        return self.mention.doc_word_offset[1] - self.mention.doc_word_offset[0]

    @property
    def num_subwords(self) -> int:
        return self.subword_span[1] - self.subword_span[0]


@dataclass
class TokenizedDocument:
    """A ParsedDocument tokenized with DistilRoBERTa-base and aligned to subwords."""

    doc: ParsedDocument
    model_name: str
    input_ids: List[int]  # Document-level subwords WITHOUT special tokens
    tokens: List[str]
    word_ids: List[Optional[int]]
    word_to_subword_span: List[Optional[Tuple[int, int]]]
    aligned_mentions: List[AlignedMention]
    alignment_issues: List[AnnotationIssue] = field(default_factory=list)
    # Deduplicated document-level subword index sets (causal-precedence union)
    all_event_subwords: Set[int] = field(default_factory=set)
    causal_event_subwords: Set[int] = field(default_factory=set)
    other_event_subwords: Set[int] = field(default_factory=set)
    overlap_subwords: Set[int] = field(default_factory=set)
    cross_category_overlap_subwords: Set[int] = field(default_factory=set)
    overlapping_mention_pairs: int = 0


def load_distilroberta_tokenizer(
    model_name: str = DEFAULT_MODEL_NAME,
    add_prefix_space: bool = True,
) -> PreTrainedTokenizerBase:
    """Load and verify the fast DistilRoBERTa tokenizer for pre-tokenized input.

    RoBERTa / DistilRoBERTa uses byte-level BPE where ``is_split_into_words=True``
    requires ``add_prefix_space=True`` so every pre-tokenized word is handled
    consistently with a leading space marker (``Ġ``).
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        add_prefix_space=add_prefix_space,
    )
    if not tokenizer.is_fast:
        raise RuntimeError(
            f"Expected fast tokenizer for {model_name!r}, got {type(tokenizer).__name__}"
        )
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise RuntimeError(f"Tokenizer {model_name!r} missing CLS/SEP token IDs.")
    return tokenizer


def get_tokenizer_metadata(tokenizer: PreTrainedTokenizerBase, model_name: str) -> Dict:
    """Return a JSON-serializable summary of tokenizer configuration."""
    return {
        "model_name": model_name,
        "tokenizer_class": type(tokenizer).__name__,
        "is_fast": bool(tokenizer.is_fast),
        "vocab_size": int(tokenizer.vocab_size),
        "model_max_length": int(tokenizer.model_max_length),
        "add_prefix_space": bool(getattr(tokenizer, "add_prefix_space", True)),
        "cls_token": tokenizer.cls_token,
        "cls_token_id": int(tokenizer.cls_token_id),
        "sep_token": tokenizer.sep_token,
        "sep_token_id": int(tokenizer.sep_token_id),
        "pad_token": tokenizer.pad_token,
        "pad_token_id": int(tokenizer.pad_token_id),
        "mask_token": tokenizer.mask_token,
        "mask_token_id": int(tokenizer.mask_token_id),
        "all_special_ids": [int(x) for x in tokenizer.all_special_ids],
    }


def align_document(
    doc: ParsedDocument,
    tokenizer: PreTrainedTokenizerBase,
    model_name: str = DEFAULT_MODEL_NAME,
) -> TokenizedDocument:
    """Tokenize a ParsedDocument and map every word-level mention to subword indices.

    Mapping chain:
      sentence-level word offset -> document-level word offset -> document subword span.
    Uses ``encoding.word_ids()`` rather than string matching.
    """
    alignment_issues: List[AnnotationIssue] = []

    # Temporarily silence HuggingFace's >512 warning because full documents are
    # tokenized prior to deterministic window slicing.
    hf_logger = logging.getLogger("transformers.tokenization_utils_base")
    prev_level = hf_logger.level
    hf_logger.setLevel(logging.ERROR)
    try:
        if doc.flat_words:
            encoding = tokenizer(
                doc.flat_words,
                is_split_into_words=True,
                add_special_tokens=False,
                truncation=False,
            )
            input_ids: List[int] = list(encoding["input_ids"])
            word_ids: List[Optional[int]] = list(encoding.word_ids())
        else:
            input_ids = []
            word_ids = []
    finally:
        hf_logger.setLevel(prev_level)

    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    # Build word_index -> [subword_start, subword_end) map from word_ids.
    num_words = len(doc.flat_words)
    word_subword_indices: List[List[int]] = [[] for _ in range(num_words)]
    for sub_idx, wid in enumerate(word_ids):
        if wid is None:
            alignment_issues.append(
                AnnotationIssue(
                    doc_id=doc.doc_id,
                    issue_type="unexpected_none_word_id",
                    detail=f"subword_idx={sub_idx} ({tokens[sub_idx]!r}) has word_id=None",
                )
            )
            continue
        if 0 <= wid < num_words:
            word_subword_indices[wid].append(sub_idx)
        else:
            alignment_issues.append(
                AnnotationIssue(
                    doc_id=doc.doc_id,
                    issue_type="word_id_out_of_range",
                    detail=f"subword_idx={sub_idx} has word_id={wid}, num_words={num_words}",
                )
            )

    word_to_subword_span: List[Optional[Tuple[int, int]]] = []
    for wid, idxs in enumerate(word_subword_indices):
        if not idxs:
            word_to_subword_span.append(None)
            alignment_issues.append(
                AnnotationIssue(
                    doc_id=doc.doc_id,
                    issue_type="zero_subword_word",
                    detail=f"doc_word_idx={wid} ({doc.flat_words[wid]!r}) produced 0 subwords",
                )
            )
        else:
            span = (idxs[0], idxs[-1] + 1)
            if len(idxs) != span[1] - span[0]:
                alignment_issues.append(
                    AnnotationIssue(
                        doc_id=doc.doc_id,
                        issue_type="non_contiguous_word_subwords",
                        detail=f"doc_word_idx={wid} indices={idxs}",
                    )
                )
            word_to_subword_span.append(span)

    aligned_mentions: List[AlignedMention] = []
    token_mention_counts: Dict[int, int] = {}
    causal_subwords: Set[int] = set()
    noncausal_subwords: Set[int] = set()
    all_event_subwords: Set[int] = set()

    for mention in doc.mentions:
        dw_start, dw_end = mention.doc_word_offset
        if not (0 <= dw_start < dw_end <= num_words):
            alignment_issues.append(
                AnnotationIssue(
                    doc_id=doc.doc_id,
                    issue_type="invalid_doc_word_offset",
                    detail=f"mention_id={mention.mention_id}, doc_word_offset={(dw_start, dw_end)}",
                )
            )
            continue

        span_subwords: List[int] = []
        missing_words: List[int] = []
        for wid in range(dw_start, dw_end):
            w_span = word_to_subword_span[wid]
            if w_span is None:
                missing_words.append(wid)
            else:
                span_subwords.extend(range(w_span[0], w_span[1]))

        if missing_words or not span_subwords:
            alignment_issues.append(
                AnnotationIssue(
                    doc_id=doc.doc_id,
                    issue_type="mention_missing_subwords",
                    detail=(
                        f"mention_id={mention.mention_id}, missing_doc_words={missing_words}, "
                        f"trigger={mention.trigger_word!r}"
                    ),
                )
            )
            if not span_subwords:
                continue

        sub_start, sub_end = min(span_subwords), max(span_subwords) + 1
        if len(span_subwords) != sub_end - sub_start:
            alignment_issues.append(
                AnnotationIssue(
                    doc_id=doc.doc_id,
                    issue_type="non_contiguous_mention_subwords",
                    detail=f"mention_id={mention.mention_id}, indices={span_subwords}",
                )
            )

        sub_toks = tokens[sub_start:sub_end]
        decoded = tokenizer.decode(
            input_ids[sub_start:sub_end],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        ).strip()

        aligned_mentions.append(
            AlignedMention(
                mention=mention,
                subword_span=(sub_start, sub_end),
                subword_tokens=sub_toks,
                decoded_text=decoded,
            )
        )

        for pos in range(sub_start, sub_end):
            token_mention_counts[pos] = token_mention_counts.get(pos, 0) + 1
            all_event_subwords.add(pos)
            if mention.is_causal_participant:
                causal_subwords.add(pos)
            else:
                noncausal_subwords.add(pos)

    # Count overlapping mention pairs at the subword level.
    overlapping_pairs = 0
    for i in range(len(aligned_mentions)):
        s1, e1 = aligned_mentions[i].subword_span
        for j in range(i + 1, len(aligned_mentions)):
            s2, e2 = aligned_mentions[j].subword_span
            if max(s1, s2) < min(e1, e2):
                overlapping_pairs += 1

    # Explicit categorization rule for shared positions: causal-precedence union.
    # If a subword belongs to both a causal mention and a non-causal mention,
    # it is categorized under causal_event_subwords and excluded from other_event_subwords.
    other_event_subwords = all_event_subwords - causal_subwords
    overlap_subwords = {pos for pos, cnt in token_mention_counts.items() if cnt > 1}
    cross_category_overlap_subwords = causal_subwords & noncausal_subwords

    return TokenizedDocument(
        doc=doc,
        model_name=model_name,
        input_ids=input_ids,
        tokens=tokens,
        word_ids=word_ids,
        word_to_subword_span=word_to_subword_span,
        aligned_mentions=aligned_mentions,
        alignment_issues=alignment_issues,
        all_event_subwords=all_event_subwords,
        causal_event_subwords=causal_subwords,
        other_event_subwords=other_event_subwords,
        overlap_subwords=overlap_subwords,
        cross_category_overlap_subwords=cross_category_overlap_subwords,
        overlapping_mention_pairs=overlapping_pairs,
    )


def align_documents(
    docs: Sequence[ParsedDocument],
    tokenizer: PreTrainedTokenizerBase,
    model_name: str = DEFAULT_MODEL_NAME,
) -> List[TokenizedDocument]:
    """Align a sequence of ParsedDocuments to subwords."""
    return [align_document(d, tokenizer, model_name=model_name) for d in docs]
