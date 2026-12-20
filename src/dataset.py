"""MAVEN-ERE dataset loading, provenance verification, leakage-safe splitting, and event parsing."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

CAUSAL_RELATION_TYPES: Tuple[str, str] = ("CAUSE", "PRECONDITION")


@dataclass(frozen=True)
class AnnotationIssue:
    """Represents a malformed, inconsistent, or unresolved annotation."""

    doc_id: str
    issue_type: str
    detail: str


@dataclass(frozen=True)
class CausalRelation:
    """Directed event-level causal relation (CAUSE or PRECONDITION)."""

    doc_id: str
    relation_type: str
    source_event_id: str
    target_event_id: str


@dataclass
class EventMention:
    """A single event trigger mention with document/sentence offsets and causal metadata."""

    doc_id: str
    event_id: str
    mention_id: str
    event_type: Optional[str]
    event_type_id: Optional[int]
    sent_id: int
    trigger_word: str
    word_offset: Tuple[int, int]  # Sentence-local half-open [start, end)
    doc_word_offset: Tuple[int, int]  # Document-level half-open [start, end)
    is_causal_participant: bool = False
    causal_role: str = "neither"  # "source", "target", "both", "neither"
    participates_in_cause: bool = False
    participates_in_precondition: bool = False

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "event_id": self.event_id,
            "mention_id": self.mention_id,
            "event_type": self.event_type,
            "event_type_id": self.event_type_id,
            "sent_id": self.sent_id,
            "trigger_word": self.trigger_word,
            "word_offset": list(self.word_offset),
            "doc_word_offset": list(self.doc_word_offset),
            "is_causal_participant": self.is_causal_participant,
            "causal_role": self.causal_role,
            "participates_in_cause": self.participates_in_cause,
            "participates_in_precondition": self.participates_in_precondition,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "EventMention":
        return cls(
            doc_id=data["doc_id"],
            event_id=data["event_id"],
            mention_id=data["mention_id"],
            event_type=data.get("event_type"),
            event_type_id=data.get("event_type_id"),
            sent_id=int(data["sent_id"]),
            trigger_word=data["trigger_word"],
            word_offset=(int(data["word_offset"][0]), int(data["word_offset"][1])),
            doc_word_offset=(int(data["doc_word_offset"][0]), int(data["doc_word_offset"][1])),
            is_causal_participant=bool(data["is_causal_participant"]),
            causal_role=str(data["causal_role"]),
            participates_in_cause=bool(data.get("participates_in_cause", False)),
            participates_in_precondition=bool(data.get("participates_in_precondition", False)),
        )


@dataclass
class Event:
    """An event coreference chain containing one or more EventMentions."""

    doc_id: str
    event_id: str
    event_type: Optional[str]
    event_type_id: Optional[int]
    mentions: List[EventMention] = field(default_factory=list)
    is_causal_participant: bool = False
    causal_role: str = "neither"
    participates_in_cause: bool = False
    participates_in_precondition: bool = False

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "event_type_id": self.event_type_id,
            "mention_ids": [m.mention_id for m in self.mentions],
            "is_causal_participant": self.is_causal_participant,
            "causal_role": self.causal_role,
            "participates_in_cause": self.participates_in_cause,
            "participates_in_precondition": self.participates_in_precondition,
        }


@dataclass
class ParsedDocument:
    """Parsed and validated MAVEN-ERE document with event/mention/relation structures."""

    doc_id: str
    title: str
    split: str
    sentences_tokens: List[List[str]]
    sentences_text: List[str]
    flat_words: List[str]
    sentence_word_offsets: List[Tuple[int, int]]
    events: Dict[str, Event]
    mentions: List[EventMention]
    causal_relations: List[CausalRelation]
    issues: List[AnnotationIssue] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "split": self.split,
            "sentences_tokens": self.sentences_tokens,
            "sentences_text": self.sentences_text,
            "sentence_word_offsets": [list(x) for x in self.sentence_word_offsets],
            "events": [e.to_dict() for e in self.events.values()],
            "mentions": [m.to_dict() for m in self.mentions],
            "causal_relations": [asdict(r) for r in self.causal_relations],
            "issues": [asdict(i) for i in self.issues],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "ParsedDocument":
        sentences_tokens = data["sentences_tokens"]
        flat_words = [tok for sent in sentences_tokens for tok in sent]
        sentence_word_offsets = [(int(a), int(b)) for a, b in data["sentence_word_offsets"]]
        mentions = [EventMention.from_dict(m) for m in data["mentions"]]
        mentions_by_id = {m.mention_id: m for m in mentions}
        events: Dict[str, Event] = {}
        for ed in data["events"]:
            ev = Event(
                doc_id=ed["doc_id"],
                event_id=ed["event_id"],
                event_type=ed.get("event_type"),
                event_type_id=ed.get("event_type_id"),
                mentions=[mentions_by_id[mid] for mid in ed["mention_ids"] if mid in mentions_by_id],
                is_causal_participant=bool(ed["is_causal_participant"]),
                causal_role=str(ed["causal_role"]),
                participates_in_cause=bool(ed.get("participates_in_cause", False)),
                participates_in_precondition=bool(ed.get("participates_in_precondition", False)),
            )
            events[ev.event_id] = ev
        causal_relations = [CausalRelation(**r) for r in data["causal_relations"]]
        issues = [AnnotationIssue(**i) for i in data.get("issues", [])]
        return cls(
            doc_id=data["doc_id"],
            title=data.get("title", ""),
            split=data.get("split", "unknown"),
            sentences_tokens=sentences_tokens,
            sentences_text=data.get("sentences_text", []),
            flat_words=flat_words,
            sentence_word_offsets=sentence_word_offsets,
            events=events,
            mentions=mentions,
            causal_relations=causal_relations,
            issues=issues,
        )


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_raw_jsonl(path: Path) -> List[Dict]:
    """Load a MAVEN-ERE JSONL file into a list of raw document dictionaries."""
    docs: List[Dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                docs.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_num}: {exc}") from exc
    return docs


def _resolve_causal_role(is_source: bool, is_target: bool) -> str:
    if is_source and is_target:
        return "both"
    if is_source:
        return "source"
    if is_target:
        return "target"
    return "neither"


def parse_document(
    raw_doc: Dict,
    split: str = "unknown",
    causal_relation_types: Sequence[str] = CAUSAL_RELATION_TYPES,
) -> ParsedDocument:
    """Parse one raw MAVEN-ERE annotated document into a validated ParsedDocument.

    - Maps sentence-local word offsets to document-level word offsets.
    - Propagates event-level CAUSE/PRECONDITION participation and directional role
      metadata to all coreferential mentions of each event.
    - Reports invalid, unresolved, duplicate, or inconsistent annotations in
      ``ParsedDocument.issues`` rather than silently discarding them.
    """
    doc_id = str(raw_doc["id"])
    title = str(raw_doc.get("title", ""))
    sentences_tokens: List[List[str]] = raw_doc.get("tokens", [])
    sentences_text: List[str] = raw_doc.get("sentences", [])
    issues: List[AnnotationIssue] = []

    if sentences_text and len(sentences_text) != len(sentences_tokens):
        issues.append(
            AnnotationIssue(
                doc_id=doc_id,
                issue_type="sentence_count_mismatch",
                detail=f"len(sentences)={len(sentences_text)} != len(tokens)={len(sentences_tokens)}",
            )
        )

    flat_words: List[str] = []
    sentence_word_offsets: List[Tuple[int, int]] = []
    cursor = 0
    for sent_id, sent_tokens in enumerate(sentences_tokens):
        if len(sent_tokens) == 0:
            issues.append(
                AnnotationIssue(
                    doc_id=doc_id,
                    issue_type="empty_sentence",
                    detail=f"sent_id={sent_id} has 0 tokens",
                )
            )
        for tok_idx, tok in enumerate(sent_tokens):
            if not isinstance(tok, str) or tok == "" or tok.isspace():
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="empty_or_whitespace_token",
                        detail=f"sent_id={sent_id}, tok_idx={tok_idx}, value={tok!r}",
                    )
                )
        start = cursor
        flat_words.extend(sent_tokens)
        cursor += len(sent_tokens)
        sentence_word_offsets.append((start, cursor))

    if "events" not in raw_doc:
        raise ValueError(
            f"Document {doc_id!r} lacks 'events' field (appears to be unlabeled test data)."
        )

    # First pass: parse events and mentions, validate offsets and trigger strings.
    events: Dict[str, Event] = {}
    all_mentions: List[EventMention] = []
    seen_mention_ids: Set[str] = set()

    for raw_event in raw_doc.get("events", []):
        event_id = str(raw_event["id"])
        if event_id in events:
            issues.append(
                AnnotationIssue(
                    doc_id=doc_id,
                    issue_type="duplicate_event_id",
                    detail=f"event_id={event_id} appears multiple times",
                )
            )
            continue

        ev = Event(
            doc_id=doc_id,
            event_id=event_id,
            event_type=raw_event.get("type"),
            event_type_id=raw_event.get("type_id"),
        )
        raw_mentions = raw_event.get("mention", [])
        if not raw_mentions:
            issues.append(
                AnnotationIssue(
                    doc_id=doc_id,
                    issue_type="event_without_mentions",
                    detail=f"event_id={event_id} has 0 mentions",
                )
            )

        for raw_m in raw_mentions:
            mention_id = str(raw_m["id"])
            if mention_id in seen_mention_ids:
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="duplicate_mention_id",
                        detail=f"mention_id={mention_id} duplicated in event_id={event_id}",
                    )
                )
            seen_mention_ids.add(mention_id)

            sent_id = raw_m.get("sent_id")
            offset = raw_m.get("offset")
            trigger_word = str(raw_m.get("trigger_word", ""))

            if (
                not isinstance(sent_id, int)
                or sent_id < 0
                or sent_id >= len(sentences_tokens)
            ):
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="invalid_sent_id",
                        detail=f"mention_id={mention_id}, sent_id={sent_id}, num_sents={len(sentences_tokens)}",
                    )
                )
                continue

            if (
                not isinstance(offset, (list, tuple))
                or len(offset) != 2
                or not all(isinstance(x, int) for x in offset)
            ):
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="malformed_offset",
                        detail=f"mention_id={mention_id}, offset={offset!r}",
                    )
                )
                continue

            w_start, w_end = offset[0], offset[1]
            sent_len = len(sentences_tokens[sent_id])
            if not (0 <= w_start < w_end <= sent_len):
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="out_of_bounds_offset",
                        detail=(
                            f"mention_id={mention_id}, sent_id={sent_id}, "
                            f"offset=[{w_start}, {w_end}), sent_len={sent_len}"
                        ),
                    )
                )
                continue

            observed_trigger = " ".join(sentences_tokens[sent_id][w_start:w_end])
            if observed_trigger != trigger_word:
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="trigger_text_mismatch",
                        detail=(
                            f"mention_id={mention_id}: annotated={trigger_word!r} "
                            f"!= tokens={observed_trigger!r}"
                        ),
                    )
                )

            sent_doc_start = sentence_word_offsets[sent_id][0]
            doc_offset = (sent_doc_start + w_start, sent_doc_start + w_end)

            mention = EventMention(
                doc_id=doc_id,
                event_id=event_id,
                mention_id=mention_id,
                event_type=ev.event_type,
                event_type_id=ev.event_type_id,
                sent_id=sent_id,
                trigger_word=trigger_word,
                word_offset=(w_start, w_end),
                doc_word_offset=doc_offset,
            )
            ev.mentions.append(mention)
            all_mentions.append(mention)

        events[event_id] = ev

    # Second pass: parse causal relations and validate endpoints.
    raw_causal = raw_doc.get("causal_relations", {})
    allowed_types = set(causal_relation_types)
    for rel_type in raw_causal:
        if rel_type not in allowed_types:
            issues.append(
                AnnotationIssue(
                    doc_id=doc_id,
                    issue_type="unexpected_causal_relation_type",
                    detail=f"relation_type={rel_type!r} not in {sorted(allowed_types)}",
                )
            )

    causal_relations: List[CausalRelation] = []
    seen_rel_tuples: Set[Tuple[str, str, str]] = set()
    source_events: Set[str] = set()
    target_events: Set[str] = set()
    cause_events: Set[str] = set()
    precond_events: Set[str] = set()

    for rel_type in causal_relation_types:
        pairs = raw_causal.get(rel_type, [])
        for pair in pairs:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="malformed_relation_pair",
                        detail=f"relation_type={rel_type}, pair={pair!r}",
                    )
                )
                continue
            src_id, tgt_id = str(pair[0]), str(pair[1])
            missing = [eid for eid in (src_id, tgt_id) if eid not in events]
            if missing:
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="unresolved_relation_endpoint",
                        detail=f"relation_type={rel_type}, pair=({src_id}, {tgt_id}), missing={missing}",
                    )
                )
                continue
            if src_id == tgt_id:
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="self_loop_causal_relation",
                        detail=f"relation_type={rel_type}, event_id={src_id}",
                    )
                )
            rel_key = (rel_type, src_id, tgt_id)
            if rel_key in seen_rel_tuples:
                issues.append(
                    AnnotationIssue(
                        doc_id=doc_id,
                        issue_type="duplicate_causal_relation",
                        detail=f"duplicate {rel_key}",
                    )
                )
                continue
            seen_rel_tuples.add(rel_key)
            causal_relations.append(
                CausalRelation(
                    doc_id=doc_id,
                    relation_type=rel_type,
                    source_event_id=src_id,
                    target_event_id=tgt_id,
                )
            )
            source_events.add(src_id)
            target_events.add(tgt_id)
            if rel_type == "CAUSE":
                cause_events.add(src_id)
                cause_events.add(tgt_id)
            elif rel_type == "PRECONDITION":
                precond_events.add(src_id)
                precond_events.add(tgt_id)

    # Third pass: propagate event-level causal participation and role metadata to mentions.
    for eid, ev in events.items():
        is_src = eid in source_events
        is_tgt = eid in target_events
        is_causal = is_src or is_tgt
        role = _resolve_causal_role(is_src, is_tgt)
        in_cause = eid in cause_events
        in_precond = eid in precond_events

        ev.is_causal_participant = is_causal
        ev.causal_role = role
        ev.participates_in_cause = in_cause
        ev.participates_in_precondition = in_precond
        for m in ev.mentions:
            m.is_causal_participant = is_causal
            m.causal_role = role
            m.participates_in_cause = in_cause
            m.participates_in_precondition = in_precond

    # Deterministic ordering of mentions by document position.
    all_mentions.sort(
        key=lambda m: (m.sent_id, m.word_offset[0], m.word_offset[1], m.mention_id)
    )
    for ev in events.values():
        ev.mentions.sort(
            key=lambda m: (m.sent_id, m.word_offset[0], m.word_offset[1], m.mention_id)
        )

    # Sort relations deterministically.
    causal_relations.sort(
        key=lambda r: (r.relation_type, r.source_event_id, r.target_event_id)
    )

    return ParsedDocument(
        doc_id=doc_id,
        title=title,
        split=split,
        sentences_tokens=sentences_tokens,
        sentences_text=sentences_text,
        flat_words=flat_words,
        sentence_word_offsets=sentence_word_offsets,
        events=events,
        mentions=all_mentions,
        causal_relations=causal_relations,
        issues=issues,
    )


def create_deterministic_splits(
    official_train_doc_ids: Sequence[str],
    official_valid_doc_ids: Sequence[str],
    train_fraction: float = 0.90,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Create deterministic, leakage-safe document splits.

    - Official train doc IDs are sorted, shuffled deterministically with ``seed``,
      and partitioned into ``train`` (~90%) and ``internal_dev`` (~10%).
    - Official valid doc IDs are preserved as ``held_out_eval``.
    - Asserts strict pairwise disjointness and no duplicate doc IDs.
    """
    if not (0.0 < train_fraction < 1.0):
        raise ValueError(f"train_fraction must be in (0, 1), got {train_fraction}")

    train_unique = sorted(set(official_train_doc_ids))
    valid_unique = sorted(set(official_valid_doc_ids))
    if len(train_unique) != len(official_train_doc_ids):
        raise ValueError("Duplicate document IDs found in official train split.")
    if len(valid_unique) != len(official_valid_doc_ids):
        raise ValueError("Duplicate document IDs found in official valid split.")

    overlap = set(train_unique) & set(valid_unique)
    if overlap:
        raise ValueError(
            f"Official train and valid splits share {len(overlap)} doc IDs: {sorted(overlap)[:5]}"
        )

    rng = random.Random(seed)
    shuffled = list(train_unique)
    rng.shuffle(shuffled)

    n_train = int(round(len(shuffled) * train_fraction))
    n_train = max(1, min(len(shuffled) - 1, n_train))

    splits = {
        "train": sorted(shuffled[:n_train]),
        "internal_dev": sorted(shuffled[n_train:]),
        "held_out_eval": valid_unique,
    }
    assert_splits_disjoint(splits)
    return splits


def assert_splits_disjoint(splits: Dict[str, Sequence[str]]) -> None:
    """Assert that document IDs across all splits are unique and pairwise disjoint."""
    names = list(splits.keys())
    sets: Dict[str, Set[str]] = {}
    for name in names:
        ids = list(splits[name])
        id_set = set(ids)
        if len(id_set) != len(ids):
            raise AssertionError(f"Split {name!r} contains duplicate doc IDs.")
        sets[name] = id_set
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = sets[names[i]] & sets[names[j]]
            if inter:
                raise AssertionError(
                    f"Splits {names[i]!r} and {names[j]!r} overlap on {len(inter)} doc IDs."
                )


def save_split_manifests(
    splits: Dict[str, List[str]],
    splits_dir: Path,
    seed: int,
    train_fraction: float,
) -> Path:
    """Persist split manifests as both JSON and per-split plain-text ID files."""
    assert_splits_disjoint(splits)
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split_name, doc_ids in splits.items():
        (splits_dir / f"{split_name}_ids.txt").write_text(
            "\n".join(doc_ids) + "\n", encoding="utf-8"
        )
    manifest = {
        "seed": seed,
        "train_fraction": train_fraction,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": splits,
    }
    manifest_path = splits_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def load_split_manifests(splits_dir: Path) -> Dict[str, List[str]]:
    """Load split manifests from ``split_manifest.json`` and verify disjointness."""
    manifest_path = splits_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    splits = manifest["splits"]
    assert_splits_disjoint(splits)
    return splits


def save_parsed_documents(docs: Iterable[ParsedDocument], path: Path) -> None:
    """Write parsed documents to JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")


def load_parsed_documents(path: Path) -> List[ParsedDocument]:
    """Load parsed documents from JSONL."""
    docs: List[ParsedDocument] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                docs.append(ParsedDocument.from_dict(json.loads(stripped)))
    return docs
