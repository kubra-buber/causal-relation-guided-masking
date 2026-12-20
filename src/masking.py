"""Controlled MLM target selection (M1-M4), event-level shuffling, and RoBERTa corruption.

Design principles:
- Target selection is cleanly decoupled from MLM input corruption (80/10/10).
- For M2, M3, and M4, a common feasible complete-trigger event quota E <= R is computed
  strictly from generic event-span availability (independent of causal labels).
- Exact dynamic programming with uniform backward sampling guarantees that M2, M3, and M4
  select EXACTLY E unique complete-trigger subword tokens on every window, with exact
  priority maximization for M3/M4 and order-invariant uniform tie-breaking.
- All RNGs are deterministically seeded via BLAKE2b from explicit identifiers (base_seed,
  namespace, doc_id/window_id, exposure_id) rather than global Python hash() or batch order.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.dataset import ParsedDocument
from src.windowing import DocumentWindow, WindowMention, round_half_up

MAIN_METHODS: Tuple[str, ...] = ("M1", "M2", "M3", "M4")
DIAGNOSTIC_METHODS: Tuple[str, ...] = ("M2_UNCAPPED_DIAG", "M3_UNCAPPED_DIAG")
ALL_SUPPORTED_METHODS: Tuple[str, ...] = MAIN_METHODS + DIAGNOSTIC_METHODS


def derive_seed(*parts: object) -> int:
    """Derive a deterministic 64-bit integer seed independent of PYTHONHASHSEED."""
    hasher = hashlib.blake2b(digest_size=8)
    for part in parts:
        encoded = str(part).encode("utf-8")
        hasher.update(len(encoded).to_bytes(4, "little"))
        hasher.update(encoded)
    return int.from_bytes(hasher.digest(), "little")


@dataclass(frozen=True)
class MentionSpec:
    """Lightweight normalized representation of a complete event mention inside a window."""

    mention_id: str
    event_id: str
    window_subword_span: Tuple[int, int]
    positions: Tuple[int, ...]
    is_true_causal: bool
    causal_role: str = "neither"
    event_type: Optional[str] = None
    trigger_word: str = ""


@dataclass(frozen=True)
class WindowMaskInput:
    """Minimal policy-facing window input accepted by both DocumentWindow and JSONL dicts."""

    window_id: str
    doc_id: str
    input_ids: List[int]
    attention_mask: List[int]
    special_tokens_mask: List[int]
    eligible_positions: Tuple[int, ...]
    all_event_positions: Tuple[int, ...]
    causal_event_positions: Tuple[int, ...]
    other_event_positions: Tuple[int, ...]
    partial_event_positions: Tuple[int, ...]
    complete_mentions: Tuple[MentionSpec, ...]

    @classmethod
    def from_document_window(cls, win: DocumentWindow) -> "WindowMaskInput":
        eligible_set = set(win.eligible_positions)
        specs: List[MentionSpec] = []
        for wm in win.complete_mentions:
            s, e = wm.window_subword_span
            pos = tuple(p for p in range(s, e) if p in eligible_set)
            if not pos:
                continue
            specs.append(
                MentionSpec(
                    mention_id=wm.mention_id,
                    event_id=wm.event_id,
                    window_subword_span=(s, e),
                    positions=pos,
                    is_true_causal=wm.is_causal_participant,
                    causal_role=wm.causal_role,
                    event_type=wm.event_type,
                    trigger_word=wm.trigger_word,
                )
            )
        return cls(
            window_id=win.window_id,
            doc_id=win.doc_id,
            input_ids=list(win.input_ids),
            attention_mask=list(win.attention_mask),
            special_tokens_mask=list(win.special_tokens_mask),
            eligible_positions=tuple(sorted(win.eligible_positions)),
            all_event_positions=tuple(sorted(win.all_event_positions)),
            causal_event_positions=tuple(sorted(win.causal_event_positions)),
            other_event_positions=tuple(sorted(win.other_event_positions)),
            partial_event_positions=tuple(sorted(win.partial_event_positions)),
            complete_mentions=tuple(specs),
        )

    @classmethod
    def from_compact_dict(cls, data: Dict) -> "WindowMaskInput":
        eligible = tuple(sorted(int(p) for p in data["eligible_positions"]))
        eligible_set = set(eligible)
        specs: List[MentionSpec] = []
        for m in data.get("complete_mentions", []):
            s, e = int(m["window_subword_span"][0]), int(m["window_subword_span"][1])
            pos = tuple(p for p in range(s, e) if p in eligible_set)
            if not pos:
                continue
            specs.append(
                MentionSpec(
                    mention_id=str(m["mention_id"]),
                    event_id=str(m["event_id"]),
                    window_subword_span=(s, e),
                    positions=pos,
                    is_true_causal=bool(m["is_causal_participant"]),
                    causal_role=str(m.get("causal_role", "neither")),
                    event_type=m.get("event_type"),
                    trigger_word=str(m.get("trigger_word", "")),
                )
            )
        return cls(
            window_id=str(data["window_id"]),
            doc_id=str(data["doc_id"]),
            input_ids=[int(x) for x in data["input_ids"]],
            attention_mask=[int(x) for x in data["attention_mask"]],
            special_tokens_mask=[int(x) for x in data["special_tokens_mask"]],
            eligible_positions=eligible,
            all_event_positions=tuple(sorted(int(p) for p in data.get("all_event_positions", []))),
            causal_event_positions=tuple(sorted(int(p) for p in data.get("causal_event_positions", []))),
            other_event_positions=tuple(sorted(int(p) for p in data.get("other_event_positions", []))),
            partial_event_positions=tuple(sorted(int(p) for p in data.get("partial_event_positions", []))),
            complete_mentions=tuple(specs),
        )


def normalize_window_input(window: WindowMaskInput | DocumentWindow | Dict) -> WindowMaskInput:
    """Normalize a DocumentWindow, compact dict, or WindowMaskInput."""
    if isinstance(window, WindowMaskInput):
        return window
    if isinstance(window, DocumentWindow):
        return WindowMaskInput.from_document_window(window)
    if isinstance(window, dict):
        return WindowMaskInput.from_compact_dict(window)
    raise TypeError(f"Unsupported window type: {type(window).__name__}")


def build_document_shuffled_causal_map(
    doc_events: Dict[str, Sequence[Tuple[str, bool]]],
    base_seed: int,
) -> Dict[str, Set[str]]:
    """Construct reproducible document-level event-level shuffled causal assignments for M4.

    - Preserves the exact count ``k`` of causal-participant events in each document.
    - All mentions of an event inherit the event's shuffled label, preserving coreference.
    - Independent of window_id and exposure_id, so a document keeps one consistent
      shuffled assignment across all its windows and epochs for a given experimental seed.
    - Does NOT force shuffled labels to differ from true labels (natural random overlap).
    """
    shuffled_map: Dict[str, Set[str]] = {}
    for doc_id in sorted(doc_events.keys()):
        # Sort by event_id so result is invariant to input dict/list ordering.
        ev_pairs = sorted(doc_events[doc_id], key=lambda x: x[0])
        event_ids = [eid for eid, _ in ev_pairs]
        k = sum(1 for _, is_c in ev_pairs if is_c)
        if k <= 0:
            shuffled_map[doc_id] = set()
        elif k >= len(event_ids):
            shuffled_map[doc_id] = set(event_ids)
        else:
            rng = random.Random(derive_seed(base_seed, "m4_doc_shuffle", doc_id))
            shuffled_map[doc_id] = set(rng.sample(event_ids, k))
    return shuffled_map


def build_shuffled_map_from_parsed_docs(
    parsed_docs: Sequence[ParsedDocument],
    base_seed: int,
) -> Dict[str, Set[str]]:
    """Build M4 document-level shuffled causal event map directly from ParsedDocuments."""
    doc_events = {
        doc.doc_id: [(ev.event_id, ev.is_causal_participant) for ev in doc.events.values()]
        for doc in parsed_docs
    }
    return build_document_shuffled_causal_map(doc_events, base_seed=base_seed)


def build_shuffled_map_from_windows(
    windows: Sequence[WindowMaskInput | DocumentWindow | Dict],
    base_seed: int,
) -> Dict[str, Set[str]]:
    """Fallback builder for M4 shuffled map when only windows (not full docs) are available."""
    doc_event_flags: Dict[str, Dict[str, bool]] = {}
    for raw_w in windows:
        w = normalize_window_input(raw_w)
        emap = doc_event_flags.setdefault(w.doc_id, {})
        for m in w.complete_mentions:
            emap[m.event_id] = emap.get(m.event_id, False) or m.is_true_causal
    doc_events = {
        doc_id: list(emap.items()) for doc_id, emap in doc_event_flags.items()
    }
    return build_document_shuffled_causal_map(doc_events, base_seed=base_seed)


@dataclass(frozen=True)
class _ComponentOption:
    delta_total: int
    delta_priority: int
    mention_indices: Tuple[int, ...]
    positions: Tuple[int, ...]


def _build_mention_components(
    mentions: Sequence[MentionSpec],
    priority_flags: Sequence[bool],
    max_exact_component_size: int = 12,
) -> List[List[_ComponentOption]]:
    """Group complete mentions into overlapping connected components and enumerate choices.

    When a priority mention overlaps a non-priority mention inside a component and both
    are selected, shared positions count once toward delta_total and once toward
    delta_priority (causal-precedence union).
    """
    n = len(mentions)
    if n == 0:
        return []

    pos_sets = [set(m.positions) for m in mentions]

    # Build adjacency graph among overlapping mentions
    visited = [False] * n
    components_idx: List[List[int]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp: List[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            p_cur = pos_sets[cur]
            for j in range(n):
                if not visited[j] and (p_cur & pos_sets[j]):
                    visited[j] = True
                    stack.append(j)
        comp.sort()
        components_idx.append(comp)

    all_comp_options: List[List[_ComponentOption]] = []
    for comp in components_idx:
        if len(comp) == 1:
            idx = comp[0]
            pos_t = mentions[idx].positions
            dt = len(pos_t)
            dp = dt if priority_flags[idx] else 0
            all_comp_options.append(
                [
                    _ComponentOption(0, 0, (), ()),
                    _ComponentOption(dt, dp, (idx,), pos_t),
                ]
            )
        elif len(comp) <= max_exact_component_size:
            options: List[_ComponentOption] = [_ComponentOption(0, 0, (), ())]
            m_len = len(comp)
            for mask in range(1, 1 << m_len):
                sel_indices: List[int] = []
                union_all: Set[int] = set()
                union_prio: Set[int] = set()
                for bit in range(m_len):
                    if mask & (1 << bit):
                        midx = comp[bit]
                        sel_indices.append(midx)
                        union_all.update(pos_sets[midx])
                        if priority_flags[midx]:
                            union_prio.update(pos_sets[midx])
                options.append(
                    _ComponentOption(
                        delta_total=len(union_all),
                        delta_priority=len(union_prio),
                        mention_indices=tuple(sel_indices),
                        positions=tuple(sorted(union_all)),
                    )
                )
            all_comp_options.append(options)
        else:
            # Deterministic safe fallback for artificially huge overlapping clusters
            options = [_ComponentOption(0, 0, (), ())]
            ordered = sorted(
                comp,
                key=lambda idx: (not priority_flags[idx], -len(pos_sets[idx]), idx),
            )
            union_all: Set[int] = set()
            union_prio: Set[int] = set()
            sel_indices = []
            for midx in ordered:
                sel_indices.append(midx)
                union_all.update(pos_sets[midx])
                if priority_flags[midx]:
                    union_prio.update(pos_sets[midx])
                options.append(
                    _ComponentOption(
                        delta_total=len(union_all),
                        delta_priority=len(union_prio),
                        mention_indices=tuple(sel_indices),
                        positions=tuple(sorted(union_all)),
                    )
                )
            all_comp_options.append(options)

    return all_comp_options


def compute_common_event_quota(
    window: WindowMaskInput | DocumentWindow | Dict,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
) -> Tuple[int, int, int]:
    """Compute ``(B, R, E)`` strictly from annotation-independent quantities and generic spans.

    - ``B = min(N, round_half_up(mlm_rate * N))``: total MLM prediction targets.
    - ``R = min(B, round_half_up(event_budget_cap * B))``: nominal event-token cap.
    - ``E``: largest feasible number of unique complete-trigger subword positions ``<= R``,
      independent of true or shuffled causal participation labels.
    """
    w = normalize_window_input(window)
    N = len(w.eligible_positions)
    B = min(N, round_half_up(mlm_rate * N))
    R = min(B, round_half_up(event_budget_cap * B))
    if R <= 0 or not w.complete_mentions:
        return B, R, 0

    # Priority flags intentionally all False so E depends ONLY on generic event spans.
    components = _build_mention_components(
        w.complete_mentions, priority_flags=[False] * len(w.complete_mentions)
    )
    reachable = [False] * (R + 1)
    reachable[0] = True
    for comp_opts in components:
        dts = sorted({opt.delta_total for opt in comp_opts if opt.delta_total <= R})
        new_reach = [False] * (R + 1)
        for t in range(R + 1):
            if not reachable[t]:
                continue
            for dt in dts:
                if t + dt <= R:
                    new_reach[t + dt] = True
        reachable = new_reach
        if reachable[R]:
            return B, R, R

    E = 0
    for t in range(R, -1, -1):
        if reachable[t]:
            E = t
            break
    return B, R, E


def _select_spans_exact_dp(
    components: Sequence[Sequence[_ComponentOption]],
    target_E: int,
    maximize_priority: bool,
    rng: random.Random,
) -> Tuple[List[int], Set[int], int]:
    """Exact DP counting + uniform backward sampling for exact event quota ``target_E``.

    - If ``maximize_priority=False`` (M2): samples uniformly over ALL complete-span subsets
      achieving exact unique token count ``target_E``.
    - If ``maximize_priority=True`` (M3/M4): maximizes priority-trigger token count subject
      to exact unique token count ``target_E``, breaking ties uniformly at random.
    """
    if target_E <= 0 or not components:
        return [], set(), 0

    k = len(components)
    if not maximize_priority:
        # ways[i][t] = number of choices over components[:i] with exact total token count t
        ways: List[List[int]] = [[0] * (target_E + 1) for _ in range(k + 1)]
        ways[0][0] = 1
        for i in range(1, k + 1):
            prev = ways[i - 1]
            cur = ways[i]
            opts = components[i - 1]
            for opt in opts:
                dt = opt.delta_total
                if dt > target_E:
                    continue
                for t in range(dt, target_E + 1):
                    w_prev = prev[t - dt]
                    if w_prev:
                        cur[t] += w_prev

        if ways[k][target_E] <= 0:
            raise RuntimeError(f"Quota target_E={target_E} unexpectedly unreachable in M2 DP.")

        # Uniform backward sampling
        sel_mention_indices: List[int] = []
        sel_positions: Set[int] = set()
        rem_t = target_E
        for i in range(k, 0, -1):
            prev = ways[i - 1]
            opts = components[i - 1]
            candidates: List[Tuple[_ComponentOption, int]] = []
            total_w = 0
            for opt in opts:
                dt = opt.delta_total
                if dt <= rem_t and prev[rem_t - dt] > 0:
                    w_cnt = prev[rem_t - dt]
                    candidates.append((opt, w_cnt))
                    total_w += w_cnt
            pick = rng.randrange(total_w)
            acc = 0
            chosen_opt = candidates[-1][0]
            for opt, w_cnt in candidates:
                acc += w_cnt
                if pick < acc:
                    chosen_opt = opt
                    break
            sel_mention_indices.extend(chosen_opt.mention_indices)
            sel_positions.update(chosen_opt.positions)
            rem_t -= chosen_opt.delta_total

        assert rem_t == 0 and len(sel_positions) == target_E
        return sorted(sel_mention_indices), sel_positions, 0

    # Priority-maximizing DP (M3 / M4)
    best_p: List[List[int]] = [[-1] * (target_E + 1) for _ in range(k + 1)]
    ways_p: List[List[int]] = [[0] * (target_E + 1) for _ in range(k + 1)]
    best_p[0][0] = 0
    ways_p[0][0] = 1

    for i in range(1, k + 1):
        prev_p = best_p[i - 1]
        prev_w = ways_p[i - 1]
        cur_p = best_p[i]
        cur_w = ways_p[i]
        opts = components[i - 1]
        for opt in opts:
            dt = opt.delta_total
            dp = opt.delta_priority
            if dt > target_E:
                continue
            for t in range(dt, target_E + 1):
                pp = prev_p[t - dt]
                if pp < 0:
                    continue
                cand_p = pp + dp
                if cand_p > cur_p[t]:
                    cur_p[t] = cand_p
                    cur_w[t] = prev_w[t - dt]
                elif cand_p == cur_p[t]:
                    cur_w[t] += prev_w[t - dt]

    max_prio = best_p[k][target_E]
    if max_prio < 0 or ways_p[k][target_E] <= 0:
        raise RuntimeError(f"Quota target_E={target_E} unexpectedly unreachable in M3/M4 DP.")

    # Uniform backward sampling among all subsets achieving (total == target_E, priority == max_prio)
    sel_mention_indices = []
    sel_positions = set()
    rem_t = target_E
    rem_p = max_prio
    for i in range(k, 0, -1):
        prev_p = best_p[i - 1]
        prev_w = ways_p[i - 1]
        opts = components[i - 1]
        candidates_p: List[Tuple[_ComponentOption, int]] = []
        total_w = 0
        for opt in opts:
            dt = opt.delta_total
            dp = opt.delta_priority
            if dt <= rem_t and prev_p[rem_t - dt] >= 0 and prev_p[rem_t - dt] + dp == rem_p:
                w_cnt = prev_w[rem_t - dt]
                candidates_p.append((opt, w_cnt))
                total_w += w_cnt
        pick = rng.randrange(total_w)
        acc = 0
        chosen_opt = candidates_p[-1][0]
        for opt, w_cnt in candidates_p:
            acc += w_cnt
            if pick < acc:
                chosen_opt = opt
                break
        sel_mention_indices.extend(chosen_opt.mention_indices)
        sel_positions.update(chosen_opt.positions)
        rem_t -= chosen_opt.delta_total
        rem_p -= chosen_opt.delta_priority

    assert rem_t == 0 and rem_p == 0 and len(sel_positions) == target_E
    return sorted(sel_mention_indices), sel_positions, max_prio


@dataclass
class MaskSelectionResult:
    """Detailed target selection result and diagnostic breakdown for one window."""

    window_id: str
    doc_id: str
    method: str
    num_eligible: int
    total_budget_B: int
    nominal_event_cap_R: int
    common_event_quota_E: int
    selected_positions: Tuple[int, ...]
    selected_event_positions: Tuple[int, ...]
    selected_non_event_positions: Tuple[int, ...]
    selected_partial_positions: Tuple[int, ...]
    selected_mention_ids: Tuple[str, ...]
    selected_event_ids: Tuple[str, ...]
    # Mutually exclusive diagnostic partition of selected_positions (sums to len(selected_positions))
    num_true_causal_tokens: int
    num_other_event_tokens: int
    num_partial_event_tokens: int
    num_non_event_tokens: int
    # For M4: tokens belonging to shuffled-designated participant events
    num_shuffled_participant_tokens: int
    # Fallback tracking
    event_cap_shortfall: int  # max(0, R - E)
    causal_quota_shortfall: int  # for M3/M4: E - achieved priority tokens (0 for M1/M2)
    non_event_shortfall_fallback: bool
    # Trigger completeness & length diagnostics
    num_complete_triggers_selected: int
    num_partial_trigger_selections: int  # complete mentions partially covered (0 for M2-M4)
    selected_trigger_lengths: Tuple[int, ...] = field(default_factory=tuple)


def select_targets_for_window(
    window: WindowMaskInput | DocumentWindow | Dict,
    method: str,
    base_seed: int,
    exposure_id: int = 0,
    mlm_rate: float = 0.15,
    event_budget_cap: float = 0.25,
    shuffled_causal_event_ids: Optional[Set[str]] = None,
    share_non_event_samples: bool = True,
) -> MaskSelectionResult:
    """Select MLM prediction target positions for one window under ``method``.

    Supported main methods:
    - ``M1``: Uniform random sampling over all eligible positions (annotation-independent).
    - ``M2``: Exact common event quota E sampled uniformly over complete trigger spans +
      random non-event fill for remaining B - E positions.
    - ``M3``: Exact common event quota E prioritizing true causal complete spans (exact DP) +
      random non-event fill for remaining B - E positions.
    - ``M4``: Exact same algorithm as M3 using document-level shuffled causal event IDs.

    Diagnostic-only legacy baselines (not main training conditions):
    - ``M2_UNCAPPED_DIAG``: Event-trigger cap = 1.0 (fills up to B from all complete events).
    - ``M3_UNCAPPED_DIAG``: Original proposal (causal up to 50% of B, remaining filled with
      other events up to B, then random).
    """
    if method not in ALL_SUPPORTED_METHODS:
        raise ValueError(f"Unknown masking method {method!r}; expected one of {ALL_SUPPORTED_METHODS}")

    w = normalize_window_input(window)
    eligible = w.eligible_positions
    eligible_set = set(eligible)
    all_event_set = set(w.all_event_positions)
    true_causal_set = set(w.causal_event_positions)
    other_event_set = set(w.other_event_positions)
    partial_event_set = set(w.partial_event_positions) - all_event_set
    non_event_pool = sorted(eligible_set - all_event_set - partial_event_set)

    N = len(eligible)
    B, R, E = compute_common_event_quota(w, mlm_rate=mlm_rate, event_budget_cap=event_budget_cap)

    if method == "M4" and shuffled_causal_event_ids is None:
        raise ValueError("Method 'M4' requires shuffled_causal_event_ids for the document.")
    shuf_eids = shuffled_causal_event_ids if shuffled_causal_event_ids is not None else set()

    # Precompute shuffled participant token positions for diagnostics (even if method != M4)
    shuf_pos_set: Set[int] = set()
    if shuf_eids:
        for m in w.complete_mentions:
            if m.event_id in shuf_eids:
                shuf_pos_set.update(m.positions)

    # Trivial zero-budget window
    if B <= 0 or N == 0:
        return MaskSelectionResult(
            window_id=w.window_id,
            doc_id=w.doc_id,
            method=method,
            num_eligible=N,
            total_budget_B=B,
            nominal_event_cap_R=R,
            common_event_quota_E=E,
            selected_positions=(),
            selected_event_positions=(),
            selected_non_event_positions=(),
            selected_partial_positions=(),
            selected_mention_ids=(),
            selected_event_ids=(),
            num_true_causal_tokens=0,
            num_other_event_tokens=0,
            num_partial_event_tokens=0,
            num_non_event_tokens=0,
            num_shuffled_participant_tokens=0,
            event_cap_shortfall=max(0, R - E),
            causal_quota_shortfall=0,
            non_event_shortfall_fallback=False,
            num_complete_triggers_selected=0,
            num_partial_trigger_selections=0,
            selected_trigger_lengths=(),
        )

    non_event_shortfall_fallback = False
    causal_quota_shortfall = 0
    selected_mention_indices: List[int] = []

    if method == "M1":
        # Strictly annotation-independent uniform random selection over ALL eligible tokens.
        rng_m1 = random.Random(derive_seed(base_seed, "m1_select", w.window_id, exposure_id))
        selected_set = set(rng_m1.sample(eligible, B))
        selected_event_set = selected_set & all_event_set
        selected_partial_set = selected_set & partial_event_set
        selected_non_event_set = selected_set - selected_event_set - selected_partial_set
        # Diagnostics for complete vs partially hit mentions under M1
        sel_m_complete = [
            idx for idx, m in enumerate(w.complete_mentions) if set(m.positions).issubset(selected_set)
        ]
        sel_m_partial = sum(
            1
            for m in w.complete_mentions
            if (set(m.positions) & selected_set) and not set(m.positions).issubset(selected_set)
        )
        selected_mention_indices = sel_m_complete
    elif method in ("M2", "M3", "M4"):
        # Shared feasible event quota E across M2, M3, M4!
        if method == "M2":
            prio_flags = [False] * len(w.complete_mentions)
            max_prio = False
            rng_ev = random.Random(derive_seed(base_seed, "event_select_M2", w.window_id, exposure_id))
        elif method == "M3":
            prio_flags = [m.is_true_causal for m in w.complete_mentions]
            max_prio = True
            rng_ev = random.Random(derive_seed(base_seed, "event_select_M3", w.window_id, exposure_id))
        else:  # M4
            prio_flags = [m.event_id in shuf_eids for m in w.complete_mentions]
            max_prio = True
            rng_ev = random.Random(derive_seed(base_seed, "event_select_M4", w.window_id, exposure_id))

        components = _build_mention_components(w.complete_mentions, priority_flags=prio_flags)
        selected_mention_indices, selected_event_set, achieved_prio = _select_spans_exact_dp(
            components, target_E=E, maximize_priority=max_prio, rng=rng_ev
        )
        if method in ("M3", "M4"):
            causal_quota_shortfall = max(0, E - achieved_prio)

        # Fill remaining B - E positions from non-event positions (excluding partial triggers!)
        rem_needed = B - len(selected_event_set)
        rng_ne_ns = "non_event_select_shared" if share_non_event_samples else f"non_event_select_{method}"
        rng_ne = random.Random(derive_seed(base_seed, rng_ne_ns, w.window_id, exposure_id))

        selected_partial_set: Set[int] = set()
        if rem_needed <= len(non_event_pool):
            selected_non_event_set = set(rng_ne.sample(non_event_pool, rem_needed))
        else:
            # Rare edge case (e.g., dense toy window): take all non-event, then partial, then remaining eligible.
            non_event_shortfall_fallback = True
            selected_non_event_set = set(non_event_pool)
            still_needed = rem_needed - len(selected_non_event_set)
            partial_sorted = sorted(partial_event_set)
            if still_needed <= len(partial_sorted):
                selected_partial_set = set(rng_ne.sample(partial_sorted, still_needed))
            else:
                selected_partial_set = set(partial_sorted)
                still_needed -= len(selected_partial_set)
                leftover = sorted(
                    eligible_set - selected_event_set - selected_non_event_set - selected_partial_set
                )
                extra = set(rng_ne.sample(leftover, min(still_needed, len(leftover))))
                selected_event_set = selected_event_set | (extra & all_event_set)

        selected_set = selected_event_set | selected_non_event_set | selected_partial_set
        sel_m_partial = sum(
            1
            for m in w.complete_mentions
            if (set(m.positions) & selected_set) and not set(m.positions).issubset(selected_set)
        )
    else:
        # Diagnostic-only reproduction of the original uncapped proposal (Section 9)
        _, _, E_unc = compute_common_event_quota(w, mlm_rate=mlm_rate, event_budget_cap=1.0)
        if method == "M2_UNCAPPED_DIAG":
            prio_flags = [False] * len(w.complete_mentions)
            rng_ev = random.Random(derive_seed(base_seed, "event_select_M2_UNC", w.window_id, exposure_id))
            components = _build_mention_components(w.complete_mentions, priority_flags=prio_flags)
            selected_mention_indices, selected_event_set, _ = _select_spans_exact_dp(
                components, target_E=E_unc, maximize_priority=False, rng=rng_ev
            )
            E = E_unc
        else:  # M3_UNCAPPED_DIAG: causal up to 50% of B, remaining filled with OTHER events up to B!
            R_50 = min(B, round_half_up(0.50 * B))
            causal_mentions = [m for m in w.complete_mentions if m.is_true_causal]
            other_mentions = [m for m in w.complete_mentions if not m.is_true_causal]
            rng_ev = random.Random(derive_seed(base_seed, "event_select_M3_UNC", w.window_id, exposure_id))
            # Step 1: maximize causal complete spans <= R_50
            c_comps = _build_mention_components(causal_mentions, [True] * len(causal_mentions))
            # Find max feasible causal tokens <= R_50
            reach_c = [False] * (R_50 + 1)
            reach_c[0] = True
            for co in c_comps:
                dts = sorted({o.delta_total for o in co if o.delta_total <= R_50})
                nr = [False] * (R_50 + 1)
                for t in range(R_50 + 1):
                    if reach_c[t]:
                        for dt in dts:
                            if t + dt <= R_50:
                                nr[t + dt] = True
                reach_c = nr
            E_c = max(t for t in range(R_50 + 1) if reach_c[t])
            sel_c_idx, sel_c_pos, _ = _select_spans_exact_dp(c_comps, E_c, maximize_priority=False, rng=rng_ev)
            # Step 2: fill remaining B - E_c with OTHER event triggers up to B!
            rem_ev_cap = B - E_c
            o_comps = _build_mention_components(other_mentions, [False] * len(other_mentions))
            reach_o = [False] * (rem_ev_cap + 1)
            reach_o[0] = True
            for oo in o_comps:
                dts = sorted({o.delta_total for o in oo if o.delta_total <= rem_ev_cap})
                nr = [False] * (rem_ev_cap + 1)
                for t in range(rem_ev_cap + 1):
                    if reach_o[t]:
                        for dt in dts:
                            if t + dt <= rem_ev_cap:
                                nr[t + dt] = True
                reach_o = nr
            E_o = max(t for t in range(rem_ev_cap + 1) if reach_o[t])
            sel_o_idx, sel_o_pos, _ = _select_spans_exact_dp(o_comps, E_o, maximize_priority=False, rng=rng_ev)
            selected_event_set = sel_c_pos | sel_o_pos
            E = len(selected_event_set)
            c_id_set = {causal_mentions[i].mention_id for i in sel_c_idx}
            o_id_set = {other_mentions[i].mention_id for i in sel_o_idx}
            selected_mention_indices = [
                idx
                for idx, m in enumerate(w.complete_mentions)
                if m.mention_id in c_id_set or m.mention_id in o_id_set
            ]
            causal_quota_shortfall = max(0, R_50 - E_c)

        rem_needed = B - len(selected_event_set)
        rng_ne = random.Random(derive_seed(base_seed, "non_event_select_unc", w.window_id, exposure_id))
        selected_partial_set = set()
        if rem_needed <= len(non_event_pool):
            selected_non_event_set = set(rng_ne.sample(non_event_pool, rem_needed))
        else:
            non_event_shortfall_fallback = True
            selected_non_event_set = set(non_event_pool)
            leftover = sorted(eligible_set - selected_event_set - selected_non_event_set)
            extra = set(rng_ne.sample(leftover, min(rem_needed - len(selected_non_event_set), len(leftover))))
            selected_partial_set = extra & partial_event_set
            selected_event_set = selected_event_set | (extra & all_event_set)
        selected_set = selected_event_set | selected_non_event_set | selected_partial_set
        sel_m_partial = sum(
            1
            for m in w.complete_mentions
            if (set(m.positions) & selected_set) and not set(m.positions).issubset(selected_set)
        )

    # Strict invariants
    assert len(selected_set) == B, f"Budget mismatch: got {len(selected_set)} != B={B}"
    assert selected_set.issubset(eligible_set), "Special or non-eligible token selected!"
    if method in ("M2", "M3", "M4") and not non_event_shortfall_fallback:
        assert len(selected_event_set) == E, f"{method} event count {len(selected_event_set)} != E={E}"

    # Mutually exclusive diagnostic accounting
    n_true_causal = len(selected_set & true_causal_set)
    n_other_ev = len(selected_set & other_event_set)
    n_partial = len(selected_set & partial_event_set)
    n_non_ev = len(selected_set) - n_true_causal - n_other_ev - n_partial
    assert n_non_ev >= 0
    assert (n_true_causal + n_other_ev + n_partial + n_non_ev) == len(selected_set)

    n_shuf_toks = len(selected_set & shuf_pos_set)
    sel_mentions = [w.complete_mentions[i] for i in selected_mention_indices]
    sel_mention_ids = tuple(m.mention_id for m in sel_mentions)
    sel_event_ids = tuple(sorted({m.event_id for m in sel_mentions}))
    sel_trigger_lens = tuple(len(m.positions) for m in sel_mentions)

    return MaskSelectionResult(
        window_id=w.window_id,
        doc_id=w.doc_id,
        method=method,
        num_eligible=N,
        total_budget_B=B,
        nominal_event_cap_R=R,
        common_event_quota_E=E,
        selected_positions=tuple(sorted(selected_set)),
        selected_event_positions=tuple(sorted(selected_event_set)),
        selected_non_event_positions=tuple(sorted(selected_non_event_set)),
        selected_partial_positions=tuple(sorted(selected_partial_set)),
        selected_mention_ids=sel_mention_ids,
        selected_event_ids=sel_event_ids,
        num_true_causal_tokens=n_true_causal,
        num_other_event_tokens=n_other_ev,
        num_partial_event_tokens=n_partial,
        num_non_event_tokens=n_non_ev,
        num_shuffled_participant_tokens=n_shuf_toks,
        event_cap_shortfall=max(0, R - E),
        causal_quota_shortfall=causal_quota_shortfall,
        non_event_shortfall_fallback=non_event_shortfall_fallback,
        num_complete_triggers_selected=len(sel_mentions),
        num_partial_trigger_selections=sel_m_partial,
        selected_trigger_lengths=sel_trigger_lens,
    )


@dataclass
class CorruptionResult:
    """Output of the RoBERTa 80/10/10 MLM corruption step."""

    corrupted_input_ids: List[int]
    labels: List[int]
    num_masked: int
    num_random: int
    num_kept: int
    actions_by_position: Dict[int, str]


def get_valid_random_vocab_ids(vocab_size: int, special_token_ids: Iterable[int]) -> List[int]:
    """Return sorted vocabulary token IDs excluding all special tokens."""
    special_set = {int(x) for x in special_token_ids if x is not None}
    return [tid for tid in range(vocab_size) if tid not in special_set]


def apply_mlm_corruption(
    input_ids: Sequence[int],
    selected_positions: Sequence[int],
    mask_token_id: int,
    valid_random_token_ids: Sequence[int],
    base_seed: int,
    window_id: str,
    exposure_id: int = 0,
    mask_prob: float = 0.80,
    random_prob: float = 0.10,
    keep_prob: float = 0.10,
) -> CorruptionResult:
    """Apply standard RoBERTa 80/10/10 MLM corruption identically across all methods.

    - Unselected positions receive label ``-100`` and unchanged input_ids.
    - All selected positions receive their original token ID as the supervision label.
    - Per-position deterministic RNG ensures identical corruption on shared target
      positions across paired M2/M3/M4 evaluations and invariance to batch ordering.
    """
    if abs((mask_prob + random_prob + keep_prob) - 1.0) > 1e-6:
        raise ValueError("mask_prob + random_prob + keep_prob must sum to 1.0")
    if not valid_random_token_ids:
        raise ValueError("valid_random_token_ids must be non-empty")

    corrupted = [int(x) for x in input_ids]
    labels = [-100] * len(corrupted)
    n_mask = 0
    n_rand = 0
    n_keep = 0
    actions: Dict[int, str] = {}
    n_vocab = len(valid_random_token_ids)

    for pos in sorted(set(int(p) for p in selected_positions)):
        if pos < 0 or pos >= len(corrupted):
            raise IndexError(f"Selected position {pos} out of range for seq_len={len(corrupted)}")
        orig_id = corrupted[pos]
        labels[pos] = orig_id
        rng_pos = random.Random(
            derive_seed(base_seed, "mlm_corruption", window_id, exposure_id, pos)
        )
        u = rng_pos.random()
        if u < mask_prob:
            corrupted[pos] = int(mask_token_id)
            n_mask += 1
            actions[pos] = "mask"
        elif u < mask_prob + random_prob:
            corrupted[pos] = int(valid_random_token_ids[rng_pos.randrange(n_vocab)])
            n_rand += 1
            actions[pos] = "random"
        else:
            n_keep += 1
            actions[pos] = "keep"

    return CorruptionResult(
        corrupted_input_ids=corrupted,
        labels=labels,
        num_masked=n_mask,
        num_random=n_rand,
        num_kept=n_keep,
        actions_by_position=actions,
    )
