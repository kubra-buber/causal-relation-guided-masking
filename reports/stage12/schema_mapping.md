# Stage 12 — Schema Mapping: MAVEN-ERE v1.0 vs. EventStoryLine v0.9 (ESL)

This document records the exact structural, lexical, and relational differences between the **source intermediate-training corpus** (MAVEN-ERE v1.0) and the **external transfer benchmark** (EventStoryLine v0.9), locked prior to comparative evaluation.

---

## 1. Corpus and Schema Comparison

| Dimension | Source: MAVEN-ERE v1.0 (Stages 1–11) | Target: EventStoryLine v0.9 (Stage 12) | Handling in Stage 12 |
|---|---|---|---|
| **Text Source / Domain** | English Wikipedia articles (`2,622` train / `291` dev / `710` held-out) | ECB+ multi-outlet web news articles (`22` topics, `258` documents; `0` Wikipedia docs) | Zero exact matches (`0`) and zero near-duplicates (`max 8-gram Jaccard = 0.0045`) against MAVEN-ERE `train`; `held_out_eval` never accessed |
| **License** | Academic research release (THU-KEG) | Creative Commons Attribution 3.0 Unported (CC BY 3.0) | Authoritative GitHub archive (`tommasoc80/EventStoryLine`, SHA-256 verified) |
| **Event Mention Tagset** | MAVEN open-domain event ontology (single- or multi-word contiguous trigger spans) | ECB+ `ACTION*` & `NEG_ACTION*` markables (`5,334` mentions across `12` tags, incl. `30` **discontinuous** spans such as `"took ... hostage"`, `"pulled ... on"`) | Exact per-mention `subword_indices` mean pooling preserves all `5,334/5,334` (`100%`) mentions with zero dropped discontinuous spans and zero intervening-token contamination |
| **Empty Markables** | None | `1,941` non-anchored document-level coreference/cross-doc cluster markables without `<token_anchor>` | Skipped strictly identically to `create_gold_document.py` |
| **Causal Relation Labels** | Directed `CAUSE(A, B)` and `PRECONDITION(A, B)` (`A` is cause/precondition, `B` is effect) | Coreference-extended `PLOT_LINK` (`5,625` pairs in `evaluation_format/full_corpus/v0.9/event_mentions_extended`): `2,709 PRECONDITION`, `2,893 FALLING_ACTION`, `23 null` | Primary ESL benchmark is **undirected** binary causality (`y=1` for all `5,625` extended `PLOT_LINK`s), matching Gao et al. (2019), Phu & Nguyen (2021), Cao et al. (2021) |
| **Directionality Mapping** | Always `src -> tgt` (`cause -> effect`) | Canonical token order `(m1, m2)` (`m1 < m2`): `PRECONDITION(m1, m2)` $\Rightarrow$ **`m1` causes `m2`**; `FALLING_ACTION(m1, m2)` $\Rightarrow$ **`m2` causes `m1`**; `null` $\Rightarrow$ undirected only (`23` pairs, `0.41%`) | Verified directly against `create_gold_document.py` (which swaps `PRECONDITION <-> FALLING_ACTION` on order reversal) and CAT-XML `CAUSES`/`CAUSED_BY` attributes; used in separate independent directional diagnostic **ESL Probe C** (`5,602` directed pairs) |
| **Evaluation Granularity** | Event-level aggregation of ordered mention pairs (`mean_logit`) | Mention-pair level on coreference-extended unordered pairs `{m1, m2}` (`m1 < m2`) | Matches published ESL v0.9 ECI benchmarks (`1,770` intra-sentence, `3,855` cross-sentence positives) |
| **Windowing (`L=512, O=0%`)** | `98.31%` train causal coverage; unreachable gold pairs counted as FN | `100.00%` mention coverage; **`96.18%`** total (`99.83%` intra, `94.50%` cross) causal coverage (`215` cross-window unreachable pairs) | Unreachable gold pairs are **never silently excluded**; counted as FN in End-to-End F1/AP (`96.18%` recall ceiling), with Candidate-Restricted F1/AP reported separately |
| **Class Imbalance (in-window)** | `2.46%` positive (`~39.7:1` neg:pos) | `8.14%` positive (`11.29:1` neg:pos; `5,410` pos / `66,495` cands) | Dynamic fold-train-only class weight `pos_weight = sqrt(N_neg / N_pos)` (`~3.3–3.4`) |
| **Lexical Trigger Overlap** | `5,473` unique lowercase triggers in MAVEN `train` | `1,623` unique triggers (`56.75%` type overlap / `74.09%` mention overlap with MAVEN `train`; `43.25%` MAVEN-OOV types) | Enables direct stratified evaluation of MAVEN-in-vocab vs. MAVEN-OOV triggers |

---

## 2. Why Absolute F1 Scores Must Not Be Directly Compared Across Datasets

Because MAVEN-ERE evaluates **directed, event-level** causal identification at `2.46%` positive density (`172,051` dev candidates) whereas EventStoryLine v0.9 evaluates **undirected, mention-level** coreference-extended causal identification at `8.14%` positive density (`66,495` in-window candidates across 22 topics), raw F1/AP scales are inherently non-comparable across the two datasets. All cross-dataset synthesis in Stage 12 compares strictly **within-protocol paired effects** ($\Delta\text{F1}$ and $\Delta\text{AP}$ in percentage points relative to each dataset's matched `M2` / `M8` / `M4` / `M6` controls).
