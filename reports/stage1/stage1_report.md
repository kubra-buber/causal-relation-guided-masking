# Stage 1 Report — Dataset Preparation, Annotation Mapping, and Empirical Feasibility Audit

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Central Research Question:** Does causal-relation-guided masking improve downstream event causality identification beyond generic event-aware masking under the same training data and masking budget?  
**Target Encoder:** `distilroberta-base` (fast byte-level BPE tokenizer, 512-token context limit)  
**Dataset:** Official MAVEN-ERE v1.0 (`THU-KEG/MAVEN-ERE`, EMNLP 2022)  
**Scope:** Stage 1 only — preprocessing pipeline, alignment, windowing, quantitative feasibility audit, and Stage 2 design recommendations (no MLM training or downstream classifier implemented).

---

## A. Completed Work

1. **Official Dataset Acquisition & Provenance Verification:** Acquired official MAVEN-ERE v1.0 (`MAVEN-ERE.zip`, 19.6 MB, dated 2022-11-13; 4,480 total documents across `train.jsonl`, `valid.jsonl`, and unlabeled `test.jsonl`), computed SHA-256 checksums, verified schema consistency against `THU-KEG/MAVEN-ERE` (`commit ac81a9711a69f43f55bfbc50b3bb573fd11c64b0`), and excluded unlabeled `test.jsonl` from the experimental pipeline.
2. **Leakage-Safe Deterministic Splitting (`src/dataset.py`, `scripts/prepare_data.py`):** Partitioned official `train.jsonl` (2,913 documents) deterministically (`seed=42`) into 90% `train` (2,622 docs) and 10% `internal_dev` (291 docs), reserving official `valid.jsonl` (710 docs) strictly as `held_out_eval`. Asserted pairwise document-ID disjointness and saved manifests in [`data/splits/`](file:///home/kubra/cmpe586/data/splits/split_manifest.json). All design-decision audits were executed **strictly on `train`**.
3. **Event & Causal Annotation Parser (`src/dataset.py`):** Built a reusable, validated parser preserving document/event/mention IDs, event types, sentence/document word offsets, binary causal participation (`CAUSE` or `PRECONDITION`), directional endpoint metadata (`source`, `target`, `both`, `neither`), and explicit issue reporting (`0` parsing issues across all 3,623 annotated documents).
4. **Fast Subword Alignment (`src/tokenization.py`):** Implemented alignment via `AutoTokenizer.from_pretrained("distilroberta-base", use_fast=True, add_prefix_space=True)` using `encoding.word_ids()` (no string matching). Mapped sentence word offsets → document word offsets → subword spans across all 2,622 training documents in `4.80 s` with `0` alignment issues and `0` zero-subword words.
5. **Annotation-Independent Window Construction (`src/windowing.py`):** Implemented deterministic sliding-window slicing across `L ∈ {128, 256, 512}` (including `<s>` and `</s>`) and overlap `O ∈ {0%, 25%}`, preserving full document coverage without truncation, excluding special tokens from eligible positions, separating complete vs. partial boundary-crossing triggers, and deduplicating token sets with an explicit causal-precedence rule.
6. **Empirical Dataset, Coverage, Budget Feasibility, and M4 Control Audits (`src/coverage.py`, `scripts/run_coverage_audit.py`):** Quantified corpus-level and per-document statistics, window-level relation endpoint recovery (within-sentence vs. cross-sentence), token-level and exact complete-span masking feasibility (`α ∈ {25%, 50%, 75%}` under `15%` MLM rate), analytical M1/M2/M3 contrast bounds, and 30-trial Monte Carlo M4 shuffled-control simulations.
7. **Automated Tests, Figures, and Curated Real Examples (`tests/`, `src/plotting.py`):** Implemented 12 automated tests (synthetic edge cases + real MAVEN-ERE end-to-end integration test; `12 passed in 7.23 s`), generated 6 publication-ready figures (PNG + PDF), and extracted 4 verified real aligned examples in [`annotation_examples.json`](file:///home/kubra/cmpe586/reports/stage1/annotation_examples.json).

---

## B. Dataset and Preprocessing Methodology

### 1. Provenance and Acquisition
The primary Tsinghua Cloud URL in the official `THU-KEG/MAVEN-ERE` README returned a 7.1 KB Seafile HTML page rather than a ZIP archive. The dataset was therefore downloaded from the official authors' Google Drive mirror listed in the same README (`file id: 1fxomYO6zPl5DDrDr_HeWFK14s8BpW1z-`). Schema and document counts match the EMNLP 2022 paper (`2,913 + 710 + 857 = 4,480` documents).

| Artifact | Path | SHA-256 Checksum | Docs |
| :--- | :--- | :--- | ---: |
| Official archive | `data/raw/maven_ere/MAVEN-ERE.zip` | `e7053ef322bcfcc7b89c02d86677a0e182bca472b881b91741d9db1cd13792b9` | — |
| Official train | `data/raw/maven_ere/MAVEN_ERE/train.jsonl` | `6a5519fe7c30448690adb13d49217c50d474fc57480eae10aecb29df7eb638b7` | 2,913 |
| Official valid | `data/raw/maven_ere/MAVEN_ERE/valid.jsonl` | `6faea0e4e16b4a2d5d9631e09ef6e1c6bac6e3f912490bfc48eeaceaf98c6153` | 710 |
| Official test (excluded) | `data/raw/maven_ere/MAVEN_ERE/test.jsonl` | `aa34be601fc6397fec8256d796c4f73bd868f1230dea96e31675c18563f05bd7` | 857 |

### 2. Annotation Semantics & Causal Propagation
Inspection of raw JSONL records and the official `causal/src/data.py` loader confirmed:
- Each document stores pre-tokenized `tokens` (list of sentence token lists), `events` (coreference chains with `id`, `type`, `type_id`, and `mention` lists), and `causal_relations` (`CAUSE` and `PRECONDITION` lists of `[source_event_id, target_event_id]` pairs).
- **Relation endpoints refer strictly to event (coreference chain) IDs**, not individual mention IDs. Consistent with the official task definition, causal participation (`is_causal_participant`) and directional endpoint metadata (`source`, `target`, `both`, `neither`) are computed at the event level and propagated to all constituent mentions of that event.
- Causal participation is treated as a **binary** property for MLM target selection; directional role metadata is retained strictly for diagnostics and future ablations, never as an MLM supervision label.

### 3. Leakage-Safe Split Design
Official `train.jsonl` document IDs were sorted lexicographically, shuffled with `random.Random(42)`, and partitioned 90/10 into `train` (2,622 docs) and `internal_dev` (291 docs). Official `valid.jsonl` (710 docs) is reserved intact as `held_out_eval`. Pairwise disjointness across all three splits is programmatically asserted on creation and load.

| Split | Docs | Sentences | Words | Events | Mentions | Causal Rels (CAUSE / PRECOND) | Causal Events | Causal Mentions | Docs w/ 0 Causal | Issues |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` (audit) | 2,622 | 29,262 | 752,110 | 61,348 | 66,743 | 32,811 (6,197 / 26,614) | 29,834 (48.6%) | 33,135 (49.6%) | 80 (3.1%) | 0 |
| `internal_dev` | 291 | 3,169 | 80,076 | 6,636 | 7,196 | 3,505 (600 / 2,905) | 3,205 (48.3%) | 3,521 (48.9%) | 5 (1.7%) | 0 |
| `held_out_eval` | 710 | 8,042 | 204,556 | 16,301 | 17,780 | 9,698 (1,623 / 8,075) | 8,214 (50.4%) | 9,143 (51.4%) | 22 (3.1%) | 0 |

### 4. Tokenization, Alignment, and Windowing Conventions
- **Tokenizer:** `distilroberta-base` fast `RobertaTokenizer` (`is_fast=True`, `vocab_size=50265`, `model_max_length=512`, `add_prefix_space=True`). Enabling `add_prefix_space=True` is essential for RoBERTa byte-level BPE with `is_split_into_words=True` so pre-tokenized words receive consistent `Ġ` prefix markers.
- **Alignment chain:** Sentence tokens are concatenated into `flat_words` with exact sentence start offsets, tokenized once without special tokens (`add_special_tokens=False`), and mapped via `encoding.word_ids()` to document subword spans `[sub_start, sub_end)`, then shifted by `+1` inside each window to account for leading `<s>`.
- **Overlapping-span categorization rule:** Positions are deduplicated into disjoint index sets under a **causal-precedence union** rule: `causal_event_positions` is the union of complete causal trigger subwords, and `other_event_positions = all_event_positions \ causal_event_positions`. (In MAVEN-ERE `train`, `0` overlapping mention spans were observed; the rule is verified via synthetic unit tests.)
- **Windowing:** Contiguous document subword streams are sliced purely by length (`content_length = max_length - 2` for `<s>` and `</s>`) and stride (`stride = content_length - round_half_up(content_length * overlap_fraction)`), completely independent of causal annotations and without truncating document tails. For `L ∈ {128, 256, 512}`, `content_length = {126, 254, 510}`, and 25% overlap yields `overlap_tokens = {32, 64, 128}` (`stride = {94, 190, 382}`).
- **Trigger eligibility & rounding:** Only mentions whose **entire** subword span falls inside a window are eligible (`complete_mentions`); boundary-crossing mentions are tracked separately (`partial_mentions`). Special tokens (`<s>`, `</s>`, `<pad>`) are strictly excluded (`special_tokens_mask == 1`). Mask budgets use explicit `round_half_up` (`floor(x + 0.5)`): `B = min(E, round_half_up(0.15 * E))` and `R_c = min(B, round_half_up(α * B))`.

---

## C. Quantitative Findings (`train` Partition Only: 2,622 Docs)

All tables below come strictly from the 2,622-document `train` partition (machine-readable tables in [`dataset_statistics.csv`](file:///home/kubra/cmpe586/reports/stage1/dataset_statistics.csv), [`window_coverage.csv`](file:///home/kubra/cmpe586/reports/stage1/window_coverage.csv), [`masking_feasibility.csv`](file:///home/kubra/cmpe586/reports/stage1/masking_feasibility.csv), and [`shuffled_control_analysis.csv`](file:///home/kubra/cmpe586/reports/stage1/shuffled_control_analysis.csv)).

### 1. Empirical Dataset Audit (Section 8)

| Metric | Aggregate / Share | Per-Doc Mean ± SD | Median (P25–P75) | P10 / P90 / Max |
| :--- | ---: | ---: | ---: | ---: |
| Sentences | 29,262 | 11.16 ± 5.51 | 10.0 (7.0–13.0) | 6 / 18 / 57 |
| Original words | 752,110 | 286.85 ± 153.34 | 246.5 (180.0–351.8) | 143 / 482 / 1,723 |
| DistilRoBERTa subwords | 861,601 (1.146× words) | 328.61 ± 177.46 | 281.0 (206.3–400.8) | 164 / 551 / 2,024 |
| Events (coref chains) | 61,348 | 23.40 ± 14.68 | 19.0 (13.0–30.0) | 9 / 43 / 108 |
| Event mentions | 66,743 (1.088/event) | 25.46 ± 15.85 | 21.0 (14.0–33.0) | 10 / 47 / 110 |
| Causal relations (total) | 32,811 | 12.51 ± 13.20 | 9.0 (4.0–16.0) | 2 / 27 / 204 |
| — `CAUSE` relations | 6,197 (18.89%) | 2.36 ± 4.78 | 1.0 (0.0–3.0) | 0 / 6.9 / 83 |
| — `PRECONDITION` relations | 26,614 (81.11%) | 10.15 ± 11.36 | 7.0 (3.0–13.0) | 1 / 23 / 203 |
| Unique causal events | 29,834 (**48.63%**) | 11.38 ± 8.00 | 10.0 (6.0–15.0) | 3 / 22 / 64 |
| Causal event mentions | 33,135 (**49.65%**) | 12.64 ± 8.94 | 11.0 (6.0–17.0) | 4 / 24 / 66 |
| Event-trigger subwords | 72,963 (**8.47%** of doc) | 8.6% ± 3.1% | 8.3% (6.3%–10.6%) | 4.7% / 12.8% / 20.1% |
| Causal-trigger subwords | 36,119 (**4.19%** of doc) | 4.3% ± 2.5% | 4.0% (2.6%–5.7%) | 1.4% / 7.7% / 15.9% |
| Other-event subwords | 36,844 (**4.28%** of doc) | — | — | — |
| Causal share of event subwords | **49.50%** | 50.7% ± 22.0% | 50.0% (36.4%–66.7%) | 21.3% / 78.6% / 100.0% |

**Key Structural & Annotation Characteristics:**
- **Causal selectivity is moderate (~50/50):** Nearly half of all event mentions (`49.65%`) and event-trigger subwords (`49.50%`) are causal participants. Across documents, causal share of event tokens spans a wide distribution (`median 50.0%`, IQR `36.4%–66.7%`, with 354 docs >75% and 75 docs >90%; 80 docs [3.05%] have 0 causal relations and 36 docs [1.37%] have 100% causal events).
- **Strong `PRECONDITION` dominance:** `81.11%` of causal relations are `PRECONDITION` vs. `18.89%` `CAUSE`. At the event level, `36.66%` participate in `PRECONDITION` only, `7.16%` in `CAUSE` only, `4.82%` in both, and `51.37%` in neither.
- **Directional endpoint roles (events):** `source` only = `9,416` (`15.35%`), `target` only = `16,738` (`27.28%`), `both` = `3,680` (`6.00%`), `neither` = `31,514` (`51.37%`). At the mention level: `source` `17.96%`, `target` `25.67%`, `both` `6.01%`, `neither` `50.35%`.
- **Short triggers & zero overlaps:** Mean trigger length is `1.034` words (`1.093` subwords; `p90 = 1`, `p95 = 2`, `max = 6` subwords). Causal triggers are slightly shorter in subwords than non-causal triggers (`1.090` vs. `1.096`, Mann-Whitney `p = 2.01e-5`), whereas causal events have significantly longer coreference chains (`1.111` vs. `1.066` mentions/event, `p = 1.18e-18`). Zero overlapping mention spans exist in the training corpus.
- **Cross-sentence causality dominates:** `62.38%` (`20,467 / 32,811`) of causal relations are strictly cross-sentence (median min sentence distance `1`, p75 `3`, p90 `7`; median min subword span covering both endpoints `33` tokens, p75 `95`, p90 `197`, p95 `273`).

![Event and Causal Trigger Coverage](file:///home/kubra/cmpe586/reports/stage1/figures/fig1_trigger_coverage.png)
*Figure 1 ([PNG](file:///home/kubra/cmpe586/reports/stage1/figures/fig1_trigger_coverage.png) / [PDF](file:///home/kubra/cmpe586/reports/stage1/figures/fig1_trigger_coverage.pdf)): Causal vs. non-causal shares, directional event roles, and per-document causal selectivity across the 2,622 training documents.*

---

### 2. Window-Level Causal Coverage Audit (Section 9)

*Note: Co-occurrence of both endpoints in a common window is treated strictly as a measurable proxy for context availability, not proof that all necessary causal reasoning cues are present.*

| Config (`L`, `O`) | Windows (Mean/Doc) | Win w/ Event | Win w/ Causal | Win w/ Both Rel Endpoints | Unique Rels in Common Win (All / Within-Sent / Cross-Sent) | Separate / ≤1 Endpoint | Partial Mentions (All / Causal) | Exposure Mult (≥2× Toks) | Win Rel Occ / Mention-Pair Occ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=128, O=0%` | 8,155 (3.11) | 96.7% | 83.7% | 67.4% | **63.79%** (92.28% / 46.61%) | 36.13% / 0.08% | 0.13% / 0.10% | 1.000× (0.0%) | 20,955 / 24,726 |
| `L=128, O=25%` | 9,558 (3.65) | 99.6% | 87.5% | 71.8% | **71.00%** (99.74% / 53.67%) | 29.00% / 0.00% | 0.14% / 0.13% | 1.258× (25.8%) | 26,123 / 30,643 |
| `L=256, O=0%` | 4,614 (1.76) | 96.8% | 89.2% | 81.4% | **85.50%** (97.10% / 78.51%) | 14.45% / 0.04% | 0.04% / 0.05% | 1.000× (0.0%) | 28,064 / 37,231 |
| `L=256, O=25%` | 4,926 (1.88) | 99.9% | 94.1% | 88.6% | **89.67%** (100.0% / 83.43%) | 10.33% / 0.00% | 0.03% / 0.02% | 1.171× (17.1%) | 32,283 / 42,338 |
| `L=512, O=0%` | 2,988 (1.14) | 99.0% | 94.0% | 92.0% | **98.31%** (99.45% / 97.63%) | 1.69% / 0.00% | 0.01% / 0.01% | 1.000× (0.0%) | 32,257 / 47,129 |
| `L=512, O=25%` | 3,006 (1.15) | 100.0% | 96.5% | 95.8% | **98.96%** (100.0% / 98.33%) | 1.04% / 0.00% | 0.01% / 0.01% | 1.057× (5.7%) | 33,530 / 48,543 |

Per-window token means (medians) at `O=0%`:
- `L=128`: eligible `105.7 (126.0)`, event `8.93 (9.0)`, causal `4.42 (4.0)`, other event `4.51 (4.0)`, causal/event `49.0% (50.0%)`.
- `L=256`: eligible `186.7 (226.0)`, event `15.81 (15.0)`, causal `7.82 (7.0)`, other event `7.98 (7.0)`, causal/event `49.3% (50.0%)`.
- `L=512`: eligible `288.4 (268.0)`, event `24.42 (22.0)`, causal `12.09 (10.0)`, other event `12.33 (10.0)`, causal/event `49.4% (50.0%)`.

**Takeaways:**
- `L=128` severely fragments cross-sentence causal context (`46.61%` recovery at `O=0%`; `36.21%` of all relations lost).
- Because median document length is `281` subwords (`p90 = 551`), **`L=512, O=0%` fits ~86% of documents into a single window** (`1.14` windows/doc), recovering **`98.31%`** of unique causal relations (`97.63%` cross-sentence; `97.66%` `CAUSE`, `98.46%` `PRECONDITION`) with `0.01%` partial triggers and zero duplicate token exposure (`1.000×`).
- Adding 25% overlap at `L=512` adds only `+0.65 pp` relation recovery (`98.31% → 98.96%`) while introducing `+5.7%` duplicated token exposure concentrated exclusively on long documents.

![Window Trigger Presence](file:///home/kubra/cmpe586/reports/stage1/figures/fig2_window_causal_presence.png)
*Figure 2 ([PNG](file:///home/kubra/cmpe586/reports/stage1/figures/fig2_window_causal_presence.png) / [PDF](file:///home/kubra/cmpe586/reports/stage1/figures/fig2_window_causal_presence.pdf)): Window-level presence of complete event triggers, causal triggers, and complete causal relation pairs.*

![Relation Endpoint Coverage](file:///home/kubra/cmpe586/reports/stage1/figures/fig3_relation_endpoint_coverage.png)
*Figure 3 ([PNG](file:///home/kubra/cmpe586/reports/stage1/figures/fig3_relation_endpoint_coverage.png) / [PDF](file:///home/kubra/cmpe586/reports/stage1/figures/fig3_relation_endpoint_coverage.pdf)): Unique event-level causal relation recovery and token exposure overhead across context lengths and overlap policies.*

---

### 3. Masking Budget Feasibility & M2 vs. M3 Contrast Audit (Section 10)

All values below represent **theoretical capacity bounds** under `15%` MLM masking (`round_half_up`), NOT realized Stage 2 training masks.

| Config (`L`, `O=0%`) | Target `α` | Suff. Win (Tok / Span) | Fallback Win | Zero Causal Win | Weighted `F_c/B` (Tok / Span) | Unweighted Mean (Med) | Weighted Fallback (`→Ev` / `→Rand`) | `A_ev ≤ B` Win | `M1` Causal | `M2` Unconstr. Causal (Ev) | `M2` Capped Causal (Ev) | `M3 − M2_cap` Gain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=128` | 25% | 54.3% / 54.1% | 45.7% | 15.6% | 18.99% / 18.97% | 18.51% (23.1%) | 7.34% (87.1% / 12.9%) | 94.9% | 4.19% | 27.39% (55.4%) | 12.45% (25.1%) | **+6.54 pp** |
| `L=128` | 50% | 16.1% / 16.0% | 83.9% | 15.6% | 25.99% / 25.98% | 25.86% (26.3%) | 26.64% (68.8% / 31.2%) | 94.9% | 4.19% | 27.39% (55.4%) | 21.80% (44.1%) | +4.19 pp |
| `L=128` | 75% | 4.9% / 4.9% | 95.1% | 15.6% | 27.40% / 27.40% | 27.49% (26.3%) | 46.82% (52.9% / 47.1%) | 94.9% | 4.19% | 27.39% (55.4%) | 25.74% (52.1%) | +1.66 pp |
| `L=256` | 25% | 54.6% / 54.5% | 45.4% | 10.2% | 20.04% / 20.04% | 19.41% (23.7%) | 5.97% (90.8% / 9.2%) | 95.9% | 4.19% | 27.74% (56.1%) | 12.54% (25.3%) | **+7.50 pp** |
| `L=256` | 50% | 14.5% / 14.5% | 85.5% | 10.2% | 26.57% / 26.56% | 26.36% (25.8%) | 23.93% (74.5% / 25.5%) | 95.9% | 4.19% | 27.74% (56.1%) | 21.86% (44.1%) | +4.71 pp |
| `L=256` | 75% | 3.2% / 3.2% | 96.8% | 10.2% | 27.79% / 27.79% | 27.82% (25.8%) | 48.26% (53.9% / 46.1%) | 95.9% | 4.19% | 27.74% (56.1%) | 26.56% (53.7%) | +1.23 pp |
| `L=512` | **25%** | **55.3% / 55.2%** | **44.7%** | 5.8% | **20.23% / 20.23%** | 19.92% (24.2%) | **4.95%** (93.4% / 6.6%) | **97.4%** | 4.19% | 27.78% (56.1%) | **12.27% (24.86%)** | **+7.96 pp (1.65×)** |
| `L=512` | 50% | 11.5% / 11.5% | 88.5% | 5.8% | 26.84% / 26.84% | 26.77% (26.0%) | 23.80% (76.2% / 23.8%) | 97.4% | 4.19% | 27.78% (56.1%) | 22.18% (44.99%) | +4.66 pp (1.21×) |
| `L=512` | 75% | 1.7% / 1.7% | 98.3% | 5.8% | 27.79% / 27.79% | 27.84% (26.0%) | 47.53% (55.2% / 44.8%) | 97.4% | 4.19% | 27.78% (56.1%) | 26.69% (54.04%) | +1.10 pp (1.04×) |

**Three Critical Discoveries:**
1. **50% causal allocation is physically unattainable across ~84–89% of windows:** Causal triggers occupy `4.19%` of document subwords, so under a `15%` MLM rate, the hard corpus-wide upper bound on causal share of the MLM budget is `4.19% / 15% = 27.94%`. Requesting `50%` (`7.5%` of doc tokens) triggers fallback in **`88.5%`** of `L=512` windows (`85.5%` at `L=256`) and only achieves **`26.84%`** budget-weighted causal masking (just `53.0%` of requested causal tokens).
2. **Naive unconstrained event-fill causes M2 and M3 to COLLAPSE (`A_ev ≤ B` in 97.4% of `L=512` windows):** Because all event triggers combined occupy only `8.47%` of subwords (vs. `15%` MLM budget), **97.4% of `L=512` windows have fewer total event tokens than the MLM budget**. If M2 masks generic event triggers up to `B` (`56.1%` of `B`) and M3 masks causal triggers up to `50%` and fills remaining budget with *other* event triggers up to `B`, **both M2 and M3 mask virtually the exact same event tokens** (unconstrained M2 actually masks *more* causal tokens — `27.78%` vs. M3's `26.84%` — whenever the 50% cap clips causal-dense windows!).
3. **Matching a capped event budget at `α = 25%` unlocks maximum M3-vs-M2 contrast:** When both M2 and M3 share an explicit **total event-masking cap** `R_ev = α · B` (with the remaining `(1 − α) · B` allocated to random non-event tokens, and M3 falling back to other events only to cover causal shortfall within `R_ev`), **`α = 25%` produces the strongest scientific contrast**: M2 and M3 both mask `24.86%` total event tokens at `L=512`, while M3 allocates **`20.23%`** to causal triggers vs. M2's **`12.27%`** — a **`+7.96 pp` (`1.65×`) causal concentration gain** (vs. only `+4.66 pp` at `α = 50%` and `+1.10 pp` at `α = 75%`).
4. **Span-aware vs. token-level gap is negligible (`≤ 0.08 pp`):** Because >90% of triggers are single-subword tokens and there are no overlapping spans, whole-trigger span masking achieves virtually identical feasibility (`20.23%` vs. `20.23%` at `L=512, α=25%`) to token-level upper bounds.

![Feasible Causal Fraction and M1/M2/M3 Comparison](file:///home/kubra/cmpe586/reports/stage1/figures/fig4_feasible_causal_fraction.png)
*Figure 4 ([PNG](file:///home/kubra/cmpe586/reports/stage1/figures/fig4_feasible_causal_fraction.png) / [PDF](file:///home/kubra/cmpe586/reports/stage1/figures/fig4_feasible_causal_fraction.pdf)): Per-window feasible causal fraction (token vs. span-aware) and M1/M2/M3 causal mask exposure at target `α = 50%`.*

![Fallback Frequency and Magnitude](file:///home/kubra/cmpe586/reports/stage1/figures/fig5_fallback_analysis.png)
*Figure 5 ([PNG](file:///home/kubra/cmpe586/reports/stage1/figures/fig5_fallback_analysis.png) / [PDF](file:///home/kubra/cmpe586/reports/stage1/figures/fig5_fallback_analysis.pdf)): Fallback frequency and budget-weighted shortfall decomposition across `α ∈ {25%, 50%, 75%}`.*

---

### 4. Shuffled-Control (`M4`) Feasibility Diagnostics (Section 11)

| Control Variant (30 Monte Carlo Trials, `seed=42`) | Designated Mentions (vs. M3) | Designated Subwords (vs. M3) | True-Causal Mention Overlap | `L=512` Feasible Causal Frac (vs. M3) |
| :--- | ---: | ---: | ---: | ---: |
| `M3` (True causal participation) | 33,135 (100.0%) | 36,119 (100.0%) | 100.0% | 26.84% (ref) |
| `M4` Event-level shuffle (preserves `k_ev`/doc) | 32,432.6 ± 60.8 (**−2.12%**) | 35,508.5 ± 77.2 (**−1.69%**) | **57.48%** | 26.39% ± 0.05% (**−1.69% rel**) |
| `M4` Mention-level shuffle (preserves `k_m`/doc) | 33,135.0 ± 0.0 (**0.00%**) | 36,264.0 ± 38.2 (**+0.40%**) | **57.66%** | 26.94% ± 0.03% (**+0.39% rel**) |

- **Low document degeneracy:** `95.58%` (`2,506 / 2,622`) of training documents are non-degenerate (`0 < k_ev < N_ev`). Only `3.05%` (80 docs) have `k_ev = 0` and `1.37%` (36 docs) have `k_ev = N_ev` (`4.42%` total degenerate).
- **Coreference-length confound:** Because causal events average more coreferential mentions (`1.111` vs. `1.066`), event-level shuffling introduces a slight downward shift (`−2.12%` mentions, `−1.69%` subwords), whereas mention-level shuffling preserves mention count exactly and matches subword budget within `+0.40%`.
- **Inherent label-overlap ceiling:** Because ~50% of mentions per document are causal, any document-level uniform shuffle preserving `k` labels retains **`~57.5%`** overlap with true causal mentions (`E[k²/N]/E[k]`). Thus M4 tests whether *true* causal labels outperform a ~57.5%-correlated random event subset of equal cardinality—not an anti-causal ("non-causal only") baseline.

![Shuffled Control Diagnostics](file:///home/kubra/cmpe586/reports/stage1/figures/fig6_shuffled_control_diagnostics.png)
*Figure 6 ([PNG](file:///home/kubra/cmpe586/reports/stage1/figures/fig6_shuffled_control_diagnostics.png) / [PDF](file:///home/kubra/cmpe586/reports/stage1/figures/fig6_shuffled_control_diagnostics.pdf)): Document contrast regimes and mention/subword capacity shifts under event-level vs. mention-level M4 shuffling.*

---

## D. Verification and Evidence

### 1. Automated Unit and Real-Data Integration Tests
Executed `PYTHONPATH=. .venv/bin/pytest -v tests/` — **`12 passed, 0 failed in 7.23 s`**:
- `tests/test_dataset.py` (4 tests): synthetic event-to-mention mapping, `CAUSE`/`PRECONDITION` propagation across coreferential mentions, directional role metadata (`source`, `target`, `both`, `neither`), invalid/unresolved/duplicate issue reporting, unlabeled test rejection, and deterministic disjoint splits.
- `tests/test_tokenization.py` (2 tests): fast `distilroberta-base` verification (`add_prefix_space=True`), multi-word & multi-subword triggers, Unicode/punctuation, repeated trigger disambiguation, and causal-precedence overlap categorization.
- `tests/test_windowing.py` (2 tests): window geometry (`L=128/256/512`, `O=0%/25%`), boundary-crossing partial vs. complete trigger handling, 25% overlap recovery, non-truncation, special-token exclusion, and determinism.
- `tests/test_coverage.py` (3 tests): `round_half_up`, exact disjoint & overlapping span-aware DP (`max_complete_span_tokens`), and within- vs. cross-window relation coverage counting.
- `tests/test_integration.py` (1 test): end-to-end verification on a real MAVEN-ERE training document (exact decoded trigger reconstruction, zero parse/alignment issues, window invariants, and split manifest disjointness).

### 2. Curated Real MAVEN-ERE Annotated Examples (`annotation_examples.json`)
Four real training-split examples (strictly distinct from synthetic unit-test fixtures) are archived in [`reports/stage1/annotation_examples.json`](file:///home/kubra/cmpe586/reports/stage1/annotation_examples.json):

1. **Both Endpoints Visible (`0287ebe282e6ade6f136815219b62296`, *"Operation Tidal Wave"*, `L=256, O=0%`):** 166 subwords (fits in 1 window); 4 causal trigger positions (`[8, 115, 127, 136]` for `Ġattack`, `Ġlost`, `Ġraid`, `Ġreferred`) and 5 non-causal trigger positions (`[56, 57, 78, 79, 130]`, including multi-word `"resulted in"` → `['Ġresulted', 'Ġin']`). All 4 causal relations (`CAUSE(attack→lost)`, `CAUSE(raid→lost)`, `PRECONDITION(attack→referred)`, `PRECONDITION(raid→referred)`) have both endpoints complete in-window.
2. **Only One Endpoint Visible (`005361bb66c5c05f176477f07f97be2e`, *"Hurricane Bertha (2014)"*, `L=256, O=0%, W001`):** Document spans 453 subwords; window `[254, 453)` contains targets `raced` and `stalled` while their `PRECONDITION` source `developed` lies in `W000` (`0` relations with both endpoints; `3` with only one endpoint visible).
3. **Window-Boundary Partial Causal Trigger (`2021789281e691124d8f575106b3411a`, *"Bijeljina massacre"*, `L=256, O=0%, W001`):** Multi-word causal trigger `"carried out"` (`doc_subword_span=[507, 509]`) straddles the `508` window boundary; `W001` (`[254, 508)`) tracks clipped `['Ġcarried']` at `[254, 255)` as **partial** and excludes it from eligible causal targets. Under `L=256, O=25%` (`W002`, `[380, 634)`), `"carried out"` is recovered intact as `['Ġcarried', 'Ġout']` at `[128, 130)`.
4. **Multi-Word, Multi-Subword & Coreference Propagation (`a8ae62ba958ec0f2e2e99277c1c4ca63`, *"2013 Shahbag protests"*, `L=512, O=0%`):** 366 subwords; aligns 3-word causal trigger `"gave rise to"` (`['Ġgave', 'Ġrise', 'Ġto']`, `[147, 150)`), 4-subword hyphenated trigger `"counter-protest"` (`['Ġcounter', '-', 'pro', 'test']`, `[156, 160)`), and 3-mention coreferential causal chain `['protests', 'protest', 'protests']` causing `['killed', 'killing']`.

### 3. Reproducibility & Environment
- Python `3.13.12` (Linux), pinned dependencies in [`requirements.txt`](file:///home/kubra/cmpe586/requirements.txt) (`transformers==5.26.0`, `tokenizers==0.23.3`, `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `scipy==1.18.1`, `pytest==9.2.0`).
- Exact reproduction commands and execution timings (`prepare_data.py`: `3.43 s`; `run_coverage_audit.py`: `22.55 s`; `0` unresolved errors) are recorded in [`README.md`](file:///home/kubra/cmpe586/README.md) and [`execution_log.json`](file:///home/kubra/cmpe586/reports/stage1/execution_log.json).

---

## E. Implications for the Original Proposal (Technical Recommendations)

1. **Is MAVEN-ERE suitable for the proposed causal-guided masking experiment?**  
   **Yes, with budget-design modifications.** Annotations are exceptionally clean (0 parse/alignment issues across 3,623 docs), 95.6% of training documents contain a mix of causal and non-causal events, and causal/non-causal event triggers are evenly split (`49.5%` vs. `50.5%`), giving ample signal—provided Stage 2 enforces an explicit event-budget cap so M2 and M3 do not collapse.
2. **Is the 50% causal mask allocation realistic?**  
   **No.** Causal triggers represent only `4.19%` of document subwords (`27.94%` of a `15%` MLM budget). A `50%` target requires fallback in `88.5%` of `L=512` windows (`85.5%` at `L=256`) and saturates at `26.84%` realized causal share. A **`25%` target** (`3.75%` of doc tokens) is far better aligned with corpus density (`55.3%` sufficient windows, `20.23%` realized causal share, `~80%` target fulfillment).
3. **How much contrast should we expect between M2 and M3?**  
   - Under **naive unconstrained event-fill** (M2 masks up to `B` event tokens; M3 fills remaining budget with other events): **virtually zero contrast** (`A_ev ≤ B` in `97.4%` of `L=512` windows; unconstrained M2 gets `27.78%` causal vs. M3's `26.84%`).
   - Under a **matched `25%` total event-masking cap** (`R_ev = 0.25 · B`, remaining `75%` always random non-event tokens): **strong, clean contrast** (`20.23%` causal in M3 vs. `12.27%` in M2 = **`+7.96 pp` / `1.65×`** at identical `24.86%` total event-token masking).
4. **Which input length balances causal context coverage and computational cost?**  
   **`L = 512` (`O = 0%`) is strongly recommended.** It recovers **`98.31%`** of unique causal relations (`97.63%` cross-sentence) in only `2,988` windows (`1.14` windows/doc), vs. `85.50%` at `L=256` (`4,614` windows) and `63.79%` at `L=128` (`8,155` windows). *Provisional compute caveat:* GPU throughput and memory footprint were not benchmarked in Stage 1; because DistilRoBERTa has 6 layers and median doc length is only 281 subwords (allowing dynamic batch padding), `L=512` is expected to remain lightweight, with `L=256` as a verified fallback if hardware memory is severely constrained.
5. **Is overlapping windowing justified?**  
   **No at `L = 512`.** Adding `25%` overlap increases unique relation recovery by only `+0.65 pp` (`98.31% → 98.96%`) while duplicating `+5.7%` of tokens exclusively in long documents (a frequency-weighting confound). Overlap (`25%`) would only be justified if forced down to `L = 256` (`+4.17 pp` recovery for `+17.1%` exposure) or `L = 128` (`+7.21 pp` for `+25.8%` exposure).
6. **How should causal and generic event-mask budgets be matched in Stage 2?**  
   **Cap total event-trigger masking identically at `R_ev = round_half_up(0.25 * B)` across M2, M3, and M4**, allocating the remaining `B − F_ev` (~75% of MLM budget) strictly to **random non-event tokens**. Inside `R_ev`: M2 samples uniformly from all complete event triggers; M3 prioritizes complete causal triggers and falls back to other complete event triggers *only* for causal shortfall within `R_ev` (and to random tokens only if total event tokens `< R_ev`). This guarantees matched total MLM rate (`15%`) AND matched total event-trigger masking (`~24.9%` of `B`) across M2, M3, and M4 while maximizing causal-vs-generic contrast.
7. **How should shuffled causal participation labels (`M4`) be constructed?**  
   Recommend **document-level event-level shuffling** (preserving `k_ev` per doc and propagating to all coreferential mentions) **as primary M4**, because it faithfully mirrors the event-level causal ontology of MAVEN-ERE and preserves coreference consistency. Its tiny `-1.69%` subword capacity shift is fully neutralized under the matched `R_ev = 0.25 · B` cap (since any shortfall within `R_ev` falls back to other events, keeping total event masking identical to M3!). Document the trade-off vs. mention-level shuffling (`+0.40%` subword shift, breaks coreference chains) and report M4's inherent `~57.5%` overlap with true causal mentions.
8. **What annotation characteristics or data limitations threaten validity?**  
   - **`PRECONDITION` dominance (`81.1%` vs. `18.9%` `CAUSE`):** M3 is predominantly guided by `PRECONDITION` participation; downstream evaluation in Stage 2 should report both combined causal F1 and stratified `CAUSE` vs. `PRECONDITION` F1.
   - **Small pretraining corpus (`~861K` subwords / `2,988` windows):** Intermediate MLM on only ~0.86M tokens risks overfitting or small effect sizes; multi-seed runs and careful epoch/LR tuning on `internal_dev` will be essential.
   - **High M4 random label overlap (`~57.5%`):** Reduces statistical power for M3 vs. M4; optionally logging an auxiliary non-causal-only ("anti-causal") diagnostic can help bound sensitivity without altering M4's scientific definition.
9. **What should remain unchanged vs. modified from the original proposal?**  
   - **Unchanged:** Central research question, 5 experimental conditions (`M0–M4`), primary `M3 vs. M2` comparison and `M3 vs. M4` control, `distilroberta-base` encoder, `15%` overall MLM rate, binary causal participation without directional MLM labels, leakage-safe 90/10 + official valid split protocol.
   - **Modified (evidence-driven):** (a) Replace the unattainable `50%` causal allocation + unconstrained other-event fill with a **matched `25%` event-trigger budget cap** (`R_ev = 0.25 · B`) and random non-event fill for the remaining `75%`, preventing M2/M3 collapse; (b) adopt **`L = 512, O = 0%`** with whole-trigger span masking; (c) preserve event-level shuffling for M4 under the matched `R_ev` budget.

---

## F. Risks and Blockers

- **No blocking Stage 1 technical errors:** All raw data verified, 0 parsing issues, 0 alignment issues, 12/12 tests passing.
- **Experimental Risk 1 (M2/M3 Collapse if Uncapped):** Using unconstrained event-fill in Stage 2 would make M2 and M3 nearly identical (`97.4%` of `L=512` windows have `A_ev ≤ B`). *Mitigation:* Enforce the matched `25%` event-budget cap `R_ev = 0.25 · B`.
- **Experimental Risk 2 (Modest Corpus Scale & M4 Noise Floor):** 861K subwords is small for intermediate MLM, and M4 shares ~57.5% of designated mentions with M3 by chance. *Mitigation:* Evaluate across multiple random seeds (≥3) on `internal_dev` before touching `held_out_eval`, and track realized masking logs per epoch.
- **Experimental Risk 3 (Provisional Compute Estimate):** Stage 1 ran on CPU without PyTorch GPU benchmarking; `L=512` training time remains provisional until Stage 2 hardware profiling.

---

## G. Recommended Stage 2 Design (Blueprint — Not Implemented Yet)

Using the canonical `L=512, O=0%` window representations (`2,988` train windows, `train_windows_L512_O00.jsonl`) with whole-trigger span masking, dynamic batch padding, `15%` MLM rate (`B = round_half_up(0.15 * E)`), and matched event-masking cap `R_ev = round_half_up(0.25 * B)`:

- **`M0` (No Intermediate MLM):** Directly fine-tune `distilroberta-base` on downstream directional event causality identification.
- **`M1` (Random MLM):** Mask `B` tokens uniformly at random from `eligible_positions` (standard 80/10/10 BERT/RoBERTa corruption).
- **`M2` (Generic Event-Aware MLM):** Select complete event-trigger spans uniformly at random up to budget `R_ev` (≈25% of `B`); fill remaining `B − F_ev` strictly from random non-event eligible tokens.
- **`M3` (Causal-Participant-Guided MLM):** First select complete *causal-participant* trigger spans up to `R_ev`; if causal tokens `< R_ev`, fill causal shortfall from *other* complete event-trigger spans up to `R_ev`; fill remaining `B − F_ev` strictly from random non-event eligible tokens.
- **`M4` (Shuffled Causal-Participant Control):** Before each epoch (or fixed per seed), shuffle causal-participant labels across events within each document preserving `k_ev` (propagating to mentions), then apply the exact M3 masking procedure under the same `R_ev` cap.
- **Stage 2 Instrumentation:** Log realized per-epoch shares of masked tokens that are (i) causal triggers, (ii) non-causal event triggers, and (iii) non-event tokens across M1–M4 to verify that M2, M3, and M4 match total event-masking (~24.9% of `B`) while achieving the predicted causal separation (`M3 ≈ 20.2%` vs. `M2 ≈ 12.3%` vs. `M1 ≈ 4.2%`).

---

## H. Progress Report Summary (Instructor's Five Questions)

1. **What did you complete or learn?**  
   We acquired and verified official MAVEN-ERE v1.0 (4,480 docs; 0 parse/alignment errors across 3,623 annotated docs), built a reusable Stage 1 preprocessing, `distilroberta-base` fast-tokenizer alignment, and deterministic windowing pipeline with leakage-safe splits (2,622 train / 291 internal dev / 710 held-out eval), and ran a comprehensive empirical feasibility audit on the training partition. Most importantly, we learned two decisive facts about MAVEN-ERE: (i) causal triggers comprise only `4.19%` of subwords (`49.50%` of the `8.47%` event-trigger subwords), making a `50%` causal share of a `15%` MLM budget unattainable in `88.5%` of `L=512` windows; and (ii) `97.4%` of `L=512` windows have fewer total event tokens than the `15%` MLM budget, meaning naive event-fill makes M2 and M3 nearly identical.

2. **What evidence do you have?**  
   All measurements are backed by executed code (`scripts/prepare_data.py`, `scripts/run_coverage_audit.py`), `12/12` passing unit and real-data integration tests (`pytest`), machine-readable audit tables (`dataset_statistics.csv`, `window_coverage.csv`, `masking_feasibility.csv`, `shuffled_control_analysis.csv`), 4 verified real aligned examples (`annotation_examples.json`), and 6 publication-ready figures (`reports/stage1/figures/`). At `L=512, O=0%`, `98.31%` of 32,811 unique causal relations (`97.63%` cross-sentence) fall within a common window; capping total event masking at `25%` of the MLM budget achieves identical `24.86%` total event masking while separating M3 (`20.23%` causal) from M2 (`12.27%` causal, a `1.65×` gain) and M1 (`4.19%`).

3. **What changed from the original plan, and why?**  
   While preserving the research question, `M0–M4` conditions, `distilroberta-base`, and `15%` MLM rate, two evidence-driven adjustments are required: (i) **reduce the causal/event masking cap from `50%` to `25%` of the MLM budget (`R_ev = 0.25 · B`) and fill the remaining `75%` strictly with random non-event tokens** across M2/M3/M4—because the original `50%` target hits fallback in `88.5%` of windows and unconstrained other-event fill causes M2 and M3 to collapse (`27.78%` vs. `26.84%`); and (ii) **commit to `L=512` without window overlap (`O=0%`)**, since it captures `98.31%` of causal relations in 1.14 windows/doc while 25% overlap adds only `+0.65 pp` at `+5.7%` duplicated token exposure.

4. **What will you do next?**  
   Implement Stage 2: (i) build and unit-test the custom Hugging Face MLM data collators for `M1–M4` using the Stage 1 `L=512, O=0%` window pipeline with whole-trigger span masking and matched `25%` event-budget capping; (ii) verify realized token-masking distributions before training; (iii) run intermediate MLM pre-training for `M1–M4` on `train` (monitoring `internal_dev`); and (iv) fine-tune and evaluate `M0–M4` on directional event causality identification (`CAUSE` and `PRECONDITION`, reporting overall and per-relation F1 across multiple seeds).

5. **What risk or blocker remains?**  
   No Stage 1 technical blockers remain. Three methodological/engineering risks must be managed in Stage 2: (i) MAVEN-ERE's `train` split has only `861,601` subwords (`2,988` `L=512` windows), so intermediate MLM gains may be sensitive to hyperparameters and require multi-seed evaluation; (ii) because ~50% of events per document are causal, document-level shuffled control `M4` retains `~57.5%` overlap with true causal mentions by chance, limiting M3-vs-M4 statistical power; and (iii) `81.1%` of causal relations are `PRECONDITION` vs. `18.9%` `CAUSE`, requiring stratified downstream reporting alongside GPU throughput validation for `L=512`.
