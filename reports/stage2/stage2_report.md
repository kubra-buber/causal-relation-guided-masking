# Stage 2 Report — Controlled Masking Policy Implementation and Empirical Validation

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Central Research Question:** Does causal-relation-guided masking improve downstream event causality identification beyond generic event-aware masking under the same training data and masking budget?  
**Primary Configuration:** `distilroberta-base`, `L = 512` (incl. `<s>`, `</s>`), `0%` overlap, `15%` MLM target rate, shared `25%` event-target cap across `M2–M4`, complete-trigger span selection, document-level event-level M4 shuffling, shared RoBERTa 80/10/10 corruption.  
**Scope:** Stage 2 only — controlled masking policy implementation (`M1–M4`), PyTorch/Hugging Face MLM data collator, fixed `internal_dev` MLM evaluation masks, and empirical validation on all `2,988` training windows (`held_out_eval` untouched; no Transformer training or downstream classifier implemented).

---

## A. Implementation

### 1. Decoupled Architecture
Policy selection (`src/masking.py`) is strictly separated from the model-facing PyTorch collator (`src/collator.py`) and offline audit/plotting utilities (`src/stage2_audit.py`, `scripts/run_masking_audit.py`), reusing all Stage 1 parsing, fast-tokenizer alignment, and windowing modules (`src/dataset.py`, `src/tokenization.py`, `src/windowing.py`) without modifying Stage 1 artifacts.

### 2. Shared Feasible Event-Token Quota (`E`) and Exact-DP Complete-Span Selection
For each input window with `N` eligible non-special, non-padding token positions:
- Total MLM prediction-target budget: `B = min(N, round_half_up(0.15 × N))`.
- Nominal event-target cap: `R = min(B, round_half_up(0.25 × B))`.
- **Common feasible event-token quota `E ≤ R` (`compute_common_event_quota`):** Computed as the **largest achievable union size `≤ R`** over subsets of complete event-trigger spans in the window, using **generic event spans only** (strictly independent of true or shuffled causal labels). Complete mentions are grouped into connected overlapping components (in MAVEN-ERE, all components are singletons due to 0 overlaps; overlapping components are enumerated exactly in synthetic edge cases).
- **Exact-DP Selection with Uniform Backward Sampling (`_select_spans_exact_dp`):**
  - **`M1` (Standard Random):** Ignores all event and causal annotations; samples `B` positions uniformly without replacement from all `N` eligible positions.
  - **`M2` (Generic Event-Aware):** Runs exact counting DP (`ways[i][t]`) over generic complete-trigger components and samples **uniformly at random** over all subsets achieving exact unique token count `E`.
  - **`M3` (Causal-Participant-Guided):** Runs exact lexicographic DP `(best_p[i][t], ways_p[i][t])` maximizing covered true causal-participant tokens subject to the hard constraint `total_tokens == E`, breaking ties **uniformly at random** via backward sampling. Unlike greedy selection (which can get trapped below `E` when multi-subword spans do not partition `E`), exact DP guarantees that `M2`, `M3`, and `M4` achieve **identical realized event-token count `E`** on every window.
  - **`M4` (Shuffled Causal-Participant Control):** Runs the exact same DP algorithm as `M3` using document-level event-level shuffled causal labels instead of true causal labels.
- **Non-Event Fill & Partial-Trigger Protection:** For `M2–M4`, the remaining `B − E` positions are sampled without replacement from `non_event_positions = eligible_positions \ (all_event_positions ∪ partial_event_positions)`, explicitly preventing boundary-crossing partial triggers from being silently sampled as non-event tokens. A deterministic shared fallback order (`partial_event_positions` → remaining eligible positions) handles dense synthetic edge cases; on real MAVEN-ERE windows, this rare fallback occurred **`0` times** across all `44,820` realizations.

### 3. Document-Level Event-Level Shuffling (`M4`)
`build_document_shuffled_causal_map` preserves the exact count `k_ev` of causal-participant events in each document (sampled uniformly from sorted document `event_id`s using deterministic BLAKE2b seeding on `(base_seed, "m4_doc_shuffle", doc_id)`). All coreferential mentions of an event inherit the event's shuffled label across all windows and epochs of that document. Degenerate documents (`k_ev = 0` or `k_ev = N_ev`) are preserved naturally without forcing artificial label differences.

### 4. Shared RoBERTa 80/10/10 Corruption & Deterministic RNG
`apply_mlm_corruption` runs identically after target selection for all four conditions: `80%` `<mask>` (`50264`), `10%` random non-special vocabulary token (excluding `{0, 1, 2, 3, 50264}`), `10%` unchanged. Original token IDs are set as labels at **all** `B` selected positions (including random/unchanged targets), and `-100` everywhere else. All RNGs use `hashlib.blake2b` derived from `(base_seed, namespace, doc_id/window_id, exposure_id[, pos])`, eliminating dependence on `PYTHONHASHSEED`, batch ordering, or DataLoader worker count while supporting dynamic masking across epochs (`exposure_id = 0, 1, 2, ...`).

### 5. PyTorch / Hugging Face Data Collator & Fixed `internal_dev` Eval Masks
`CausalGuidedMLMCollator` (`src/collator.py`) accepts `WindowMaskInput`, `DocumentWindow`, or compact JSONL dicts, performs dynamic batch padding (optional `pad_to_multiple_of`), exposes `set_epoch(epoch)` for dynamic masking, stores optional `BatchDiagnostics` out-of-band on `last_batch_diagnostics`, and returns **strictly model-facing tensors** `{"input_ids", "attention_mask", "labels"}`. In addition, `build_fixed_eval_mlm_masks` generated a fixed annotation-independent `internal_dev` MLM mask set (`322` windows, `13,830` targets, `eval_seed=999`) saved to [`data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl`](file:///home/kubra/cmpe586/data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl) with `FixedEvalMLMCollator` so all future models `M0–M4` share identical MLM validation masks.

---

## B. Experimental Validity & Confound Analysis

### 1. Verified Fairness Invariants (44,820 Window Realizations Checked)
Across `2,988` train windows × `3` seeds (`42, 137, 2026`) × `5` realizations per seed:
- Identical original input windows across `M1–M4`: **verified** (`0` discrepancies).
- Total MLM budget (`B`) mismatches across `M1–M4`: **`0 / 44,820`**.
- Realized event-token budget (`E`) mismatches across `M2–M4`: **`0 / 44,820`**.
- Paired non-event background target mismatches across `M2–M4` (`share_non_event_samples=True`): **`0 / 44,820`** (i.e., on every window and exposure, `M2`, `M3`, and `M4` predict the exact same `B − E` background tokens and the exact same count `E` of event tokens, differing **solely** in which `E` complete event triggers are prioritized!).
- Special-token, padding, or duplicate-position violations: **`0 / 44,820`**.
- Annotation independence verified by unit tests: flipping/removing annotations leaves `M1` byte-identical; flipping causal labels leaves `M2` byte-identical; flipping true causal labels given a fixed shuffled map leaves `M4` byte-identical.

### 2. Secondary Confound Diagnostics (`train`, 3 Seeds)

| Method | Selected Trigger Len (Subwords) | Multi-Subword Triggers (%) | Mentions / Win | Distinct Events / Win | Rel. Window Position (Mean / Med) | Event Tok `log10(freq)` | Roles: Src / Tgt / Both / Neither (%) | Rel Cats: CAUSE-only / PRE-only / Both / Neither (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `M1` | 1.011 | 1.06% | 3.14 | 3.06 | 0.5176 / 0.5233 | 1.9706 | 17.9 / 25.8 / 6.3 / 50.0 | 7.9 / 36.1 / 6.0 / 50.0 |
| `M2` | 1.075 | 6.82% | 10.02 | 9.59 | 0.5198 / 0.5274 | 1.9646 | 17.8 / 26.0 / 6.0 / 50.2 | 6.9 / 37.2 / 5.6 / 50.2 |
| `M3` | 1.083 | 7.27% | 9.94 | 9.30 | 0.5193 / 0.5284 | 1.9399 | **30.1 / 41.5 / 9.5 / 19.0** | **11.7 / 60.6 / 8.7 / 19.0** |
| `M4` | 1.088 | 7.78% | 9.90 | 9.40 | 0.5193 / 0.5264 | 1.9590 | 17.6 / 25.8 / 6.1 / 50.5 | 6.8 / 37.1 / 5.5 / 50.5 |

**Confound Takeaways:**
- **Trigger length, mention count, and window position are tightly balanced across `M2–M4`:** Mean selected trigger length differs by only `0.008–0.013` subwords (`1.075` vs. `1.083` vs. `1.088`), distinct mentions/window are `10.02 / 9.94 / 9.90`, and mean relative window positions are virtually identical (`0.5198 / 0.5193 / 0.5193`).
- **Expected domain-intrinsic lexical/event-type shifts:** `M3` exhibits a small event-type distribution shift relative to `M2` (`JSD = 0.0116 bits`) and `M4` (`JSD = 0.0119 bits`), whereas `M2` vs. `M4` are almost identical (`JSD = 0.0004 bits`), alongside a slight lexical frequency shift (`log10 freq = 1.940` vs. `1.965`). This reflects real domain coupling between event semantics (e.g., violent/catastrophic/military events) and causal participation rather than algorithmic bias, and is documented explicitly without introducing artificial matching constraints.
- **Note on `M1` trigger length (`1.011`):** Because `M1` samples individual tokens independently rather than whole spans, a 2-subword trigger has probability `0.15² = 2.25%` of being completely selected, yielding a `86.15%` complete-trigger rate vs. `100.00%` for `M2–M4`.

---

## C. Quantitative Findings (`train`, 2,988 `L=512` Windows, 3 Seeds × 5 Realizations)

All tables are saved in machine-readable CSV/JSON under [`reports/stage2/`](file:///home/kubra/cmpe586/reports/stage2/summary.json).

### 1. Realized Masking Distribution and Comparison to Stage 1 Estimates

| Method | Realized MLM Rate | Event Tokens (%) | True Causal (%) | Stage 1 Est. (Δ pp) | Other Event (%) | Non-Event (%) | Shuffled Partic. (%) | True Causal / Selected Events | Complete Trigger Rate | Event-Cap Fallback Win (Toks) | Causal Fallback Win (Toks) | Corruption 80/10/10 (χ² p) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M1` | 15.029% | 8.44 ± 0.02% | 4.18 ± 0.02% | 4.19% (−0.01) | 4.26% | 91.56% | 4.10% | 49.53% | 86.15% | 5.12% (0.142) | — | 80.03 / 9.98 / 9.99 (0.61) |
| `M2` | 15.029% | **24.86 ± 0.00%** | **12.29 ± 0.00%** | 12.27% (+0.02) | 12.57% | 75.14% | 12.09% | 49.43% | **100.00%** | 5.12% (0.142) | — | 79.98 / 10.02 / 10.00 (0.69) |
| `M3` | 15.029% | **24.86 ± 0.00%** | **20.23 ± 0.00%** | 20.23% (−0.00) | 4.63% | 75.14% | 12.10% | **81.37%** | **100.00%** | 5.12% (0.142) | 43.54% (2.006) | 79.98 / 10.01 / 10.01 (0.86) |
| `M4` | 15.029% | **24.86 ± 0.00%** | **12.26 ± 0.04%** | — | 12.60% | 75.14% | **20.18%** | 49.31% | **100.00%** | 5.12% (0.142) | 44.05% (2.026) | 80.00 / 10.00 / 9.99 (0.84) |

*(Per-window unweighted means [medians] of true causal share: `M1 = 4.20% [3.41%]`, `M2 = 12.28% [12.50%]`, `M3 = 19.90% [24.24%]`, `M4 = 12.23% [12.27%]`; partial-event token selection = `0.0007%` for `M1` and `0.0000%` for `M2–M4`.)*

**Agreement with Stage 1 Estimates:** Every realized corpus-weighted rate matches Stage 1's theoretical predictions within **`±0.02 pp`** (`M1: 4.18% vs. 4.19%`, `M2: 12.29% vs. 12.27%`, `M3: 20.23% vs. 20.23%`, event share `24.86% vs. 24.86%`). The tiny `+0.02 pp` offset in `M2` arises because complete-span uniform DP operates over intact trigger spans (mean `1.075` subwords) rather than independent subword tokens, while `M4`'s shuffled-participant concentration (`20.18%`, `81.19%` of selected events) tracks `M3` (`20.23%`, `81.37%`) closely while keeping *true* causal exposure (`12.26%`) statistically indistinguishable from `M2` (`12.29%`).

![Realized MLM Target Composition](file:///home/kubra/cmpe586/reports/stage2/figures/fig1_target_composition.png)
*Figure 1 ([PNG](file:///home/kubra/cmpe586/reports/stage2/figures/fig1_target_composition.png) / [PDF](file:///home/kubra/cmpe586/reports/stage2/figures/fig1_target_composition.pdf)): Realized target composition for primary controlled policies `M1–M4` versus the legacy uncapped diagnostic.*

![Event Budget Parity](file:///home/kubra/cmpe586/reports/stage2/figures/fig2_event_budget_parity.png)
*Figure 2 ([PNG](file:///home/kubra/cmpe586/reports/stage2/figures/fig2_event_budget_parity.png) / [PDF](file:///home/kubra/cmpe586/reports/stage2/figures/fig2_event_budget_parity.pdf)): Exact realized event-token parity across `M2–M4` (`24.86% ± 0.00%`) and per-window event-target distribution.*

![Causal Enrichment Across Seeds](file:///home/kubra/cmpe586/reports/stage2/figures/fig3_causal_enrichment_seeds.png)
*Figure 3 ([PNG](file:///home/kubra/cmpe586/reports/stage2/figures/fig3_causal_enrichment_seeds.png) / [PDF](file:///home/kubra/cmpe586/reports/stage2/figures/fig3_causal_enrichment_seeds.pdf)): True causal-target enrichment across seeds (`42, 137, 2026`) vs. Stage 1 estimates and causal concentration within selected event targets.*

---

### 2. Masking Contrast, Policy Overlap, and Legacy Uncapped Diagnostic

| Contrast Metric (3 Seeds × 5 Realizations) | Mean ± SD |
| :--- | ---: |
| `M3 − M2` true causal-token gain | **+7.94 ± 0.001 pp** (**1.65×**) |
| `M3 − M4` true causal-token gain | **+7.97 ± 0.035 pp** (**1.65×**) |
| `M4 − M2` true causal-token difference | −0.03 ± 0.035 pp (null control) |
| `M3 / M1` true causal enrichment | **4.84 ± 0.024×** |
| `M2 − M1` event-token gain | **+16.42 ± 0.022 pp** (**2.95×**) |
| Pairwise event-position Jaccard: `M2 vs M3` / `M3 vs M4` / `M2 vs M4` | 0.393 / 0.394 / 0.394 (median 0.333) |
| Windows with identical event selection: `M2 == M3` / `M3 == M4` | 9.32% / 9.37% |
| Windows with meaningful causal-selection opportunity (`E>0, 0<A_c<A_ev, A_ev>E`) | **87.55%** |
| Identical event selection *on opportunity windows*: `M2 == M3` / `M3 == M4` | **0.91%** / **0.96%** |
| **Legacy Uncapped Diagnostic (`M3_unc − M2_unc`)** | **−0.94 pp** (`26.84%` vs. `27.78%`; Jaccard **0.983**; **90.13%** identical!) |

Nearly all `~9.3%` identical-event windows under the 25% cap come from structurally non-contrastive windows (`12.45%` of windows with `A_ev ≤ E`, `0` causal events, or `100%` causal events); on the `87.55%` of windows with genuine selection freedom, `M2` and `M3` collapse on `<1%` of windows!

### 3. Event-Budget Sensitivity Analysis (Train-Only, 3 Seeds × 2 Realizations)

| Shared Event Cap | Realized Event (%) | `M2` Causal (%) | `M3` Causal (%) | `M4` Causal (Shuf %) | `M3 − M2` (Ratio) | `M3 − M4` (Ratio) | Event-Cap Fallback | `M3` Causal Fallback | Identical `M2 == M3` | Mean Jaccard `M2/M3` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `15%` | 15.16% | 7.51% | 13.77% | 7.47% (13.81%) | +6.26 pp (1.83×) | +6.30 pp (1.84×) | 1.0% | 19.4% | 4.6% | 0.237 |
| **`25%` (Primary)** | **24.86%** | **12.31%** | **20.23%** | **12.27% (20.18%)** | **+7.92 pp (1.64×)** | **+7.96 pp (1.65×)** | **5.1%** | **43.5%** | **9.2%** | **0.393** |
| `35%` | 33.76% | 16.66% | 24.13% | 16.64% (23.89%) | +7.48 pp (1.45×) | +7.50 pp (1.45×) | 14.3% | 65.3% | 20.1% | 0.558 |
| `50%` | 44.99% | 22.18% | 26.84% | 22.17% (26.40%) | +4.66 pp (1.21×) | +4.67 pp (1.21×) | 39.1% | 86.2% | 45.8% | 0.782 |

**Sensitivity Verdict:** Retain **`25%`** as the primary event-budget cap. It achieves the **global peak absolute separation** (`+7.92 pp` vs. `M2`, `+7.96 pp` vs. `M4`) while keeping event-cap shortfall low (`5.1%`) and avoiding the heavy collapse seen at `35%` (`20.1%` identical) and `50%` (`45.8%` identical, `86.2%` causal fallback).

![Event Budget Sensitivity](file:///home/kubra/cmpe586/reports/stage2/figures/fig4_event_budget_sensitivity.png)
*Figure 4 ([PNG](file:///home/kubra/cmpe586/reports/stage2/figures/fig4_event_budget_sensitivity.png) / [PDF](file:///home/kubra/cmpe586/reports/stage2/figures/fig4_event_budget_sensitivity.pdf)): Sensitivity of causal enrichment, `M3−M2`/`M3−M4` separation, fallback rates, and policy collapse to the shared event-budget cap.*

![Policy Overlap and Contrast](file:///home/kubra/cmpe586/reports/stage2/figures/fig5_policy_overlap_contrast.png)
*Figure 5 ([PNG](file:///home/kubra/cmpe586/reports/stage2/figures/fig5_policy_overlap_contrast.png) / [PDF](file:///home/kubra/cmpe586/reports/stage2/figures/fig5_policy_overlap_contrast.pdf)): Per-window Jaccard overlap, per-window true causal gain (`M3 − M2`, `M3 − M4`), and causal role shares.*

---

## D. Verification, Side-by-Side Examples, and Runtime

### 1. Automated Tests (Stage 1 + Stage 2)
Executed `PYTHONPATH=. .venv/bin/pytest -v tests/` — **`23 passed, 0 failed in 11.93 s`**:
- Stage 1 suite (12 tests): `test_dataset.py` (4), `test_tokenization.py` (2), `test_windowing.py` (2), `test_coverage.py` (3), `test_integration.py` (1) — all preserved and passing.
- Stage 2 suite (11 tests): `test_masking.py` (8 tests: exact budgets, greedy-trap parity across `M2–M4`, multi-subword & overlapping spans, partial-trigger exclusion, empty/zero-causal/all-causal/insufficient-event edge windows, document-level coreference-consistent shuffling, determinism & dynamic exposures, policy independence, 10,000-target 80/10/10 chi-square verification, and 5-document real MAVEN-ERE integration) and `test_collator.py` (3 tests: dynamic padding, tensor shapes, `-100` labels, zero metadata leakage, `pad_to_multiple_of`, epoch dynamic masking, batch-order invariance, PyTorch `DataLoader`, and `FixedEvalMLMCollator`).

### 2. Curated Real Side-by-Side `M1–M4` Examples (`masking_examples.json`)
Four real MAVEN-ERE training windows showing exact inputs, event triggers, true vs. shuffled labels, selected targets, and corrupted sequences are saved in [`reports/stage2/masking_examples.json`](file:///home/kubra/cmpe586/reports/stage2/masking_examples.json):
1. **Strong Contrast (`Empezar desde Cero Tour 2008`, `seq_len=184`, `B=27, E=7`):** `M1` picks `1` event (`0` causal); `M2` picks `7` events (`2` causal); **`M3` picks `7` events (`5` causal)**; `M4` picks `7` events (`2` true causal, `2` shuffled), with identical `20` non-event background targets across `M2–M4`.
2. **Multi-Subword Complete-Span Contrast (`2000 Sri Lanka cyclone`, `seq_len=302`, `B=45, E=11`):** `M3` selects intact multi-subword causal spans (`['Ġcycl', 'one']`, etc.) reaching `10/11` true causal tokens vs. `3/11` for `M2`, `0/11` for `M4`, and `2/7` for `M1`.
3. **Limited-Event Collapse (`1960 VFL Grand Final`, `seq_len=261`, `B=39, E=7 < R=10`):** Only 7 total event tokens exist; `M2`, `M3`, and `M4` select the exact same 7 event tokens (`5` causal + `2` other) and identical `32` non-event tokens.
4. **Degenerate All-Causal Document (`Hurricane Ignacio (1985)`, `seq_len=150`, `B=22, E=6`):** All events in the document are causal participants (`k_ev = N_ev`); `M2`, `M3`, and `M4` naturally select `6/6` true causal tokens via distinct randomized subsets.

### 3. Hardware Check, Collator Throughput, and Reproducibility
- **Environment:** Python `3.13.12`, `torch==2.15.0+cu132`, `transformers==5.26.0`, CUDA `13.2` verified available (`NVIDIA GeForce RTX 3060 Laptop GPU`, `5,804.3 MB` usable VRAM, `70 W` power cap). All Stage 2 audits ran strictly on CPU.
- **Collator CPU Throughput (`batch_size=16`, `2,988` windows / `187` batches per epoch):**
  - `M1`: `7.43 s` (`402.4 win/s`), peak `0.344 MB`
  - `M2`: `11.03 s` (`270.9 win/s`), peak `0.333 MB`
  - `M3`: `12.22 s` (`244.6 win/s`), peak `0.329 MB`
  - `M4`: `12.16 s` (`245.7 win/s`), peak `0.332 MB`
  - Unsorted dynamic-padding non-pad ratio: `57.21%` (length-grouped batching in training will reduce padding overhead substantially).
- **Reproducibility:** Full audit (`scripts/run_masking_audit.py --config configs/stage2.yaml`) completed in `268.93 s` (`134.40 s` primary audit + `74.54 s` sensitivity audit) with `0` unresolved errors (logged in [`execution_log.json`](file:///home/kubra/cmpe586/reports/stage2/execution_log.json)).

---

## E. Original Plan Revisions: Confirmed vs. Provisional

- **Confirmed Revision (Empirically Proven):** Replacing the original uncapped 50% causal allocation with the **shared `25%` event-target cap** (`R_ev = 0.25 × B`) is empirically validated. Our legacy uncapped diagnostic directly reproduced the collapse: uncapped `M2` and `M3` agreed on **`90.13%`** of windows (mean Jaccard **`0.983`**), and uncapped `M3` actually received **`−0.94 pp` fewer** causal targets than uncapped `M2` (`26.84%` vs. `27.78%`). Under the shared `25%` cap, `M2`, `M3`, and `M4` maintain exact `24.86%` event-target parity while delivering `+7.94 pp` (`1.65×`) causal separation over `M2` and `+7.97 pp` (`1.65×`) over `M4`.
- **Provisional Decision (Pending Training Pilot):** `L = 512` (`O = 0%`) remains **provisional** with respect to RTX 3060 6 GB Laptop GPU VRAM and thermal/throughput constraints. Actual `fp16`/gradient-accumulation throughput and VRAM footprint at `L = 512` (with `L = 256` as fallback if needed) will be measured in the training pilot before full multi-seed runs.

---

## F. Remaining Risks

1. **Modest MLM Pretraining Corpus Size (`861,601` subwords / `2,988` windows):** Intermediate MLM on ~0.86M tokens may yield small downstream effect sizes or sensitivity to learning rate/epochs; multi-seed evaluation (≥3 seeds) and careful early stopping on `internal_dev` will be required.
2. **Event-Type / Lexical Correlation (`JSD = 0.0116`):** `M3` naturally masks causal-heavy event types more frequently than `M2`/`M4`. This is intrinsic to causal participation in MAVEN-ERE, but should be noted when interpreting downstream gains.
3. **`PRECONDITION` Dominance Inside `M3` (`60.6%` PRECONDITION-only vs. `11.7%` CAUSE-only):** Downstream evaluation must report both binary combined causal F1 and stratified `CAUSE` vs. `PRECONDITION` recall/F1.
4. **Unverified GPU Training Cost:** Although PyTorch + CUDA 13.2 are verified on the RTX 3060 (6 GB, 70 W), actual Transformer MLM fine-tuning speed, memory peaks under `L=512`, and thermal stability remain unmeasured until the training pilot.

---

## G. Recommended Stage 3 Design (Downstream Directional Event-Causality Dataset — Blueprint Only)

Before fine-tuning `M0–M4`, Stage 3 should construct a clean, leakage-safe downstream classification dataset from `train_parsed.jsonl`, `internal_dev_parsed.jsonl`, and `held_out_eval_parsed.jsonl`:

1. **Event-Level vs. Mention-Level Supervision & Coreference:** MAVEN-ERE causal relations (`CAUSE`, `PRECONDITION`) are annotated between **event coreference chains**, not individual mentions (`1.088` mentions/event in `train`). Following the official MAVEN-ERE formulation (`causal/src/data.py`), propagate positive directed `(event_i → event_j)` labels to directed mention pairs `(m_i, m_j)` (with `m_i ∈ event_i, m_j ∈ event_j`, `event_i ≠ event_j`), while keeping **evaluation aggregated strictly at the document event-pair level** (e.g., max- or mean-pooling logits across mention pairs for `(event_i, event_j)`) so multi-mention events are not over-counted and predictions match official MAVEN-ERE scoring semantics.
2. **Fixed Candidate Pairs & Window Coverage:** Construct deterministic ordered candidate pairs `(m_i, m_j)` (`i ≠ j`) restricted to mentions co-occurring within the chosen model window (`L=512, O=0%` covers **`98.31%`** of unique causal relations in a common window; the `1.69%` cross-window gold relations must be tracked as **false negatives in end-to-end document-level evaluation** rather than silently dropped from the denominator!).
3. **Class Imbalance & Negative Sampling:** In a document averaging `25.5` mentions (`~625` ordered mention pairs) and `12.5` directed causal relations, positive causal pairs are **`~2–3%`** of all ordered candidate pairs. For **validation and held-out evaluation**, ALWAYS score **100% of candidate pairs** (zero negative subsampling!). For **training**, either train with full-document pair scoring using class-weighted / focal cross-entropy loss (cleanest and avoids sampling variance, feasible on 6 GB VRAM via pairwise bilinear/MLP head over pooled mention representations from a single encoder forward pass per window!) or controlled fixed-ratio negative sampling (e.g., `1:5` or `1:10`) tuned strictly on `internal_dev`.
4. **Input Representation & Leakage Discipline:** Use entity/trigger span pooling (mean-pooling DistilRoBERTa hidden states over each trigger's exact Stage 1 subword span, concatenated with element-wise difference/product `[h_i; h_j; h_i − h_j; h_i ⊙ h_j]` plus distance bucket embedding) so a single encoder pass encodes all mentions in a window. Keep `held_out_eval` locked until all hyperparameters, thresholds, and intermediate-MLM checkpoints are frozen on `internal_dev`, and report macro/binary F1, precision, recall, PR-AUC, and stratified `CAUSE` vs. `PRECONDITION` recall.

---

## H. Course Progress Report Summary (Instructor's Five Questions)

1. **What did you complete or learn?**  
   We implemented and empirically validated all four controlled MLM masking policies (`M1–M4`) plus a reusable PyTorch dynamic-padding MLM data collator and fixed `internal_dev` MLM evaluation mask set (`322` windows) on all `2,988` `L=512` MAVEN-ERE training windows. Using exact-DP complete-span selection, we confirmed that `M2`, `M3`, and `M4` can match total MLM rate (`15.029%`), realized event-token share (`24.86%`), and non-event background targets with **zero** violations across `44,820` window realizations, while achieving a strong, clean causal intervention (`M3 = 20.23%` true causal vs. `M2 = 12.29%` and `M4 = 12.26%`, a `+7.94 pp / 1.65×` gain).

2. **What evidence do you have?**  
   Executed code (`src/masking.py`, `src/collator.py`, `scripts/run_masking_audit.py`), `23/23` passing Stage 1 + Stage 2 tests (`pytest`), zero fairness violations across `44,820` realizations (`3` seeds × `5` realizations), machine-readable tables (`masking_statistics.csv`, `policy_contrast.csv`, `event_budget_sensitivity.csv`), 4 verified real side-by-side `M1–M4` examples (`masking_examples.json`), 5 publication-ready figures (`reports/stage2/figures/`), and CPU collator benchmarks (`245–402` windows/s, `~0.33 MB` peak traced memory).

3. **What changed from the original plan, and why?**  
   We empirically confirmed the Stage 1 revision replacing the uncapped `50%` causal allocation with a **shared `25%` event-target budget cap**. Reproducing the original uncapped `50%` policy directly on the training windows caused `M2` and `M3` to select identical event tokens on `90.13%` of windows (Jaccard `0.983`) with `M3` receiving `−0.94 pp` *fewer* causal targets than `M2`. Our `15%–50%` sensitivity sweep proved that `25%` maximizes `M3 − M2` (`+7.92 pp`) and `M3 − M4` (`+7.96 pp`) separation while limiting event-cap fallback to `5.1%`.

4. **What will you do next?**  
   Proceed to Stage 3: (i) build the leakage-safe downstream directional event-causality candidate-pair dataset and event-level evaluation harness (`train`, `internal_dev`, locked `held_out_eval`), and (ii) run a small GPU pilot on our RTX 3060 Laptop GPU (6 GB VRAM, PyTorch 2.15 + CUDA 13.2 verified) to measure `L=512` intermediate MLM memory/throughput before launching full multi-seed training of `M0–M4`.

5. **What risk or blocker remains?**  
   No Stage 2 technical blockers remain—all fairness, budget, and test criteria are met. Key risks heading into training are: (i) the small intermediate-MLM corpus size (`861K` subwords), requiring multi-seed evaluation to separate signal from noise; (ii) `PRECONDITION` dominance (`60.6%` of `M3` event selections vs. `11.7%` `CAUSE`-only), requiring stratified downstream reporting; and (iii) unmeasured `L=512` GPU training memory/throughput on the 6 GB / 70 W RTX 3060 Laptop GPU (with `L=256` prepared as a fallback if required).
