# Stage 3 Report — Downstream Event-Causality Dataset and Evaluation Pipeline

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Central Research Question:** Does causal-relation-guided masking improve downstream event causality identification beyond generic event-aware masking under the same training data and masking budget?  
**Downstream Protocol:** Binary directional event-causality identification (`CAUSE ∪ PRECONDITION → 1`, else `0`), `distilroberta-base` fast tokenizer, `L = 512`, `0%` window overlap, complete trigger spans only, unique directed document-level event-pair evaluation (`mean_logit → sigmoid` primary; unreachable gold positives retained in the denominator as false negatives).  
**Scope:** Stage 3 only — frozen downstream dataset construction, empirical class-imbalance & coverage analysis, reusable PyTorch dataset & dynamic-padding collator, event-level evaluation & bootstrap infrastructure, and non-neural sanity baselines on `internal_dev` (`held_out_eval` labels untouched; no Transformer training implemented).

---

## A. Implementation

### 1. Verified MAVEN-ERE Annotation Semantics & Protocol Alignment
Direct inspection of `THU-KEG/MAVEN-ERE/evaluate.py`, `causal/src/data.py`, and the parsed `train`/`internal_dev` splits verified:
- **Event-level directional graph:** `causal_relations` (`CAUSE`, `PRECONDITION`) are annotated strictly between **event IDs** (coreference chains) as `[source_event_id, target_event_id]`. Across `train` (`32,811` relations) and `internal_dev` (`3,505` relations), there are **`0`** self-loops, **`0`** dual-labeled (`CAUSE + PRECONDITION`) ordered pairs, and **`0`** symmetric `(A→B, B→A)` pairs.
- **Differences from official MAVEN-ERE benchmark evaluation:** Official `evaluate.py` expands event relations into all ordered mention pairs (including same-event pairs as `NONE`) and computes 3-class (`PRECONDITION`, `CAUSE`) micro-F1 at the mention-pair level. Our downstream protocol preserves MAVEN-ERE's exact gold directions and never infers transitive edges, while making three controlled methodological refinements tailored to our binary causal-identification question:
  1. **Binary directional target:** `CAUSE` and `PRECONDITION` map to label `1` (retaining `relation_types` separately for stratified recall); unannotated pairs map to benchmark negative label `0` (acknowledging that unannotated pairs are benchmark negatives rather than proof of real-world non-causality). Any dual-labeled pair (verified via synthetic tests) is counted once in binary classification.
  2. **Exclusion of self-pairs and within-event pairs:** Candidate pairs `(m_i, m_j)` require `m_i ≠ m_j` AND `event_id(m_i) ≠ event_id(m_j)`.
  3. **Primary document-level event-pair evaluation:** Mention-pair logits are aggregated to unique directed `(doc_id, src_event_id, tgt_event_id)` pairs via arithmetic mean of logits followed by sigmoid (`mean_logit`, primary; `max_logit` supported as secondary diagnostic), ensuring multi-mention chains are not over-weighted `|E_1| × |E_2|` times. Mention-level metrics are computed separately as diagnostics.

### 2. Frozen Downstream Dataset, Leakage Isolation, and PyTorch Collator
- **Dataset Builder (`src/downstream_dataset.py`, `scripts/prepare_downstream_data.py`):** Reuses Stage 1's `align_documents` and `build_corpus_windows` (`L=512, O=0%`, complete triggers only) across all three disjoint splits (`train`: 2,622 docs; `internal_dev`: 291 docs; `held_out_eval`: 710 docs). Saves **strictly separated files** under [`data/processed/downstream/`](file:///home/kubra/cmpe586/data/processed/downstream/manifest.json) with SHA-256 checksums:
  - `{split}_windows.jsonl`: model-facing unmasked `input_ids`, `attention_mask`, `mention_spans`, `pair_src_idx`, `pair_tgt_idx`, and stable IDs — **zero** causal participation labels, relation types, event types, or shuffled labels.
  - `{split}_labels.jsonl`: separated supervision labels (`pair_labels`) and offline diagnostic metadata (distances, relation types).
  - `{split}_gold_event_pairs.jsonl`: complete document-level gold event pairs including unreachable cross-window relations.
  - `held_out_eval` was mechanically preprocessed using the frozen protocol and checked strictly for structural integrity (`0` self-pairs, `0` same-event pairs, `0` duplicate pair IDs, `0` span-bound violations); its labels were never inspected, audited, or used for any decision.
- **Window-Level PyTorch Dataset & Collator (`src/downstream_collator.py`):** Each dataset item is one unmasked input window (encoded **once** by DistilRoBERTa-base in Stage 4 rather than duplicating sequences per pair). `DownstreamCausalityCollator` dynamically pads `input_ids`/`attention_mask`, `mention_spans`/`mention_mask` `(B, M_max, 2)`, and `pair_src_idx`/`pair_tgt_idx`/`pair_mask`/`pair_labels` `(B, P_max)` (padded labels = `-100`, empty-pair windows handled cleanly with `pair_mask = False`), storing evaluation IDs out-of-band on `last_batch_metadata`.
- **Evaluation Module (`src/evaluation.py`):** Implements order-invariant event-level aggregation (`mean_logit` & `max_logit`), end-to-end vs. candidate-restricted metrics (Precision, Recall, Positive F1 [primary], Macro F1, confusion matrix, tie-aware step-wise Average Precision / PR-AUC matching `scikit-learn`'s convention), stratified positive recall (`CAUSE`, `PRECONDITION`, within-sentence vs. cross-sentence, distance buckets, single- vs. multi-mention pairs — never relation-specific P/F1), dev-only threshold selection (programmatically forbidding `held_out_eval`), and document-level paired bootstrap confidence intervals (`paired_bootstrap_event_f1`).

---

## B. Quantitative Findings (`train` and `internal_dev` Only)

All measured tables are archived in [`pair_statistics.csv`](file:///home/kubra/cmpe586/reports/stage3/pair_statistics.csv), [`candidate_coverage.csv`](file:///home/kubra/cmpe586/reports/stage3/candidate_coverage.csv), and [`summary.json`](file:///home/kubra/cmpe586/reports/stage3/summary.json).

### 1. Downstream Dataset Statistics & Class Imbalance

| Metric | `train` (2,622 Docs) | `internal_dev` (291 Docs) |
| :--- | ---: | ---: |
| Input windows (`L=512, O=0%`) | 2,988 | 322 |
| Complete eligible mentions / unique events | 66,740 / 61,345 | 7,196 / 6,636 |
| **Ordered mention-level candidate pairs** | **1,916,910** | **199,734** |
| — Positive mention pairs (`CAUSE` / `PRECOND` / dual) | 47,129 (12,750 / 34,379 / 0) | 4,745 (1,027 / 3,718 / 0) |
| — Negative mention pairs | 1,869,781 | 194,989 |
| — Mention-level positive prevalence / Neg:Pos ratio | **2.46%** (**39.67 : 1**) | **2.38%** (**41.09 : 1**) |
| **Unique ordered event-level candidate pairs** | **1,633,206** | **171,998** |
| — Reachable positive / negative event pairs | 32,257 / 1,600,949 | 3,452 / 168,546 |
| — Event-level positive prevalence / Neg:Pos ratio | **1.98%** (**49.63 : 1**) | **2.01%** (**48.83 : 1**) |
| Candidate pairs per window: mean ± SD / median / P95 / max | 641.5 ± 741.7 / 376 / 2,241 / 5,180 | 620.3 ± 679.5 / 373 / 2,033 / 4,544 |
| Windows with 0 eligible pairs / 0 positive pairs | 53 (1.77%) / 239 (8.00%) | 3 (0.93%) / 15 (4.66%) |
| Coreference expansion (`pos mention pairs / reachable gold events`) | **1.461×** (14.75% multi-pair; max 30) | **1.375×** (14.02% multi-pair; max 28) |
| Top 5% / 10% docs share of all pairs (of positive pairs) | 22.6% / 37.2% (27.3% / 40.7%) | 22.9% / 36.9% (26.2% / 39.4%) |

### 2. Candidate Coverage, Unreachable Gold Positives, and Distance/Order Structure

| Coverage / Structural Metric | `train` | `internal_dev` |
| :--- | ---: | ---: |
| Total gold event-level causal pairs (`CAUSE` / `PRECOND` / dual) | 32,811 (6,197 / 26,614 / 0) | 3,505 (600 / 2,905 / 0) |
| Reachable gold event pairs / **Unreachable gold positives** | 32,257 / **554** | 3,452 / **53** |
| Unreachable reasons: `cross_window_split` / `endpoint_partial_only` | 553 / 1 | 53 / 0 |
| **Candidate coverage (= End-to-End Recall Ceiling)** | **98.31%** (exact match to Stage 1) | **98.49%** |
| Stratified coverage: `CAUSE` / `PRECONDITION` | 97.66% / 98.46% | 97.50% / 98.69% |
| Stratified coverage: Within-Sentence / Cross-Sentence | 99.45% / 97.63% | 99.68% / 97.82% |
| Stratified coverage: Single-Mention / Multi-Mention Event Pairs | 98.33% / 98.19% | 98.27% / 99.80% |
| Gold within-sentence vs. cross-sentence split | 37.62% / 62.38% | 36.01% / 63.99% |
| Subword distance (med / mean): Positive vs. Negative pairs | **56 / 94.0** vs. **105 / 129.1** | **51 / 89.5** vs. **100 / 124.0** |
| Sentence distance (med / mean): Positive vs. Negative pairs | **2 / 3.32** vs. **4 / 4.42** | **2 / 3.27** vs. **3 / 4.26** |
| Forward text-order share (`src` precedes `tgt`): Pos (`CAUSE`/`PRE`) vs. Neg | **82.6%** (76.6% / 84.8%) vs. **49.2%** | **82.8%** (76.3% / 84.5%) vs. **49.2%** |

![Class Imbalance and Pairs per Window](file:///home/kubra/cmpe586/reports/stage3/figures/fig1_class_imbalance.png)
*Figure 1 ([PNG](file:///home/kubra/cmpe586/reports/stage3/figures/fig1_class_imbalance.png) / [PDF](file:///home/kubra/cmpe586/reports/stage3/figures/fig1_class_imbalance.pdf)): Positive-class prevalence (~2.0–2.5%, 40–50:1 imbalance) and candidate pairs per window distribution.*

![Pair Distance Distributions](file:///home/kubra/cmpe586/reports/stage3/figures/fig2_pair_distances.png)
*Figure 2 ([PNG](file:///home/kubra/cmpe586/reports/stage3/figures/fig2_pair_distances.png) / [PDF](file:///home/kubra/cmpe586/reports/stage3/figures/fig2_pair_distances.pdf)): Positive vs. negative subword and sentence distance distributions on `train`.*

![CAUSE vs PRECONDITION and Text-Order Asymmetry](file:///home/kubra/cmpe586/reports/stage3/figures/fig3_cause_vs_precondition.png)
*Figure 3 ([PNG](file:///home/kubra/cmpe586/reports/stage3/figures/fig3_cause_vs_precondition.png) / [PDF](file:///home/kubra/cmpe586/reports/stage3/figures/fig3_cause_vs_precondition.pdf)): `CAUSE` vs. `PRECONDITION` composition and strong forward text-order asymmetry (`82.6%` positive vs. `49.2%` negative).*

![Mention vs Event Counts and Recall Ceiling](file:///home/kubra/cmpe586/reports/stage3/figures/fig4_mention_vs_event_coverage.png)
*Figure 4 ([PNG](file:///home/kubra/cmpe586/reports/stage3/figures/fig4_mention_vs_event_coverage.png) / [PDF](file:///home/kubra/cmpe586/reports/stage3/figures/fig4_mention_vs_event_coverage.pdf)): Coreference expansion from gold event pairs to mention pairs and stratified end-to-end recall ceilings.*

---

## C. Non-Neural Sanity-Check Baseline Results (`internal_dev` Only)

All baselines were evaluated strictly on `internal_dev` (`3,505` gold event pairs: `3,452` reachable + `53` unreachable; `168,546` reachable negative event pairs; `199,734` mention pairs). Baseline 3 (`LogReg Dist+Ord`) was fitted exclusively on `train` using only 9 inference-time positional features (`is_forward`, `same_sentence`, `log1p_abs_token_dist`, `log1p_abs_sent_dist`, `signed_sent_dist_clipped`, `src_rel_pos`, `tgt_rel_pos`, `src_trigger_len`, `tgt_trigger_len` — zero causal or gold-derived features).

| Baseline (`internal_dev`) | Agg / Thr | E2E Prec | E2E Rec | **E2E F1** | Macro F1 | E2E AP | Confusion (TP / FP / FN [Unreach] / TN) | Cand F1 | Mention F1 | Stratified E2E Recall (CAUSE / PRE / Within / Cross / Multi-M) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| Always-Negative | mean / 0.50 | 0.00% | 0.00% | **0.00%** | 49.49% | 1.98% | 0 / 0 / 3,505 [53] / 168,546 | 0.00% | 0.00% | 0.0 / 0.0 / 0.0 / 0.0 / 0.0% |
| Always-Positive (Reachable) | mean / 0.50 | 2.01% | **98.49%** | **3.93%** | 1.97% | 1.98% | 3,452 / 168,546 / 53 [53] / 0 | 3.94% | 4.64% | 97.5 / 98.7 / 99.7 / 97.8 / 99.8% |
| LogReg Dist+Ord (default) | mean / 0.50 | 4.37% | 85.31% | **8.31%** | 42.03% | **8.07%** | 2,990 / 65,458 / 515 [53] / 103,088 | 8.32% | 8.91% | 81.8 / 86.0 / 94.4 / 80.2 / 65.9% |
| LogReg Dist+Ord (dev-tuned) | mean / 0.75 | 11.68% | 26.48% | **16.21%** | 56.67% | **8.07%** | 928 / 7,014 / 2,577 [53] / 161,532 | 16.29% | 14.56% | 31.3 / 25.5 / **69.1** / **2.5** / 6.0% |
| LogReg Dist+Ord (`max_logit` diag) | max / 0.50 | 4.33% | 89.39% | 8.27% | 41.18% | 8.07% | 3,133 / 69,141 / 372 [53] / 99,405 | 8.27% | 8.91% | 92.5 / 88.7 / 97.3 / 84.9 / 94.4% |

**Interpretation:**
- Always-Negative confirms Macro F1 (`49.49%`) is misleading under 50:1 imbalance, validating **Positive F1** as primary metric.
- Always-Positive hits the exact end-to-end recall ceiling (`98.49%`, with `53` unreachable gold positives counted as `FN`) at `3.93%` F1.
- Distance + forward order alone lifts PR-AUC by `4.1×` (`1.98% → 8.07%`) and F1 to `16.21%` at dev-tuned threshold `0.75` (learned weights confirm strong forward-order preference `+0.58`, short token distance `-0.59`, and early-source/late-target position `-0.83 / +0.54`), but collapses to **`2.5%` cross-sentence recall** at high precision. This proves the task requires genuine contextual representations (`M0–M4`), not positional heuristics.
- Comparing `mean_logit` vs. `max_logit` at `thr=0.50` highlights an insightful property: `max_logit` raises multi-mention recall (`65.9% → 94.4%`) at the cost of `+3,683` additional false positives (`8.27%` vs. `8.31%` F1). Keeping `mean_logit` as primary avoids optimistic multi-mention inflation.
- Dry-run verification of `paired_bootstrap_event_f1` (`1,000` document resamples on `internal_dev`, sanity check between `LogReg` and `Always-Positive` ONLY — not neural models) returned `ΔF1 = +12.28 pp`, 95% CI `[+10.91, +13.69] pp`, `p < 0.001`.

![Internal-Dev Sanity Baselines](file:///home/kubra/cmpe586/reports/stage3/figures/fig5_sanity_baselines.png)
*Figure 5 ([PNG](file:///home/kubra/cmpe586/reports/stage3/figures/fig5_sanity_baselines.png) / [PDF](file:///home/kubra/cmpe586/reports/stage3/figures/fig5_sanity_baselines.pdf)): End-to-end event-level sanity baseline scores and stratified recall on `internal_dev`.*

---

## D. Verification, Real Examples, Throughput, and Reproducibility

### 1. Automated Tests (Stages 1–3)
Executed `PYTHONPATH=. .venv/bin/pytest -v tests/` — **`33 passed, 0 failed in 13.33 s`**:
- Stage 1 (12 tests) & Stage 2 (11 tests): all preserved and passing unchanged.
- Stage 3 (10 new tests):
  - `tests/test_downstream_dataset.py` (4 tests): directional positive/reverse-negative labels, coreference propagation, no self/within-event pairs, dual-label binary deduplication, partial boundary-trigger exclusion, cross-window unreachable reasons, reproducibility, zero label leakage in model-facing JSONLs, and real MAVEN-ERE integration.
  - `tests/test_downstream_collator.py` (3 tests): dynamic sequence/mention/pair padding, `-100` padded labels, empty-pair windows & all-empty batches, inference mode without labels, and pair-memory estimator.
  - `tests/test_evaluation.py` (3 tests): hand-calculated exact P/R/F1/AP/confusion matrices, unreachable gold-positive false negatives even at `threshold=0.0`, bitwise candidate-order invariance, `mean_logit` vs. `max_logit`, `held_out_eval` threshold-tuning guard, and synthetic paired document-level bootstrap CI.

### 2. Curated Real MAVEN-ERE Examples (`downstream_examples.json`)
Archived in [`reports/stage3/downstream_examples.json`](file:///home/kubra/cmpe586/reports/stage3/downstream_examples.json) (all from `train`):
1. **Positive Directional + Reverse Negative (`Death of Nelson Mandela`, `002383d0bd75b37bc168e24ec3b5dac3`):** Within-sentence `CAUSE` pair `infection → died` (`label=1`, `token_distance=-12`, backward order!) paired with its exact reverse candidate `died → infection` (`label=0`, `token_distance=+12`).
2. **Cross-Sentence Relation (`Death of Nelson Mandela`):** `died` (sent 0) `→ announced` (sent 2), `PRECONDITION`, `abs_token_distance=49`, recovered in single `L=512` window.
3. **Coreferential Mentions → Single Event Relation (`Hurricane Alex (2004)`, `01f90dc45de4c6316da72483ec7dd744`):** `src=['storm', 'hurricane', 'hurricane']` (`3` mentions) `→ tgt=['flooding', 'flooding']` (`2` mentions) generates `6` mention-level `CAUSE` pairs that aggregate into **1** document-level event pair.
4. **Unreachable Gold Causal Relation (`1928 Okeechobee hurricane`, `012254f95989642b785705ee7210431c`):** `developed` (sent 1, window 0 `[0, 510)`) `→ made` (sent 19, window 1 `[510, 588)`), `sentence_distance=18`, `subword_distance=464`, `unreachable_reason="cross_window_split"` (counted as a mandatory FN in end-to-end evaluation).

### 3. Storage, CPU Collator Throughput, and Pair-Head Memory Footprint
- **Dataset generation runtime:** `37.98 s` total (`train`: `26.47 s`, `internal_dev`: `3.72 s`, `held_out_eval`: `6.23 s`).
- **Storage sizes (JSONL):** `train` = `702.3 MB` (`398.4` windows + `289.8` labels + `14.1` gold); `internal_dev` = `73.3 MB`; `held_out_eval` = `181.3 MB`. Loading all `train` JSONLs takes `6.75 s` on CPU.
- **CPU Collator Throughput & Pair-Head Memory (`train`, `2,988` windows, `hidden_size=768`, `[h_A; h_B]` dim=`1536`):**

| Batch Size | Collator Time (Win/s) | Valid Pairs/Batch (Mean / P95 / Max) | Padded Pairs/Batch (Mean / Max) | Peak Pair-Head Train Mem (FP32 Padded) | Peak Pair-Head Train Mem (FP16 Padded) | Peak Pair-Head Train Mem (FP16 **Valid-Only**) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `4` | 1.40 s (2,128/s) | 2,566 / 5,105 / 9,488 | 5,796 / 20,720 | 364.2 MB | 182.1 MB | **83.4 MB** |
| `8` | 1.33 s (2,249/s) | 5,125 / 8,813 / 13,602 | 15,497 / 41,440 | 728.4 MB | 364.2 MB | **119.5 MB** |
| `16` | 1.55 s (1,922/s) | 10,251 / 15,248 / 19,326 | 39,161 / 82,880 | **1,456.9 MB** | 728.4 MB | **169.9 MB** |

**Key Memory Finding:** Because the densest training window has `5,180` pairs while the median has `376`, scoring padded rectangular `(B, P_max, 1536)` tensors wastes `4.3×` memory (`1.46 GB` at `bs=16, fp32`). **Packing valid pairs only (`pair_mask == True`) plus optional MLP chunking (`chunk_size = 2,048`)** keeps pair-head VRAM under `~120 MB` even when scoring **100% of pairs exhaustively**!

---

## E. Methodological Decisions

1. **Class-Weighted All-Pairs BCE (Primary) vs. Negative Sampling (Fallback):** Retain **all** `1,916,910` ordered training mention pairs using `BCEWithLogitsLoss(pos_weight=...)` (exact train ratio `39.67`; in Stage 4, consider tuning damped weighting such as `sqrt(39.67) ≈ 6.3` vs. `10` vs. `39.7` strictly on `internal_dev`, because uncalibrated `pos_weight=39.7` tends to push default-0.5 precision down until thresholded, as seen in our LogReg baseline!). Deterministic negative sampling (`1:5` retains `14.8%` of pairs = `282,774`; `1:10` retains `27.0%` = `518,419`) is documented only as an identical-across-conditions fallback if exhaustive scoring proves too slow—and **never** used during evaluation.
2. **Simple, Fixed Downstream Classifier Architecture:** Keep the Stage 4 classifier minimal—encode unmasked window once with DistilRoBERTa-base → mean-pool trigger subword spans → concatenate `[h_A; h_B]` → shared 2-layer MLP → binary logit—isolating intermediate MLM gains from classifier-engineering confounds.
3. **Event-Level Mean-Logit Aggregation:** Primary evaluation uses arithmetic mean of mention-pair logits (`mean_logit → sigmoid`) across all windows of each unique document event pair, preventing high-coreference pairs (up to `30` mention pairs) from dominating F1.

---

## F. Remaining Risks

1. **Extreme Class Imbalance (`39.7:1` mention-level, `49.6:1` event-level):** Raw `pos_weight=39.7` causes probability calibration shift (optimal `LogReg` threshold shifted to `0.75`); Stage 4 must tune `pos_weight` and classification threshold strictly on `internal_dev`.
2. **Coreference & Document Skew in Training Loss:** Top 10% of documents supply `40.7%` of positive mention pairs, and `14.75%` of event pairs contribute `>1` mention pair (up to `30×`). Mention-level training slightly up-weights multi-mention chains relative to event-level evaluation.
3. **Unreachable Recall Ceiling (`98.31%` train, `98.49%` dev):** `1.5–1.7%` of gold causal relations span `L=512` boundaries and are permanently unreachable (`53` mandatory FNs on `internal_dev`). Both end-to-end and candidate-restricted F1 will be reported.
4. **Unmeasured GPU Transformer VRAM/Speed:** Stage 3 measured only CPU collator throughput and analytical pair-head memory; actual DistilRoBERTa Transformer activations and training speed on the 6 GB RTX 3060 remain provisional until Stage 4.

---

## G. Recommended Stage 4 Configuration (M0 Neural Baseline on RTX 3060 6 GB / 70 W)

All GPU memory and runtime projections below are **explicitly provisional** until profiled directly on hardware in Stage 4:

- **Two-Mode Diagnostic Strategy (Frozen vs. Fine-Tuned):** Run (1) a fast **frozen-encoder linear/MLP probe** (verifying zero-bug end-to-end gradients and providing a direct representation probe for later `M0–M4` comparison) followed by (2) **end-to-end fine-tuning** of `distilroberta-base` + shared `[h_A; h_B]` MLP head as the primary downstream benchmark.
- **Mixed Precision & Memory Hygiene:** Enable PyTorch AMP `fp16` (`torch.amp.autocast('cuda', dtype=torch.float16)` + `GradScaler`). Score **valid pairs only** (`pair_mask == True`) with **pair-head chunking (`chunk_size = 2048` pairs)** so dense windows (`max 5,180` pairs) never cause VRAM spikes on 6 GB VRAM.
- **Batch Size & Gradient Accumulation:** Start with `batch_size = 4` windows (peak valid pairs `≤ 9,488`, pair-head fp16 `< 85 MB` even without chunking) and `gradient_accumulation_steps = 4` (effective batch size `16` windows ≈ `10,250` candidate pairs per optimizer step). Use length-sorted / bucketed batching during evaluation for fast inference.
- **Optimizer, LR, and Schedule:** AdamW (`weight_decay = 0.01`, linear warmup `10%` + cosine/linear decay), differential learning rates (`lr_encoder = 2e-5`, `lr_head = 1e-4` for fine-tuning; `1e-3` for frozen probe), gradient clipping `1.0`.
- **Imbalance Weighting:** Start with `BCEWithLogitsLoss` comparing `pos_weight ∈ {5.0, 10.0, 39.67}` strictly on `internal_dev` (avoiding extreme gradient variance from raw `39.67` while keeping 100% of pairs deterministic).
- **Duration & Selection:** Train for `5–8` epochs (`~187` optimizer steps/epoch at effective `bs=16`), evaluating on `internal_dev` after each epoch using `evaluate_event_level_predictions(..., aggregation="mean_logit")`. Select the best checkpoint and classification threshold strictly on `internal_dev` end-to-end positive F1 (keep `held_out_eval` locked until all `M0–M4` models are finalized!).

---

## H. Course Progress Report Summary (Instructor's Five Questions)

1. **What did you complete or learn?**  
   We built and verified the complete Stage 3 downstream directional event-causality dataset and evaluation pipeline across all three disjoint splits (`train`: `1,916,910` ordered mention pairs / `32,811` gold event pairs; `internal_dev`: `199,734` pairs / `3,505` gold event pairs; `held_out_eval`: `492,394` pairs, structurally verified with labels locked). We measured severe class imbalance (`2.46%` positive mention pairs, `39.7:1`; `1.98%` event pairs, `49.6:1`), `1.46×` coreference expansion (up to `30` mention pairs per event pair), `82.6%` forward text-order skew on causal pairs, and `98.31%` (`train`) / `98.49%` (`internal_dev`) end-to-end recall ceilings under `L=512, O=0%`.

2. **What evidence do you have?**  
   Frozen downstream datasets with SHA-256 manifest (`data/processed/downstream/manifest.json`), `33/33` passing Stage 1–3 tests (`pytest`, including hand-calculated metric/AP verification, order invariance, unreachable-FN handling, and `held_out_eval` guard), machine-readable CSV/JSON tables (`pair_statistics.csv`, `candidate_coverage.csv`, `baseline_results.csv`, `downstream_examples.json`), 5 publication-ready figures (`reports/stage3/figures/`), CPU collator throughput benchmarks (`1,922–2,249` windows/s), and `internal_dev` non-neural sanity baselines (`Always-Neg`: `0.00%` F1; `Always-Pos`: `3.93%` F1 at `98.49%` recall; `LogReg Dist+Ord`: `8.31%` F1 at `thr=0.50` and `16.21%` F1 at dev-tuned `thr=0.75`, `8.07%` PR-AUC, only `2.5%` cross-sentence recall).

3. **What changed from the original plan, and why?**  
   Nothing changed in the central research question, `M0–M4` conditions, or validated Stage 2 masking policies. Two practical refinements were formalized for Stage 4 based on Stage 3 measurements: (i) **valid-only pair packing + optional MLP pair chunking** (cutting peak pair-head memory by `4.3×` from `1.46 GB` to `<170 MB` at `bs=16` / `<85 MB` at `bs=4` in fp16 for the 6 GB RTX 3060); and (ii) **primary event-level `mean_logit` evaluation with unreachable gold positives retained as false negatives**, preventing coreference chains (`max 30` mention pairs) from distorting F1.

4. **What will you do next?**  
   Proceed to Stage 4: implement the minimal `[h_A; h_B]` DistilRoBERTa-base downstream classifier (`M0`), profile real GPU VRAM/throughput on the RTX 3060 (6 GB, fp16, `bs=4`, grad-accum `4`), run frozen-encoder probing and end-to-end `M0` fine-tuning across seeds, and lock the downstream training recipe on `internal_dev` before running Stage 5 intermediate MLM pre-training (`M1–M4`).

5. **What risk or blocker remains?**  
   No Stage 3 technical blockers remain; the pipeline is fully tested and ready for `M0`. Key risks heading into Stage 4 are: (i) `40–50:1` class imbalance requiring careful `pos_weight` and dev-threshold calibration; (ii) `81%` `PRECONDITION` dominance requiring stratified downstream recall tracking; and (iii) unmeasured GPU training memory/thermal behavior on the 6 GB / 70 W RTX 3060 Laptop GPU at `L=512`.
