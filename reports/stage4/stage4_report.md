# Stage 4 Report — M0 Neural Baseline, GPU Profiling, and Downstream Training Protocol

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Repository:** `/home/kubra/cmpe586`  
**Date:** 2026-12-06  
**Status:** Completed (All 41 automated tests across Stages 1–4 passing; `held_out_eval` untouched)

> [!IMPORTANT]
> **Leakage & Scope Statement:** All hyperparameter screening, threshold selection, error analysis, and neural metrics in this report were computed **strictly on `internal_dev`** (`291` documents, `322` windows, `171,998` unique candidate event pairs, `3,505` gold causal event pairs). `held_out_eval` was never loaded or evaluated. No intermediate MLM pre-training (`M1–M4`) was executed in Stage 4; this stage establishes the `M0` pretrained encoder baseline (`distilroberta-base`), verifies real GPU feasibility, and locks the reusable downstream protocol for Stages 5–6.

---

## A. Implementation

Stage 4 implements a minimal, reusable neural event-pair classification pipeline directly on top of the frozen Stage 3 downstream dataset ([manifest.json](file:///home/kubra/cmpe586/data/processed/downstream/manifest.json)) and collator ([src/downstream_collator.py](file:///home/kubra/cmpe586/src/downstream_collator.py)):

- **Architecture ([src/downstream_model.py](file:///home/kubra/cmpe586/src/downstream_model.py)):** `EventCausalityClassifier` pairs the pretrained `distilroberta-base` encoder (`82,118,400` parameters, 6 Transformer layers, hidden size $H = 768$, no MLM head) with a minimal directional pair classifier (`393,729` head parameters; `82,512,129` total):
  1. **Contextual encoding:** Forward pass over `input_ids` and `attention_mask` (`L <= 512`).
  2. **Trigger-span mean pooling (`pool_mentions`):** Vectorized exact average of contextualized subword hidden states across each mention's inclusive `[start, end]` complete trigger span, returning `h_m` of shape `[B, M, 768]` with padded mentions explicitly zeroed.
  3. **Asymmetric directional pair representation:** For each ordered candidate mention pair $(A, B)$ with $A \neq B$ from distinct events, construct $z_{A \to B} = [h_A ; h_B] \in \mathbb{R}^{1536}$ so $(A, B)$ and $(B, A)$ receive distinct representations.
  4. **Minimal 2-layer MLP head:** $\text{Linear}(1536, 256) \to \text{GELU} \to \text{Dropout}(0.1) \to \text{Linear}(256, 1)$, outputting a single scalar logit per ordered mention pair.
- **Valid-only chunked pair scoring (`score_valid_pairs`):** Because MAVEN-ERE windows contain up to `4,340` ordered pairs (`67` mentions), scoring padded `[B, P_max, 1536]` tensors wastes memory and risks OOM. Instead, valid pairs (`pair_mask == True`) are gathered into a compact 1D list and scored in chunks of `pair_chunk_size = 2048` (with optional `pair_head_grad_checkpoint = false`), producing logits numerically identical to full-tensor scoring.
- **Training modes & exact pair-weighted gradient accumulation ([src/downstream_trainer.py](file:///home/kubra/cmpe586/src/downstream_trainer.py)):**
  - **Mode A (Frozen M0 MLP probe):** Freezes all encoder weights (`requires_grad = False`) and enforces `encoder.eval()` before every epoch to disable encoder dropout. To accelerate repeated head training and `pos_weight` screening without changing math, frozen mention embeddings are cached once (`12.21 s` train, `1.25 s` dev) and verified against the full online forward pass (`max |Δlogit| = 2.92e-4`).
  - **Mode B (End-to-End Fine-Tuned M0):** Initialized independently from raw `distilroberta-base` with a freshly randomized MLP head, using AdamW (`weight_decay = 0.01`, linear warmup `10%`, grad clip `1.0`), FP16 mixed precision (`torch.amp`), and differential learning rates (`lr_encoder = 2.0e-5`, `lr_head = 1.0e-3`).
  - **Exact pair-count-aware gradient accumulation:** Because pair counts vary sharply across windows (`0` to `4,340`), standard per-microbatch mean-loss averaging would bias gradients toward sparse windows. Our trainer sums valid-pair losses inside each accumulation cycle and scales each microbatch by $1 / V_{\text{total}}$ (total valid pairs across the effective batch), yielding gradients mathematically identical to an un-accumulated full batch (verified in [tests/test_downstream_training.py](file:///home/kubra/cmpe586/tests/test_downstream_training.py)).
  - **Length-grouped batching (`LengthGroupedBatchSampler`):** Deterministic per-epoch length-bucketed batching with shuffled batch order, reducing padding overhead at `bs = 8` by `11.2×`.
- **Reusable CLIs & plotting:** [scripts/profile_downstream_training.py](file:///home/kubra/cmpe586/scripts/profile_downstream_training.py), [scripts/train_downstream.py](file:///home/kubra/cmpe586/scripts/train_downstream.py), [scripts/evaluate_downstream.py](file:///home/kubra/cmpe586/scripts/evaluate_downstream.py), [src/stage4_plotting.py](file:///home/kubra/cmpe586/src/stage4_plotting.py), and configuration [configs/stage4.yaml](file:///home/kubra/cmpe586/configs/stage4.yaml).

---

## B. GPU Feasibility and Compute Profiling

Profiling was executed on the actual target machine: **NVIDIA GeForce RTX 3060 Laptop GPU** (`5,804.3 MB` usable VRAM, `70 W` power limit), Python `3.13.12`, PyTorch `2.15.0+cu132`, Transformers `5.26.0`, using `distilroberta-base` with full `L = 512` windows, FP16 AMP, and `gradient_checkpointing = false` ([gpu_profiling.csv](file:///home/kubra/cmpe586/reports/stage4/gpu_profiling.csv)).

### 1. Microbatch, Padding, and Dense-Stress Benchmarks

| Microbatch (`bs`) | Batching Mode | Peak Alloc (MB) | Peak Reserv (MB) | Fwd+Bwd (ms) | Opt Step (ms) | Win/s | Pairs/s | Pad Overhead (%) | Temp (°C) | Power (W) | OOM / NaN |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `dynamic_shuffle` | 1,577.5 | 1,706.0 | 23.94 | 31.94 | 17.90 | 13,948 | 0.00% | 55 | 39.8 | 0 / 0 |
| 1 | `length_grouped` | 1,574.7 | 1,714.0 | 22.46 | 31.90 | 18.40 | 12,106 | 0.00% | 56 | 42.2 | 0 / 0 |
| 2 | `dynamic_shuffle` | 1,588.4 | 1,740.0 | 29.77 | 31.90 | 32.43 | 26,702 | 19.83% | 58 | 45.8 | 0 / 0 |
| 2 | `length_grouped` | 1,588.3 | 1,750.0 | 25.92 | 31.77 | 34.67 | 25,553 | 1.13% | 58 | 46.0 | 0 / 0 |
| 4 | `dynamic_shuffle` | 1,600.5 | 1,838.0 | 48.25 | 31.53 | 50.14 | 42,663 | 28.91% | 59 | 64.2 | 0 / 0 |
| 4 | `length_grouped` | 1,591.2 | 1,868.0 | 38.78 | 32.01 | 56.50 | 37,577 | 1.37% | 59 | 55.0 | 0 / 0 |
| 8 | `dynamic_shuffle` | 2,003.2 | 2,290.0 | 97.28 | 31.88 | 61.94 | 50,421 | 34.90% | 60 | 68.6 | 0 / 0 |
| **8** | **`length_grouped` (selected)** | **1,992.7** | **2,098.0** | **53.68** | **32.05** | **93.32** | **45,534** | **3.13%** | **61** | **68.0** | **0 / 0** |
| 4 | `dense_stress` (top-12 dense) | 1,677.2 | 1,906.0 | 66.71 | 31.81 | 40.60 | 170,521 | 0.67% | 58 | 38.0 | 0 / 0 |
| 8 | `dense_stress` (top-24 dense) | 2,251.4 | 2,440.0 | 143.48 | 31.55 | 45.71 | 173,415 | 1.51% | 61 | 52.7 | 0 / 0 |

![GPU Profiling](figures/fig1_gpu_profiling.png)

Key profiling observations:
- **Zero OOMs and ample VRAM headroom:** Even on worst-case dense stress batches (`bs = 8` packing the 24 densest windows in MAVEN-ERE, `173,415 pairs/s`), peak reserved VRAM is `2,440.0 MB` (`42.0%` of `5,804.3 MB`). During full 8-epoch end-to-end training (`bs = 8, grad_accum = 2`), peak VRAM reached `2,435.1 MB` allocated / `2,632.0 MB` reserved (`45.3%` of VRAM), leaving `>3.1 GB` headroom with **zero** gradient checkpointing and **zero** non-finite FP16 skips.
- **Length-grouped batching payoff:** At `bs = 8`, `LengthGroupedBatchSampler` cuts padding from `34.90%` to `3.13%` (`11.2×` reduction) and lifts throughput by `+50.7%` (`61.94 → 93.32 win/s`).
- **Thermal & inference stability:** Full 8-epoch end-to-end GPU temperatures stayed at `66–69°C` (no thermal throttling). Full `internal_dev` evaluation (`322` windows / `199,734` mention pairs, `bs = 8`, FP16) takes `1.46 s` (`1.41–2.01 s` inside training; `1.96 s` standalone checkpoint reload).

### 2. Measured Wall-Clock Times vs. Multi-Run Projections

| Workload | Basis | Duration |
|---|---|---:|
| 1 Frozen M0 run (8 epochs + train/dev mention cache) | **Measured** | **93.53 s (1.56 min)** (`13.46 s` cache + `80.07 s` train) |
| 1 End-to-End Fine-Tuned M0 run (`bs=8×2`, 8 epochs, `~30.4 s/ep`) | **Measured** | **287.97 s (4.80 min)** |
| Full Stage 4 suite (cache + 3-weight screen + frozen + e2e + eval + figs) | **Measured** | **608.04 s (10.13 min)** |
| 3 End-to-End M0 seeds (`42, 137, 2026`) | *Projected* (`3 × 4.80 min`) | *~14.4 min* |
| 15 End-to-End downstream runs (`M0–M4 × 3 seeds`) | *Projected* (`15 × 4.80 min`) | *~72.0 min (~1.2 hrs)* |
| 15 Frozen representation probes (`M0–M4 × 3 seeds`) | *Projected* (`15 × 1.56 min`) | *~23.4 min* |

**GPU Feasibility Verdict:** The local RTX 3060 Laptop GPU (6 GB VRAM) is **fully sufficient** for full `L = 512` `distilroberta-base` downstream training across all five experimental conditions and three paired seeds, without truncation, without gradient checkpointing, and within ~1.2 hours of total downstream compute.

---

## C. M0 Baseline Results (`internal_dev` Only)

All metrics below are computed on **`internal_dev`** (`171,998` candidate event pairs, `3,505` gold causal event pairs, `53` unreachable cross-window gold positives counted as FN → `98.49%` end-to-end recall ceiling) using Stage 3's fixed `mean_logit` event-level aggregation ([baseline_results.csv](file:///home/kubra/cmpe586/reports/stage4/baseline_results.csv)).

### 1. Class-Imbalance `pos_weight` Screening (Frozen M0, `internal_dev`, 8 epochs)

The exact training mention-pair negative-to-positive ratio is `1,869,781 / 47,129 = 39.6737`. Screening `{5.0, 10.0, 39.6737}` on Frozen M0 (`seed = 42`) yielded:

| `pos_weight` | Best Epoch | E2E F1 @ `0.50` | Dev-Tuned Thr | E2E Prec (Tuned) | E2E Rec (Tuned) | **E2E F1 (Tuned)** | **E2E PR-AUC (AP)** | Train Time |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `5.0` | 8 | 32.21% | 0.45 | 27.79% | 39.23% | 32.53% | 25.44% | 91.5 s |
| **`10.0` (selected)** | **8** | **30.24%** | **0.65** | **29.58%** | **37.49%** | **33.07%** | **25.70%** | **80.1 s** |
| `39.6737` (full ratio) | 8 | 17.84% | 0.895 | 31.40% | 34.01% | 32.65% | 25.58% | 79.7 s |

**Selection rationale:** `pos_weight = 10.0` achieves both the highest tuned end-to-end F1 (`33.07%`) and highest threshold-free PR-AUC (`25.70%`), while avoiding the severe probability calibration shift caused by `39.6737` (`17.84%` F1 at `0.50`, tuned threshold pushed to `0.895`). `pos_weight = 10.0` is locked for all subsequent runs.

### 2. Full Baseline Comparison Table (`internal_dev`, End-to-End Event-Level Primary)

| Model | Threshold | E2E Prec | E2E Rec | **E2E Pos F1** | Macro F1 | **E2E PR-AUC (AP)** | TP | FP | FN | Cand-Restr F1 | Mention F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Always Negative (Stage 3) | 0.50 | 0.00% | 0.00% | 0.00% | 49.49% | 1.98% | 0 | 0 | 3,505 | 0.00% | 0.00% |
| Always Positive (Stage 3) | 0.50 | 2.01% | 98.49% | 3.93% | 1.97% | 1.98% | 3,452 | 168,546 | 53 | 3.94% | 4.64% |
| LogReg Dist+Ord (Stage 3) | 0.50 | 4.37% | 85.31% | 8.31% | 42.03% | 8.07% | 2,990 | 65,458 | 515 | 8.32% | — |
| LogReg Dist+Ord (Stage 3) | 0.75 (dev) | 11.68% | 26.48% | 16.21% | 56.67% | 8.07% | 928 | 7,014 | 2,577 | 16.29% | — |
| Frozen M0 MLP Probe (`seed=42`) | 0.50 | 21.10% | 53.35% | 30.24% | 63.82% | 25.70% | 1,870 | 6,992 | 1,635 | 30.37% | 30.82% |
| Frozen M0 MLP Probe (`seed=42`) | 0.65 (dev) | 29.58% | 37.49% | 33.07% | 65.74% | 25.70% | 1,314 | 3,128 | 2,191 | 33.29% | 34.09% |
| Fine-Tuned M0 (`seed=42`) | 0.50 | 19.64% | 66.96% | 30.37% | 63.55% | 28.68% | 2,347 | 9,602 | 1,158 | 30.48% | 30.64% |
| **Fine-Tuned M0 (`seed=42`)** | **0.80 (dev)** | **31.26%** | **42.80%** | **36.13%** | **67.28%** | **28.68%** | **1,500** | **3,298** | **2,005** | **36.36%** | **36.28%** |

![Baseline Comparison](figures/fig3_baseline_comparison.png)

![Precision-Recall Curves](figures/fig4_pr_curves.png)

Fine-Tuned M0 outperforms Stage 3's positional logistic regression by **`+19.92 pp` F1 (`2.23×`)** and **`+20.61 pp` PR-AUC (`3.55×`)**, and outperforms Frozen M0 by **`+3.06 pp` F1** and **`+2.98 pp` PR-AUC** (while dominating Frozen M0 across nearly the entire recall range in `fig4`).

### 3. Stratified Positive-Relation Recall (`internal_dev`, Dev-Tuned Thresholds)

| Stratum | Total Gold | Coverage | LogReg (`thr=0.75`) | Frozen M0 (`thr=0.65`) | **Fine-Tuned M0 (`thr=0.80`)** | Fine-Tuned Cand-Restr Recall |
|---|---:|---:|---:|---:|---:|---:|
| `relation_CAUSE` | 600 | 97.50% | 31.33% | 61.67% | **66.67%** | 68.38% |
| `relation_PRECONDITION` | 2,905 | 98.69% | 25.47% | 32.50% | **37.87%** | 38.37% |
| `within_sentence` (`sent_0`) | 1,262 | 99.68% | 69.10% | 36.85% | **50.16%** | 50.32% |
| `cross_sentence` (`>=1`) | 2,243 | 97.82% | 2.50% | 37.85% | **38.65%** | 39.52% |
| `sent_1_2` | 1,118 | 99.37% | 2.15% | 38.91% | 36.40% | 36.63% |
| `sent_3_5` | 582 | 99.48% | 4.12% | 35.57% | **36.94%** | 37.13% |
| `sent_6_plus` | 543 | 92.82% | 1.47% | 38.12% | **45.12%** | 48.61% |
| `sub_0_24` | 1,545 | 99.61% | 55.28% | 37.15% | **48.16%** | 48.34% |
| `sub_25_99` | 1,111 | 99.55% | 4.50% | 38.43% | 36.27% | 36.44% |
| `sub_100_249` | 633 | 99.53% | 3.79% | 38.23% | **41.86%** | 42.06% |
| `sub_250_plus` | 216 | 81.94% | 0.00% | 32.87% | **40.74%** | 49.72% |
| `single_mention_pair` | 3,004 | 98.27% | 29.89% | 34.55% | **40.58%** | 41.29% |
| `multi_mention_pair` | 501 | 99.80% | 5.99% | 55.09% | **56.09%** | 56.20% |
| `forward_order` (src before tgt) | 3,165 | 98.33% | 28.37% | 39.30% | **44.49%** | 45.24% |
| `backward_order` (tgt before src) | 340 | 100.00% | 8.82% | 20.59% | **27.06%** | 27.06% |

![Stratified Recall](figures/fig5_stratified_recall.png)

Notable stratified gains over the Stage 3 positional baseline:
- **Cross-sentence reasoning (`15.5×` gain):** LogReg collapsed to `2.50%` cross-sentence recall (`0.00%` at `>=250` subwords), whereas Fine-Tuned M0 reaches `38.65%` overall (`45.12%` at `>=6` sentences; `49.72%` candidate-restricted at `>=250` subwords).
- **Backward text order (`3.1×` gain):** Recall on effect-before-cause pairs jumps from `8.82%` (LogReg) → `20.59%` (Frozen M0) → `27.06%` (Fine-Tuned M0).
- **Multi-mention coreferent pairs (`9.4×` gain):** Recall increases from `5.99%` (LogReg) to `56.09%` (Fine-Tuned M0), demonstrating that `mean_logit` aggregation across coreferent mentions works effectively with contextualized span embeddings.
- **`CAUSE` vs. `PRECONDITION`:** Fine-Tuned M0 recalls `66.67%` of `CAUSE` edges vs. `37.87%` of `PRECONDITION` edges, consistent with `CAUSE` being more often lexically marked and `PRECONDITION` spanning broader implicit event dependencies.

---

## D. Training Behavior and Error Analysis

### 1. Convergence and Learning-Rate Diagnostic (`lr_head = 1e-4` vs. `1e-3`)

![Learning Curves](figures/fig2_learning_curves.png)

- **Smooth convergence (`fig2`):** With `lr_encoder = 2e-5` and `lr_head = 1e-3`, Fine-Tuned M0's per-pair weighted BCE loss decreases monotonically from `0.5153` (epoch 1) to `0.2013` (epoch 8). Dev end-to-end F1 climbs from `26.15%` (epoch 1) to a peak of **`36.13%`** at epoch 7 (`AP = 28.68%`), while epoch 8 reaches `AP = 28.73%` with tuned F1 edging down to `35.63%` — confirming that 8 epochs with `early_stopping_patience = 2` cleanly captures convergence without wasting compute.
- **Important diagnostic finding (differential head LR):** An initial end-to-end pilot trained with `lr_head = 1e-4` (keeping `lr_encoder = 2e-5`) plateaued at only `29.28%` F1 and `22.57%` AP on `internal_dev` — *below* Frozen M0 (`33.07%` F1 / `25.70%` AP). Because the randomly initialized pair MLP starts far from optimum while the pretrained encoder must update conservatively, `1e-4` under-trained the head before the encoder drifted. Raising `lr_head` to `1e-3` (matching Frozen M0's proven head LR) raised Fine-Tuned M0 by **`+6.85 pp` F1** (`29.28% → 36.13%`) and **`+6.11 pp` AP** (`22.57% → 28.68%`), cleanly surpassing Frozen M0. All Stage 4 artifacts and [configs/stage4.yaml](file:///home/kubra/cmpe586/configs/stage4.yaml) reflect this validated setting.
- **Threshold calibration under `pos_weight = 10.0`:** Because positive pairs are weighted `10×` during training, raw probabilities are biased upward: at `thr = 0.50`, Fine-Tuned M0 achieves high recall (`66.96%`) but low precision (`19.64%`, F1 `30.37%`), whereas dev-tuned `thr = 0.80` balances precision (`31.26%`) and recall (`42.80%`) to `36.13%` F1. Stage 5+ comparisons must therefore report **both** threshold-free PR-AUC and `internal_dev`-tuned F1 (with thresholds frozen before any final `held_out_eval` evaluation).

### 2. False Positive & False Negative Error Analysis (`internal_dev`, Fine-Tuned M0 @ `thr = 0.80`)

![Error Analysis](figures/fig6_error_analysis.png)

Full structured examples are stored in [error_analysis.json](file:///home/kubra/cmpe586/reports/stage4/error_analysis.json).

**Observed False Positive Categories (`N = 3,298`):**
1. **One causal participant (`1,688`, `51.2%`):** One endpoint is a true causal participant in the document, paired with a non-causal event. Example: *Typhoon Dot (1989)* `Originating [S1] → dissipating [S5]` (`p = 0.9960`, `sdist = 4`) and `Originating [S1] → landfall [S4]` (`p = 0.9959`, `sdist = 3`).
2. **Both causal participants, no direct gold edge (`1,005`, `30.5%`):** Both events participate in causal chains in the document, yet no direct gold edge connects them. Examples: *Typhoon Dot (1989)* `Originating [S1] → weakened [S4]` (`p = 0.9979`, `sdist = 3`); *Nepalese Civil War* `conflict [S4] → deaths [S5]` (`p = 0.9955`, `sdist = 1`, where the local cause in S5 is `insurgency`, not the earlier `conflict` mention in S4).
3. **Neither causal participant (`594`, `18.0%`):** Plausible lexical triggers lacking annotated causal links in context. Examples: *Musket Wars* `conflict [S8] → deaths [S1]` (`p = 0.9887`, `sdist = -7`); *Hurricane Fabian* `hurricane [S9] → damage [S12]` (`p = 0.9844`, `sdist = 3`, where S12's damage was caused by *swells*).
4. **Reversed gold direction (`11`, `0.3%`):** Direction flips are extremely rare (`0.3%` of FPs), confirming that asymmetric `[h_A; h_B]` reliably distinguishes causal direction.

**Observed False Negative Categories (`N = 2,005`):**
1. **Short cross-sentence (`1–2` sents, `576`, `28.7%`):** E.g., *2012 Rakhine State riots* `murder [S1] → protest [S2]` (`PRECONDITION`, `p = 0.7886` — just under `0.80`, `rev_p = 0.0001`).
2. **Long-distance cross-sentence (`>=3` sents, `538`, `26.8%`):** E.g., *2012 Farmers Classic* `played [S0] → defeated [S6]` (`PRECONDITION`, `p = 0.3535`, `sdist = 6`).
3. **Within-sentence (`392`, `19.6%`):** E.g., *2012 Rakhine State riots* `declared → allowing` (`PRECONDITION`, `p = 0.4154`); *Battle of Ostrovo* `uprising → proclaimed` (`PRECONDITION`, `p = 0.4116`, where the model scored the reverse `0.6932`).
4. **Backward text order (`248`, `12.4%`):** E.g., *2012 Rakhine State riots* `proposal → rejected` (`PRECONDITION`, `p = 0.6770`, `rev_p = 0.0438`) and `arrests → accused` (`PRECONDITION`, `p = 0.6385`, `rev_p = 0.0030`). Notably, in both observed examples the classifier ranked the true backward direction strongly above the forward direction, missing only because `thr = 0.80` was stringent.
5. **Multi-mention coreference (`198`, `9.9%`):** E.g., *2012 Farmers Classic* `tournament/tournaments → defeated` (`PRECONDITION`, `p = 0.5173`, `sdist = 1`).
6. **Unreachable cross-window (`53`, `2.6%`):** Fixed structural ceiling from non-overlapping `512`-token windowing, e.g., *2012 Delhi gang rape* `promulgated [S17] → improvement [S18]`.

**Observed Facts vs. Hypotheses for Stage 5:**
- *Observed:* `81.7%` of all false positives (`2,693 / 3,298`) involve at least one true causal participant (frequently over-connecting salient "document hub" triggers such as *Originating*, *conflict*, or *hurricane* across sentences), while `55.5%` of false negatives are cross-sentence pairs and `12.4%` are backward-order pairs.
- *Hypothesis to test in Stages 5–6 (not yet proven):* Causal-participant-guided MLM (`M3`) may sharpen contextual trigger representations around causal roles and cross-sentence discourse links—improving `internal_dev` precision/recall over generic event MLM (`M2`) and shuffled control (`M4`)—or, alternatively, could risk amplifying hub-event over-prediction (`both/one_causal_participant` FPs). Our Stage 4 error decomposition gives a direct diagnostic to distinguish genuine relational improvement from generic causal-salience bias in Stages 5–6.

---

## E. Final Locked Downstream Protocol (M0–M4 in Stages 5–6)

All five experimental conditions (`M0, M1, M2, M3, M4`) will reuse this exact frozen protocol without condition-specific tuning:

| Component | Locked Value |
|---|---|
| Encoder initialization | `distilroberta-base` (M0) or Stage 5 intermediate-MLM checkpoint (`M1–M4`) |
| Span pooling & pair head | Complete trigger-span mean pooling → `[h_A; h_B]` (`1536`) → `Linear(1536, 256) → GELU → Dropout(0.1) → Linear(256, 1)` |
| Pair scoring | Valid-only chunked (`pair_chunk_size = 2048`), `pair_head_grad_checkpoint = false` |
| Loss & imbalance handling | Pair-weighted `BCEWithLogitsLoss(pos_weight = 10.0)` with exact $1 / V_{\text{total}}$ accumulation scaling |
| Batching & precision | `LengthGroupedBatchSampler`, `microbatch_size = 8`, `grad_accum_steps = 2` (effective `16` windows), FP16 AMP, `gradient_checkpointing = false` |
| Optimizer & schedule | AdamW (`wd = 0.01`, `max_grad_norm = 1.0`), `lr_encoder = 2.0e-5`, `lr_head = 1.0e-3`, linear schedule with `10%` warmup |
| Epochs & model selection | `8` epochs, `early_stopping_patience = 2`, best checkpoint selected on `internal_dev` end-to-end event-level F1 (dev-tuned threshold) |
| Paired seeds | `{42, 137, 2026}` (`3` seeds × `5` conditions = `15` end-to-end runs; plus optional frozen representation probes with identical `seed = 42` / `{42, 137, 2026}` cached-mention protocol) |
| Evaluation protocol | End-to-end event-level `mean_logit` aggregation including unreachable gold FN; report `F1` (dev-tuned & `0.50`), `P`, `R`, `PR-AUC (AP)`, stratified recall, and paired bootstrap CIs; tune threshold strictly on `internal_dev` and apply unchanged to `held_out_eval` only once at Stage 6 completion |

---

## F. Verification and Reproducibility

- **Automated test suite:** `PYTHONPATH=. .venv/bin/pytest -v tests/` → **`41 passed in 30.81s`** (`0` failures, `0` skipped), including all 33 Stage 1–3 tests and 8 new Stage 4 tests:
  - [tests/test_downstream_model.py](file:///home/kubra/cmpe586/tests/test_downstream_model.py): exact mean pooling & padded mention zeroing, pair ordering / chunk equivalence / loss / checkpoint reload, frozen vs. fine-tune gradient flow & gradient checkpointing, empty-pair batch safety.
  - [tests/test_downstream_training.py](file:///home/kubra/cmpe586/tests/test_downstream_training.py): exact pair-weighted gradient accumulation equivalence (`atol=1e-4`), cached-vs-online mention equivalence & batch-size invariance, deterministic `LengthGroupedBatchSampler`, and FP16 AMP small-subset overfit sanity check.
- **Numerical & checkpoint reload checks:**
  - Cached vs. online frozen mention forward pass: `max |Δlogit| = 2.92e-4`.
  - Saved vs. reloaded Fine-Tuned M0 checkpoint (`checkpoints/stage4/M0/finetuned_seed42`) on `internal_dev`: `max |Δlogit| = 0.00e+00`.
  - Standalone CLI verification: `.venv/bin/python scripts/evaluate_downstream.py --checkpoint-dir checkpoints/stage4/M0/finetuned_seed42 --split internal_dev` → `E2E P=31.26% R=42.80% F1=36.13% AP=28.68% | Cand F1=36.36% (1.96s)`.
- **Verified Frozen Dataset SHA-256 Hashes (from [summary.json](file:///home/kubra/cmpe586/reports/stage4/summary.json)):**
  - `train`: windows `c6cc18a7...`, labels `a7e81541...`, gold `6c1e3d0e...`
  - `internal_dev`: windows `c83c7d81...`, labels `7e77cf5b...`, gold `2c766f48...`
  - `held_out_eval` (recorded from manifest only; never opened): windows `aae70e07...`, labels `61a19fb0...`, gold `88ef67fc...`
- **Reproducible Commands:**
  ```bash
  .venv/bin/python scripts/profile_downstream_training.py --config configs/stage4.yaml
  .venv/bin/python scripts/train_downstream.py --config configs/stage4.yaml --mode full_m0_stage4
  .venv/bin/python scripts/evaluate_downstream.py --checkpoint-dir checkpoints/stage4/M0/finetuned_seed42 --split internal_dev
  PYTHONPATH=. .venv/bin/pytest -v tests/
  ```
- **Key Stage 4 Artifacts:** [configs/stage4.yaml](file:///home/kubra/cmpe586/configs/stage4.yaml), [reports/stage4/summary.json](file:///home/kubra/cmpe586/reports/stage4/summary.json), [reports/stage4/gpu_profiling.csv](file:///home/kubra/cmpe586/reports/stage4/gpu_profiling.csv), [reports/stage4/training_history.csv](file:///home/kubra/cmpe586/reports/stage4/training_history.csv), [reports/stage4/baseline_results.csv](file:///home/kubra/cmpe586/reports/stage4/baseline_results.csv), [reports/stage4/stratified_results.csv](file:///home/kubra/cmpe586/reports/stage4/stratified_results.csv), [reports/stage4/error_analysis.json](file:///home/kubra/cmpe586/reports/stage4/error_analysis.json), [reports/stage4/execution_log.json](file:///home/kubra/cmpe586/reports/stage4/execution_log.json), predictions JSONLs (`predictions_m0_{frozen,finetuned}_seed42_dev.jsonl`), checkpoints (`checkpoints/stage4/M0/{frozen,finetuned}_seed42/`), and 6 PNG+PDF figures (`reports/stage4/figures/fig1..fig6.{png,pdf}`).

---

## G. Remaining Risks and Stage 5 Recommendations

1. **Single-seed variance (Stage 4 M0):** Stage 4 intentionally trained `seed = 42` for M0 to establish feasibility and protocol; multi-seed variance will be quantified across paired seeds `{42, 137, 2026}` in Stage 6.
2. **Intermediate MLM overfitting / forgetting risk (Stage 5):** The training split has `2,988` windows (`861,601` subwords), so overly aggressive intermediate MLM could drift pretrained representations. Recommendation for Stage 5:
   - Run a **controlled intermediate MLM pilot** (`M1, M2, M3, M4`) using the exact Stage 2 `MLMDataCollator` (`15%` masking rate, `25%` shared event budget cap, dynamic per-epoch masking, identical non-event targets across `M2–M4`).
   - Hold compute strictly equal across `M1–M4` (identical step budget, e.g., `5–10` epochs, `lr = 5e-5`, linear warmup `10%`, `bs = 8 × grad_accum 4` = effective `32` windows, FP16 AMP — expected `<2.5 GB` VRAM and `~1–2 min/epoch` on RTX 3060).
   - Monitor fixed `internal_dev` MLM loss (`data/processed/mlm_dev_masks/`) only as an optimization sanity check; select final MLM checkpoints by matched training budget (not downstream dev tuning) to avoid selection bias.
   - Evaluate intermediate checkpoints with **both** the locked Frozen Probe (directly testing representation geometry) and the locked End-to-End Fine-Tuning protocol (testing final downstream utility) across paired seeds `{42, 137, 2026}`.
3. **Causal-hub over-prediction check:** In Stage 6, compare `M3` vs. `M2` and `M4` not only on overall F1 / PR-AUC, but also on the Stage 4 FP categories (`both/one_causal_participant_fp`) and cross-sentence / backward-order recall to verify whether gains reflect genuine causal relation understanding.

---

## H. Course Progress Report Summary (Instructor's 5 Questions)

1. **What progress has been made since the proposal?**  
   We completed all four foundational engineering and experimental stages: (1) MAVEN-ERE v1.0 acquisition, deterministic leakage-free splits, subword alignment, and feasibility audit; (2) exact-budget controlled MLM masking policies (`M1–M4`) with `0` violations across `44,820` realizations; (3) leakage-safe directional event-causality downstream datasets, event-level evaluation, and non-neural baselines; and (4) full GPU profiling, neural classifier implementation, and validated `M0` baselines (`distilroberta-base`), verified by `41/41` passing automated tests.
2. **What design adjustments were empirically motivated and validated?**  
   Three data-driven revisions strengthened experimental validity: (a) replacing the infeasible `50%` causal masking allocation with a shared `25%` event-target cap and exact-DP selection, achieving `24.86%` exact event parity across `M2–M4` while separating true causal-token shares (`M1=4.18%`, `M2=12.29%`, `M3=20.23%`, `M4=12.26%`); (b) adopting non-overlapping `512`-token windows (`98.31%` train / `98.49%` dev gold causal coverage vs. `85.50%` at `256` tokens); and (c) locking `pos_weight = 10.0`, `LengthGroupedBatchSampler`, and differential LRs (`lr_encoder = 2e-5, lr_head = 1e-3`, after diagnosing a `+6.85 pp` F1 gain over `lr_head = 1e-4`).
3. **What empirical evidence has been obtained so far?**  
   On `internal_dev`, Stage 3's positional logistic regression reaches `16.21%` end-to-end F1 (`8.07%` PR-AUC, `2.50%` cross-sentence recall). Stage 4's Frozen `M0` probe reaches `33.07%` F1 (`25.70%` PR-AUC, `37.85%` cross-sentence recall), and End-to-End Fine-Tuned `M0` reaches **`36.13%` F1** (`28.68%` PR-AUC, `38.65%` cross-sentence recall, `27.06%` backward-order recall, `66.67%` `CAUSE` recall, and only `0.3%` reversed-direction FPs). Error analysis shows `81.7%` of FPs involve at least one true causal participant and `55.5%` of FNs are cross-sentence, providing concrete diagnostic targets for `M3` vs. `M2/M4`.
4. **Is the experimental plan computationally feasible on available hardware?**  
   Yes. Direct profiling on the local RTX 3060 Laptop GPU (`5,804 MB` VRAM) confirmed `0` OOMs and `0` AMP skips at full `L = 512`, using only `2.44 / 2.63 GB` peak VRAM (`45%` of capacity) at `bs = 8` with `3.13%` padding (`93.3 win/s`). One full 8-epoch end-to-end downstream run takes `4.80 min` (`1.56 min` frozen), projecting `~72 min` (`~1.2 hrs`) for all `15` downstream runs (`5` conditions × `3` paired seeds).
5. **What are the immediate next steps to answer the central research question?**  
   Stage 5 will run matched-budget intermediate MLM pre-training for `M1` (random), `M2` (generic event), `M3` (causal-participant-guided), and `M4` (shuffled causal control) using the validated Stage 2 collator. Stage 6 will then evaluate all five encoders (`M0–M4`) under the locked Stage 4 downstream protocol across paired seeds `{42, 137, 2026}`, performing paired bootstrap significance testing on `internal_dev` before executing a single, final, un-tuned evaluation on `held_out_eval`.
