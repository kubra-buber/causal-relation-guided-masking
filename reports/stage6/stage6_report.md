# Stage 6 Report — Controlled Single-Seed Downstream Comparison (M0–M4)

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Repository:** `/home/kubra/cmpe586`  
**Date:** 2026-12-06  
**Status:** Completed (All 5 conditions `M0–M4` evaluated in Frozen & End-to-End modes, `seed = 42`; **57/57** Stage 1–6 tests passing; `held_out_eval` untouched)

> [!IMPORTANT]
> **Preliminary Single-Seed Development Evidence:** All metrics, thresholds, paired bootstrap intervals, and diagnostics in Stage 6 are **single-seed (`seed = 42`) results strictly on `internal_dev`** (`291` documents, `171,998` candidate event pairs, `3,505` gold causal event pairs, `53` unreachable cross-window gold positives → `98.49%` recall ceiling). `held_out_eval` was never accessed or evaluated. Because model selection and threshold selection both occurred on `internal_dev`, all uncertainty intervals are exploratory rather than confirmatory significance tests.

---

## A. Experimental Setup and Fairness Controls

Stage 6 compares all five encoder conditions under the **exact locked Stage 4 architecture and training protocol** ([configs/stage4.yaml](file:///home/kubra/cmpe586/configs/stage4.yaml), [configs/stage6.yaml](file:///home/kubra/cmpe586/configs/stage6.yaml)) with zero condition-specific hyperparameter tuning:

- **Encoder initializations (provenance verified against [checkpoint_manifest.json](file:///home/kubra/cmpe586/reports/stage5/checkpoint_manifest.json)):**
  - `M0`: Original `distilroberta-base` (`encoder_sha256 = 970806834fc9...`; Stage 4 frozen & fine-tuned checkpoints reused after confirming identical dataset hashes, config, initial MLP weights, and checkpoint reload parity: `frozen_reload_diff = 0.00e+00`, `finetuned_reload_diff = 0.00e+00`).
  - `M1`: [checkpoints/stage5/M1/seed42](file:///home/kubra/cmpe586/checkpoints/stage5/M1/seed42/mlm_checkpoint_meta.json) (Random MLM, `500` updates, `encoder_sha256 = 72bc33da94c7...`).
  - `M2`: [checkpoints/stage5/M2/seed42](file:///home/kubra/cmpe586/checkpoints/stage5/M2/seed42/mlm_checkpoint_meta.json) (Generic event MLM, `500` updates, `encoder_sha256 = d951b4e78f1c...`).
  - `M3`: [checkpoints/stage5/M3/seed42](file:///home/kubra/cmpe586/checkpoints/stage5/M3/seed42/mlm_checkpoint_meta.json) (Causal-participant-guided MLM, `500` updates, `encoder_sha256 = 40f1dd47f66b...`).
  - `M4`: [checkpoints/stage5/M4/seed42](file:///home/kubra/cmpe586/checkpoints/stage5/M4/seed42/mlm_checkpoint_meta.json) (Shuffled causal-participant control MLM, `500` updates, `encoder_sha256 = f111dde99f6e...`).
- **Locked architecture ([src/downstream_model.py](file:///home/kubra/cmpe586/src/downstream_model.py)):** Complete trigger-span mean pooling → asymmetric directional concatenation `[h_A; h_B]` (`1536`) → `Linear(1536, 256) → GELU → Dropout(0.1) → Linear(256, 1)` (`393,729` head params); `lm_head` discarded.
- **RNG-isolation fix for exact MLP head parity:** Pre-run verification discovered that loading Stage 5 MLM checkpoints (`RobertaForMaskedLM`, which omits `pooler.dense`) via `AutoModel.from_pretrained` consumed PyTorch's global RNG to initialize the unused `pooler`, shifting `pair_head` weights relative to `M0`. Preserving CPU/CUDA RNG state across `AutoModel.from_pretrained` (a no-op for `M0`, which consumed zero RNG) guaranteed **identical initial `pair_head` weights (`sha256 = 37212d0ecb876250...`) and identical post-init RNG state across all five conditions (`M0–M4`)** ([fairness_audit.json](file:///home/kubra/cmpe586/reports/stage6/fairness_audit.json)).
- **Two controlled experiments (`seed = 42`, `pos_weight = 10.0`, `8` epochs, `patience = 2`, `mean_logit` aggregation):**
  - **Experiment A (Frozen-encoder MLP probes):** Frozen encoder in `eval()` mode, verified cached mention embeddings (`max |Δlogit| <= 3e-4` vs. online), `batch_size = 16`, `lr_head = 1e-3`, identical `frozen_data_order_sha256` (`b6ce1508...`).
  - **Experiment B (End-to-end fine-tuning — PRIMARY):** Freshly initialized independent runs from each encoder, `LengthGroupedBatchSampler` (`bs = 8 × grad_accum 2 = 16` windows, identical `finetuned_data_order_sha256 = a86eca47...`), `lr_encoder = 2e-5`, `lr_head = 1e-3`, FP16 AMP (`0` skipped updates across all runs), exact pair-count-aware gradient accumulation (`1 / V_total`).

---

## B. Main Quantitative Results (`internal_dev`, Seed 42)

### 1. Primary Downstream Comparison Table (`dev`-Tuned Thresholds; Default `0.50` in Parentheses)

| Condition | Frozen E2E F1 (`@0.50`) | Frozen E2E AP | Frozen P / R (`thr`, `ep`) | **Fine-Tuned E2E F1 (`@0.50`)** | **Fine-Tuned E2E AP** | Fine-Tuned P / R (`thr`, `ep`) | Fine-Tuned Cand-Restr F1 |
|---|---:|---:|---|---:|---:|---|---:|
| **M0** (Pretrained) | 33.07% (30.24%) | 25.70% | 29.58 / 37.49% (`0.65`, ep 8) | **36.13%** (30.37%) | **28.68%** | 31.26 / 42.80% (`0.80`, ep 7) | 36.36% |
| **M1** (Random MLM) | 33.38% (30.07%) | 25.96% | 29.20 / 38.94% (`0.65`, ep 8) | **36.46%** (30.72%) | **28.88%** | 32.26 / 41.91% (`0.80`, ep 6) | 36.70% |
| **M2** (Event MLM) | 33.42% (30.31%) | 26.25% | 29.29 / 38.92% (`0.65`, ep 8) | **36.35%** (31.05%) | **28.65%** | 29.17 / 48.22% (`0.75`, ep 7) | 36.56% |
| **M3** (Causal MLM) | **33.78%** (30.31%) | **26.29%** | 29.63 / 39.29% (`0.65`, ep 8) | **36.42%** (30.61%) | **28.79%** | 29.08 / 48.73% (`0.75`, ep 7) | 36.63% |
| **M4** (Shuffled MLM) | 33.32% (30.13%) | 26.28% | 29.17 / 38.83% (`0.65`, ep 8) | **36.44%** (31.18%) | **28.99%** | 29.43 / 47.85% (`0.75`, ep 7) | 36.66% |

*(Stage 3 non-neural reference: Positional LogReg `16.21%` F1 / `8.07%` AP; full confusion matrices & mention-level scores in [baseline_comparison.csv](file:///home/kubra/cmpe586/reports/stage6/baseline_comparison.csv).)*

![Main F1 Comparison](figures/fig1_main_f1_comparison.png)

![Average Precision Comparison](figures/fig2_ap_comparison.png)

### 2. Paired Effect Sizes and Exploratory Document-Level Bootstrap 95% CIs (`2,000` Resamples, `291` Docs)

From [paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage6/paired_effect_sizes.csv) and [bootstrap_intervals.csv](file:///home/kubra/cmpe586/reports/stage6/bootstrap_intervals.csv) (thresholds held fixed during resampling):

| Mode | Comparison | Δ E2E F1 (pp) | 95% Bootstrap CI (F1) | Includes 0? (`p`) | Δ E2E AP (pp) | 95% Bootstrap CI (AP) | Includes 0? (`p`) |
|---|---|---:|---:|---|---:|---:|---|
| **Fine-Tuned** | **M3 − M2 (Primary)** | **+0.07** | **[-0.40, +0.53]** | **Yes (`0.768`)** | **+0.14** | **[-0.20, +0.49]** | **Yes (`0.446`)** |
| **Fine-Tuned** | **M3 − M4 (Primary Control)** | **-0.02** | **[-0.47, +0.46]** | **Yes (`0.883`)** | **-0.20** | **[-0.54, +0.11]** | **Yes (`0.222`)** |
| Fine-Tuned | M2 − M1 | -0.10 | [-1.01, +0.77] | Yes (`0.786`) | -0.23 | [-0.91, +0.41] | Yes (`0.460`) |
| Fine-Tuned | M1 − M0 | +0.32 | [-0.43, +1.09] | Yes (`0.403`) | +0.20 | [-0.56, +0.99] | Yes (`0.583`) |
| Fine-Tuned | M4 − M2 (Diagnostic) | +0.09 | [-0.39, +0.55] | Yes (`0.680`) | +0.34 | [+0.04, +0.67] | No (`0.025`) |
| **Frozen** | **M3 − M2 (Primary)** | **+0.36** | **[-0.05, +0.76]** | **Yes (`0.085`)** | **+0.03** | **[-0.20, +0.25]** | **Yes (`0.771`)** |
| **Frozen** | **M3 − M4 (Primary Control)** | **+0.47** | **[+0.06, +0.89]** | **No (`0.026`)** | **+0.01** | **[-0.21, +0.20]** | **Yes (`0.941`)** |
| Frozen | M2 − M1 | +0.04 | [-0.48, +0.57] | Yes (`0.861`) | +0.29 | [-0.11, +0.69] | Yes (`0.158`) |
| Frozen | M1 − M0 | +0.31 | [-0.39, +1.05] | Yes (`0.398`) | +0.26 | [-0.36, +0.93] | Yes (`0.415`) |
| Frozen | M4 − M2 (Diagnostic) | -0.11 | [-0.50, +0.26] | Yes (`0.607`) | +0.02 | [-0.18, +0.23] | Yes (`0.784`) |

![Paired Effect Sizes](figures/fig3_paired_effect_sizes.png)

![Precision-Recall Curves](figures/fig4_pr_curves_finetuned.png)

### 3. Learning Behavior, Common-Epoch Check, and Runtime / Compute Parity

![Training Convergence](figures/fig5_training_convergence.png)

- **Identical realized training budgets:** Every single frozen probe and every single end-to-end run ran all **`8` full epochs** (`1,496` optimizer updates for end-to-end; early stopping did not truncate any run), with `0` non-finite AMP skips and identical peak VRAM (`2,435.1 / 2,632.0 MB`, `71–74°C`).
- **Common-epoch diagnostic (`fine-tuned`):** Comparing all five models at the exact same epoch yields the same tight clustering:
  - Epoch 6: `M0 = 35.76%` (`AP 28.43%`), `M1 = 36.46%` (`28.88%`), `M2 = 36.32%` (`28.46%`), `M3 = 36.28%` (`29.00%`), `M4 = 36.14%` (`28.68%`).
  - Epoch 7: `M0 = 36.13%` (`AP 28.68%`), `M1 = 36.11%` (`29.04%`), `M2 = 36.35%` (`28.65%`), `M3 = 36.42%` (`28.79%`), `M4 = 36.44%` (`28.99%`).
  - Epoch 8: `M0 = 35.63%` (`AP 28.73%`), `M1 = 35.98%` (`28.93%`), `M2 = 36.31%` (`28.58%`), `M3 = 36.30%` (`28.86%`), `M4 = 36.25%` (`28.92%`).
- **Measured Stage 6 runtimes:**
  - Frozen probes (`M1–M4`, cache + 8 epochs): `M1 = 128.4 s`, `M2 = 136.0 s`, `M3 = 135.2 s`, `M4 = 136.8 s` (`2.14–2.28 min/run`; Stage 4 `M0 = 93.5 s`).
  - End-to-end fine-tuning (`M1–M4`, 8 epochs): `M1 = 310.8 s` (`5.18 min`), `M2 = 315.2 s` (`5.25 min`), `M3 = 315.4 s` (`5.26 min`), `M4 = 297.2 s` (`4.95 min`; Stage 4 `M0 = 288.0 s` / `4.80 min`).
  - Complete Stage 6 execution (provenance + M0 reuse check + 4 frozen + 4 end-to-end + reload checks + 2,000-resample bootstrap F1 & AP + diagnostics + 8 figures): **`2,088.2 s` (`34.80 min`)**.

---

## C. Scientific Interpretation

Under the single-seed (`seed = 42`) controlled comparison on `internal_dev`, the empirical evidence **does not support the central hypothesis** that causal-participant-guided intermediate MLM (`M3`) improves end-to-end downstream event causality identification over generic event-aware masking (`M2`) or the shuffled-participant control (`M4`) at the 500-update budget:

1. **Primary End-to-End Result — Null / Indistinguishable from Controls (Outcome E):** After end-to-end fine-tuning, all four intermediate MLM models cluster within `0.11 pp` F1 of one another (`M1 = 36.46%`, `M4 = 36.44%`, `M3 = 36.42%`, `M2 = 36.35%`) and overlap virtually identically along the full Precision-Recall curve (`fig4`, AP `28.65%–28.99%`). Neither `M3 − M2` (`+0.07 pp` F1 `[-0.40, +0.53]`, `+0.14 pp` AP `[-0.20, +0.49]`) nor `M3 − M4` (`-0.02 pp` F1 `[-0.47, +0.46]`, `-0.20 pp` AP `[-0.54, +0.11]`) separates from zero. Moreover, at a **matched-precision operating point** (`P = 31.26%`, matching `M0`), `M2` (`36.52%` F1) and `M1` (`36.44%` F1) actually score marginally higher than `M3` (`36.25%`) and `M4` (`36.19%`).
2. **Frozen-Probe Signal — Weak F1-Only Edge, No Ranking (AP) Separation (Partial Outcome C):** Without updating the encoder, all intermediate MLM models improve slightly over `M0` (`33.07% → 33.32%–33.78%` F1; `25.70% → 25.96%–26.29%` AP), with event-aware policies (`M2/M3/M4`: `26.25%–26.29%` AP) nudging `+0.29–0.32 pp` above random MLM (`M1`: `25.96%`). Although Frozen `M3` reaches the highest F1 (`33.78%`; `+0.36 pp` vs `M2`, `+0.47 pp` vs `M4` with CI `[+0.06, +0.89]`), its threshold-free AP (`26.29%`) is virtually indistinguishable from `M2` (`26.25%`) and `M4` (`26.28%`), and this small frozen F1 margin vanishes completely once supervised fine-tuning runs over `1.92M` mention pairs/epoch.
3. **Domain Adaptation vs. Event Awareness vs. Causal Guidance:** Across both modes, intermediate MLM on MAVEN-ERE yields at most a modest `+0.2` to `+0.3 pp` domain-adaptation bump over `M0` (`M1 − M0 = +0.32 pp` fine-tuned F1, `+0.31 pp` frozen F1, both CIs crossing zero). Generic event awareness (`M2 vs M1`) adds `+0.29 pp` AP in frozen probing but `-0.10 pp` F1 / `-0.23 pp` AP after fine-tuning. True causal participation (`M3 vs M2/M4`) adds no measurable end-to-end gain.
4. **Evidence-Grounded Hypotheses for the Null End-to-End Result (distinguishing hypotheses from observations):**
   - *Target-level vs. relational signal:* `M3` masks individual causal-participant triggers independently (`80/10/10` token reconstruction) without encoding *which specific pair* $(A, B)$ shares a directed causal edge — consistent with our participant-matched edge AP being flat (`53.20%` M2, `53.25%` M3, `53.41%` M4).
   - *Fine-tuning dominance:* Downstream supervised fine-tuning updates all `82.5M` parameters across `1,496` updates (`15.3M` mention-pair loss evaluations over 8 epochs), easily overwriting subtle representational differences induced by `500` unsupervised MLM updates on `2,988` windows (`694,507` masked tokens, where `M3` differs from `M2/M4` on only `~8%` of targets = `~55k` token instances).
   - *Small intermediate corpus (`2,622` docs):* All event-aware policies (`M2–M4`) already share `75.14%` identical non-event targets and `24.86%` complete event-trigger targets, making their intermediate representations closely correlated even before fine-tuning.

---

## D. Diagnostic and Error Analysis

### 1. Stratified Positive-Relation Recall & Matched-Precision Control

![Stratified Recall](figures/fig6_stratified_recall.png)

At individually tuned thresholds (`thr = 0.75` for `M2–M4` vs `0.80` for `M0–M1`), `M2–M4` operate at a higher-recall / lower-precision point (`R = 47.8%–48.7%`, `P = 29.1%–29.4%`) than `M0–M1` (`R = 41.9%–42.8%`, `P = 31.3%–32.3%`). That operating-point shift explains why raw stratified recall looks higher for `M2–M4` in `fig6` (`CAUSE`: `71.5%–72.3%` vs `65.5%–66.7%`; `cross_sentence`: `43.0%–43.9%` vs `37.6%–38.7%`; `backward_order`: `31.8%–35.0%` vs `25.3%–27.1%`). Comparing strictly among the threshold-matched trio (`M2, M3, M4` all at `thr = 0.75`) and at a **precision-matched threshold (`P = 31.26%`)** reveals no meaningful `M3` breakthrough:

| Condition (Fine-Tuned) | Dev Thr: `CAUSE` / `PRECOND` | Dev Thr: `Within` / `Cross-Sent` | Dev Thr: `Fwd` / `Back-Order` | **Matched `P=31.26%` (`thr`): Overall F1 / Cross-Sent R / Back-Order R** |
|---|---:|---:|---:|---|
| **M0** (`thr=0.80`) | 66.7% / 37.9% | 50.2% / 38.7% | 44.5% / 27.1% | `0.800`: **36.13%** / 38.65% / 27.06% |
| **M1** (`thr=0.80`) | 65.5% / 37.0% | 49.6% / 37.6% | 43.7% / 25.3% | `0.785`: **36.44%** / 39.37% / 26.76% |
| **M2** (`thr=0.75`) | 71.5% / 43.4% | 57.1% / 43.2% | 49.7% / 34.1% | `0.786`: **36.52%** / 39.32% / 27.94% |
| **M3** (`thr=0.75`) | 72.3% / 43.9% | 57.3% / 43.9% | 50.2% / 35.0% | `0.795`: **36.25%** / 38.65% / 27.94% |
| **M4** (`thr=0.75`) | 71.8% / 42.9% | 56.4% / 43.0% | 49.6% / 31.8% | `0.789`: **36.19%** / 38.65% / 25.29% |

*Corrected Stage 4 overlapping FN reporting:* Separately reporting overlapping diagnostic strata vs. Stage 4's mutually exclusive waterfall confirms that **`68.6%` (`1,376 / 2,005`) of `M0` FNs and `69.9%–70.2%` (`1,258–1,278`) of `M2–M4` FNs are cross-sentence** (versus `55.5%` in Stage 4's waterfall where backward-order and multi-mention FNs were removed first).

### 2. Normalized Causal-Participant Group FPR & Participant-Matched Edge Discrimination

Partitioning all **`168,546` eligible negative candidate event pairs** on `internal_dev` into three strictly disjoint groups (including reversed-direction negatives inside Group 2; [participant_group_fpr.csv](file:///home/kubra/cmpe586/reports/stage6/participant_group_fpr.csv)):
- **Group 0 (Neither causal participant):** `52,530` eligible negatives (`31.17%`)
- **Group 1 (Exactly one causal participant):** `77,190` eligible negatives (`45.80%`)
- **Group 2 (Both causal participants, no direct gold edge):** `38,826` eligible negatives (`23.04%`)

![Participant Group FPR](figures/fig7_participant_group_fpr.png)

| Condition | Group 0 FPR (`thr=0.50`) | Group 1 FPR (`thr=0.50`) | Group 2 FPR (`thr=0.50`) | Ratio `FPR_2 / FPR_0` | **Participant-Matched AP / F1 / AUROC** (`3,452` pos vs `38,826` G2 neg) |
|---|---:|---:|---:|---:|---:|
| **M0** (Fine-Tuned, `0.80`) | 1.13% (4.03%) | 2.19% (6.11%) | 2.62% (7.12%) | 2.31× | 53.02% / 50.27% / 0.9153 |
| **M1** (Fine-Tuned, `0.80`) | 1.05% (3.92%) | 1.98% (5.86%) | 2.59% (7.05%) | 2.47× | 52.53% / 49.56% / 0.9147 |
| **M2** (Fine-Tuned, `0.75`) | 1.52% (3.95%) | 2.69% (5.83%) | 3.15% (6.77%) | 2.07× | 53.20% / 53.09% / 0.9157 |
| **M3** (Fine-Tuned, `0.75`) | 1.53% (4.07%) | 2.75% (6.00%) | 3.19% (6.95%) | 2.08× | 53.25% / 53.39% / 0.9158 |
| **M4** (Fine-Tuned, `0.75`) | 1.46% (3.88%) | 2.64% (5.75%) | 3.13% (6.73%) | 2.14× | **53.41%** / 52.88% / 0.9158 |
| *M0–M4 Frozen (`thr=0.65`)* | *0.90–1.01%* | *2.10–2.25%* | *2.66–2.70%* | *2.67–2.95×* | *M0 48.17% → M1 49.02% → M2 49.36% → **M3 49.55%** (M4 49.31%)* |

**Key scientific takeaway:**
1. Every model — including `M0` with zero intermediate MLM — exhibits a `2.1×–2.5×` higher FPR on Group 2 (both causal participants) than Group 0 (neither), reflecting the intrinsic lexical/semantic difficulty of separating direct causal edges from indirect co-participants in the same narrative chain.
2. **Does `M3` cause causal-hub over-prediction?** **No** relative to `M2` and `M4`: at the shared threshold `0.75`, `M3` (`FPR_2 = 3.19%`, ratio `2.08×`) is essentially identical to `M2` (`3.15%`, `2.07×`) and `M4` (`3.13%`, `2.14×`), and at shared `thr = 0.65` in frozen probing `M3` actually has marginally lower `FPR_2` (`2.67%`) than `M2` (`2.68%`) and `M4` (`2.69%`).
3. **Does `M3` improve edge discrimination within the participant-matched subset?** Marginally in frozen probing (`49.55%` vs `49.36%` M2 / `49.31%` M4), but **not after fine-tuning** (`53.25%` M3 vs `53.20%` M2 and `53.41%` M4; AUROC identical at `0.9157–0.9158`).

### 3. Directional Relation Discrimination

All **`3,452`** reachable gold directed pairs $A \to B$ on `internal_dev` have an eligible benchmark-negative reverse $B \to A$ (`0` bidirectional gold pairs, `0` missing reverse candidates; [directional_diagnostics.csv](file:///home/kubra/cmpe586/reports/stage6/directional_diagnostics.csv)).

![Directional Discrimination](figures/fig8_directional_discrimination.png)

All five fine-tuned models cleanly rank the true causal direction ahead of its reverse **`94.38%–94.67%`** of the time (`M0 = 94.38%`, `M1 = 94.64%`, `M2 = 94.67%`, `M3 = 94.61%`, `M4 = 94.47%`) with mean probability margins `+0.57` to `+0.58` and tiny reverse-direction FPRs (`0.23%–0.46%` at dev-tuned threshold: `8–16` FPs out of `3,452`). Intermediate MLM slightly improves frozen directional ranking (`M0 = 92.76%` → `M2/M3/M4 = 93.31%–93.34%`), with no separation between `M3` and `M2/M4`.

### 4. Qualitative Paired Error Analysis (Fine-Tuned M0–M4 on `internal_dev`)

Total disagreement counts across all `171,998` candidate pairs ([error_analysis.json](file:///home/kubra/cmpe586/reports/stage6/error_analysis.json)):
- `M3 TP & M2 FN`: `63` | `M2 TP & M3 FN`: `45` (net `+18` TPs for `M3`, offset by `+63` more FPs: `4,166` vs `4,103`).
- `M3 TP & M4 FN`: `77` | `M4 TP & M3 FN`: `46` (net `+31` TPs for `M3`, offset by `+145` more FPs: `4,166` vs `4,021`).
- `M3 causal-participant FP avoided by M2 or M4`: `407` | `M3 TN avoiding M2 or M4 FP`: `389`.
- `Cross-sentence disagreements (M2/M3/M4)`: `98` | `Directional ranking disagreements (M2/M3/M4)`: `42`.

Representative balanced examples (all 8 requested categories occurred naturally):
1. **`M3` TP, `M2` FN (cross-sentence `PRECONDITION`, `sdist = 5`):** *British Expedition to Abyssinia* — `rescue [S0] → described [S5]` (`M0=0.85 [1], M1=0.75 [0], M2=0.59 [0], M3=0.78 [1], M4=0.76 [1]`). Both `M3` and `M4` clear `0.75` while `M2` under-scores this long-distance reporting precondition.
2. **`M2` TP, `M3` FN (within-sentence `CAUSE`, `sdist = 0`):** *Battle of Mahidpur* — `war → lost` (*"At the conclusion of this Third Anglo-Maratha War, the Holkars lost much of their territory..."*; `M0=0.82 [1], M1=0.61 [0], M2=0.78 [1], M3=0.67 [0], M4=0.79 [1]`). `M3` misses an explicit within-sentence `CAUSE` edge caught by `M0, M2, M4`.
3. **`M3` TP, `M4` FN (backward-order cross-sentence `PRECONDITION`, `sdist = 4`):** *2015 Pan American Games* — `organized [S4] → Games [S0]` (`M0=0.63 [0], M1=0.74 [0], M2=0.64 [0], M3=0.76 [1], M4=0.64 [0]`). Only `M3` crosses `0.75` on this backward-order link.
4. **`M4` TP, `M3` FN (backward-order within-sentence `PRECONDITION`, `sdist = 0`):** *2012 Afar region tourist attack* — `carried out → told` (*"...told Reuters the attack was carried out..."*; `M0=0.85 [1], M1=0.68 [0], M2=0.70 [0], M3=0.67 [0], M4=0.80 [1]`). `M4` and `M0` catch it while `M3` and `M2` miss.
5. **`M3` causal-participant FP avoided by `M2/M4` (`gold = 0`, both causal participants, `sdist = 4`):** *1992 Los Angeles riots* — `riots [S0] → sent [S4]` (*"With local police overwhelmed... Governor sent [National Guard]"*; `M0=0.84 [1], M1=0.68 [0], M2=0.59 [0], M3=0.79 [1], M4=0.66 [0]`). Notably, this is semantically plausible and may reflect either indirect-chain linking or annotation incompleteness rather than a nonsensical error; conversely, *Air Lanka Flight 512* `delayed [S3] → injured [S2]` (`M2=0.65 [0], M3=0.78 [1], M4=0.58 [0]`) is a genuine spurious backward link between two causal participants.
6. **`M3` corrects control FP (`gold = 0`, both causal participants, `sdist = 4`):** *Blues Train* — `travelling [S2] → travels [S6]` (`M0=0.34 [0], M1=0.74 [0], M2=0.63 [0], M3=0.53 [0], M4=0.75 [1]`), and *Battle of Mahidpur* `signed on [S8] → lost [S10]` (`M3=0.59 [0], M4=0.78 [1]`).
7. **Cross-sentence disagreement (`sdist = 2`, `PRECONDITION`):** *2009 Nevsky Express bombing* — `bombing [S0] → stated [S2]` (`M0=0.67 [0], M1=0.64 [0], M2=0.63 [0], M3=0.77 [1], M4=0.77 [1]`).
8. **Directional disagreement (`sdist = 0`, `PRECONDITION`):** *New York City draft riots* — `express → turned` (*"Initially intended to express anger at the draft, the protests turned into a race riot..."*; forward vs reverse: `M3` ranks `0.719 > 0.718` barely correct, while `M0, M1, M2, M4` all rank the reverse higher, e.g., `M4`: `0.571 < 0.750`); conversely, on *2005 SAFF Gold Cup* `defeating [S4] → contested [S5]`, `M4` reverses (`0.395 < 0.423`) while `M0–M3` rank forward higher.

Across all categories, `M3`'s wins and losses against `M2` and `M4` are closely balanced near the decision boundary (`p ≈ 0.65–0.80`), visually reinforcing the quantitative finding that the encoders produce highly similar fine-tuned decision surfaces.

---

## E. Verification and Reproducibility

- **Automated Test Suite:** `PYTHONPATH=. .venv/bin/pytest -v tests/` → **`57 passed in 67.02s`** (`0` failures, `0` skipped), combining all 49 Stage 1–5 tests with 8 new Stage 6 tests in [tests/test_stage6_analysis.py](file:///home/kubra/cmpe586/tests/test_stage6_analysis.py).
- **Fairness Audit ([fairness_audit.json](file:///home/kubra/cmpe586/reports/stage6/fairness_audit.json)):** All provenance SHA-256 checks passed (`M0–M4`), all 5 models shared identical `init_pair_head_sha256` (`37212d0ecb876250...`), identical frozen & fine-tuned data-order SHA-256 hashes, `0` AMP skips, exact `171,998` candidate alignment, exact checkpoint reload (`max |Δlogit| = 0.00e+00` on all fine-tuned runs), and `held_out_eval_accessed = false`.
- **Exact Reproduction Commands:**
  ```bash
  .venv/bin/python scripts/run_stage6.py --config configs/stage6.yaml
  .venv/bin/python scripts/analyze_stage6.py --config configs/stage6.yaml
  PYTHONPATH=. .venv/bin/pytest -v tests/
  ```
- **Stage 6 Artifacts:** [configs/stage6.yaml](file:///home/kubra/cmpe586/configs/stage6.yaml), [reports/stage6/summary.json](file:///home/kubra/cmpe586/reports/stage6/summary.json), [reports/stage6/baseline_comparison.csv](file:///home/kubra/cmpe586/reports/stage6/baseline_comparison.csv), [reports/stage6/paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage6/paired_effect_sizes.csv), [reports/stage6/bootstrap_intervals.csv](file:///home/kubra/cmpe586/reports/stage6/bootstrap_intervals.csv), [reports/stage6/training_history.csv](file:///home/kubra/cmpe586/reports/stage6/training_history.csv), [reports/stage6/stratified_results.csv](file:///home/kubra/cmpe586/reports/stage6/stratified_results.csv), [reports/stage6/participant_group_fpr.csv](file:///home/kubra/cmpe586/reports/stage6/participant_group_fpr.csv), [reports/stage6/directional_diagnostics.csv](file:///home/kubra/cmpe586/reports/stage6/directional_diagnostics.csv), [reports/stage6/fairness_audit.json](file:///home/kubra/cmpe586/reports/stage6/fairness_audit.json), [reports/stage6/error_analysis.json](file:///home/kubra/cmpe586/reports/stage6/error_analysis.json), [reports/stage6/execution_log.json](file:///home/kubra/cmpe586/reports/stage6/execution_log.json), [reports/stage6/progress_report_evidence.md](file:///home/kubra/cmpe586/reports/stage6/progress_report_evidence.md), document-level event-pair predictions under `reports/stage6/event_predictions/`, checkpoints under `checkpoints/stage6/{M0..M4}/`, and 8 PNG+PDF figures under `reports/stage6/figures/`.

---

## F. Remaining Limitations

1. **Single training seed (`seed = 42`):** Exploratory document-level bootstrap intervals capture document sampling variance conditional on one intermediate MLM seed and one downstream fine-tuning seed, **not** seed-to-seed variance.
2. **Development-set selection bias:** Both best epoch and classification threshold were chosen on `internal_dev`; independent `held_out_eval` performance has not yet been measured.
3. **Limited intermediate MLM corpus & budget:** `500` intermediate updates over `2,988` windows (`~861k` subwords) expose `M3` to `55,187` more true causal targets than `M2` (`140,563` vs `85,376`) — a modest contrast relative to `8` epochs of supervised downstream fine-tuning over `1.92M` mention pairs/epoch.
4. **Threshold discretization:** Grid-based threshold selection (`0.75` vs `0.80`) shifts operating points noticeably between `M0/M1` and `M2–M4`, underscoring why threshold-free AP and matched-precision checks must accompany F1.
5. **Annotation & architecture scope:** The minimal `[h_A; h_B]` classifier deliberately omits explicit distance or discourse-structure features to isolate encoder representations; absolute F1 (~`36.4%`) reflects this controlled minimal probe rather than a specialized SOTA graph architecture.

---

## G. Recommended Stage 7 Plan (Multi-Seed Verification & Final Held-Out Evaluation)

1. **Preserve the matched-budget three-seed protocol (`seeds = 42, 137, 2026`) by default** — including reporting negative/null findings transparently rather than searching for favorable post-hoc tweaks:
   - Run intermediate MLM (`M1–M4`) for seeds `137` and `2026` (`8` MLM runs × `4.10 min` ≈ `~32.8 min`).
   - Run frozen probes and end-to-end fine-tuning (`M0–M4`) for seeds `137` and `2026` (`10` frozen × `2.2 min` ≈ `22 min`; `10` end-to-end × `5.1 min` ≈ `51 min`) — total Stage 7 compute **~1.8 hours** on the local RTX 3060.
   - Aggregate mean ± std across the 3 paired seeds on `internal_dev`, lock each model's dev-selected checkpoint and threshold, and execute **one single, final, un-tuned evaluation on `held_out_eval`** (`710` documents).
2. **Optional post-confirmation diagnostic ablation (only *after* locking the 3-seed primary comparison):** If the 3-seed result confirms null end-to-end separation (`M3 ≈ M2 ≈ M4`) while frozen probing retains a small `M3` F1 margin, two scientifically informative follow-up ablations for the final paper would be: (a) a **low-data downstream regime** (e.g., `10%–25%` of labeled training documents, where supervised fine-tuning is less likely to overwrite intermediate MLM representations), and (b) **higher intermediate MLM budget** (e.g., `1,500` updates) or **paired-span relational MLM** (masking both endpoints of a causal edge jointly) to test whether token-level participation masking is fundamentally weaker than pair-level relational masking.
