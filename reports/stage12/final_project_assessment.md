# Final Project Assessment: Scientific Synthesis of Stages 1–12

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Backbone:** `distilroberta-base` | **Source Corpus:** MAVEN-ERE v1.0 (Wikipedia) | **External Transfer Benchmark:** EventStoryLine v0.9 (ECB+ News)  
**Scope:** Complete 12-stage empirical investigation (Stages 1–10 pure MLM masking; Stage 11 explicit directional relational auxiliary supervision; Stage 12 external cross-corpus transfer).

---

## 1. Separation of Evidence Tiers

To maintain strict scientific hygiene, this synthesis explicitly separates three distinct evidence tiers and **never** compares raw absolute F1 scores across incompatible dataset schemas (MAVEN-ERE directed event-level ECI vs. EventStoryLine v0.9 undirected mention-level ECI):

1. **Confirmatory Held-Out Evidence (Stage 10 — MAVEN-ERE `held_out_eval`, 710 unseen documents, 84 locked checkpoints):** Pre-registered, single-access evaluation of the original research question across `M0`–`M6` and three training seeds (`42, 137, 2026`), using dev-locked checkpoints and thresholds without any recalibration.
2. **Exploratory Same-Corpus Follow-Up Evidence (Stages 7–9B & Stage 11 — MAVEN-ERE `internal_dev`, 291 documents):** Diagnostic ablations (implementation audit, readout capacity, low-supervision regimes, 3,000-update scaling, representation probes) and the Stage 11 explicit relational auxiliary objective (`M2`, `M7`, `M8`). Because `internal_dev` informed earlier design decisions, Stage 11 is strictly exploratory; MAVEN-ERE `held_out_eval` was **never** accessed in Stage 11 or Stage 12.
3. **External Cross-Corpus Transfer Evidence (Stage 12 — EventStoryLine v0.9, 20 unseen news topics in 5-fold CV, 270 downstream runs):** Out-of-distribution transfer of locked Stage 11 (`M0`, `M2-S11`, `M7`, `M8`) and Stage 9B (`M2-S9B`, `M3`–`M6`) encoders to an independent news ECI corpus with zero document overlap against MAVEN-ERE `train`.

---

## 2. Synthesis Around the Three Core Scientific Questions

### Question A: Does causal-guided MLM masking improve downstream ECI?

**Answer: No — not on MAVEN-ERE held-out data (confirmatory) and not consistently in external cross-corpus transfer to EventStoryLine v0.9.**

Before testing the hypothesis cleanly, Stages 1–4 discovered a critical methodological pitfall: reserving 50% of MLM targets for causal triggers caused **policy collapse** (generic event masking `M2` and causal masking `M3` selected identical event positions in `90.13%` of windows because only `8.47%` of subwords are event triggers and `4.19%` are causal triggers). Introducing a dynamic-programming **shared 25% event budget** (`M2`–`M6` share identical event token quotas and identical non-event targets) reduced identical selections to `9.32%`, increased `M3` causal target share by **+65%** over `M2` (`20.24%` vs. `12.29%`), and allowed `M5` (maximum-weight independent-set causal-pair masking) to raise visible causal partner rates substantially while holding `M6` as a matched shuffled-edge control.

Under this rigorously controlled design:

- **Confirmatory MAVEN-ERE `held_out_eval` (Stage 10, primary `finetuned relational_h128`, 3 seeds, 2,000 paired doc-bootstrap resamples):**
  - All seven encoders (`M0`–`M6`) clustered within **0.46 pp E2E F1** (`36.49%`–`36.95%`) and **0.20 pp E2E AP** (`29.45%`–`29.64%`).
  - `M3 − M2`: **−0.29 ± 0.30 pp F1** (`0/3` seeds, 95% CI `[-0.60, +0.01]`, $p_{\text{Holm}} = 0.207$), `−0.12 pp AP`.
  - `M3 − M4`: **−0.46 ± 0.43 pp F1** (`1/3` seeds, 95% CI `[-0.84, -0.09]`, $p_{\text{Holm}} = 0.072$), `−0.01 pp AP`.
  - `M5 − M2`: **−0.04 ± 0.33 pp F1** (`2/3` seeds, 95% CI `[-0.30, +0.21]`, $p_{\text{Holm}} = 0.757$), `−0.01 pp AP`.
  - `M5 − M6`: **−0.15 ± 0.44 pp F1** (`1/3` seeds, 95% CI `[-0.42, +0.12]`, $p_{\text{Holm}} = 0.554$), `−0.07 pp AP`.
  - In frozen `relational_h128` on `held_out_eval`, general domain MLM (`M1 − M0 = +0.61 pp F1 / +0.96 pp AP`) and event MLM (`M2 − M0 = +0.44 pp F1 / +1.16 pp AP`) improved representations over `M0`, but true causal guidance added no reproducible gain over shuffled controls (`M3 − M4 = +0.14 ± 1.09 pp F1 / −0.02 pp AP`; `M5 − M6 = −0.23 ± 0.75 pp F1 / −0.03 pp AP`). The secondary `concat_h256` readout confirmed the same null result across both frozen and fine-tuned modes.
- **External EventStoryLine v0.9 Transfer (Stage 12, secondary masking matrix `M2-S9B`, `M3`–`M6`, 3 seeds):**
  - Neither `M3` nor `M5` showed any Layer-6 linear probe transfer (`Probe C` directional accuracy: `M2-S9B = 65.75%`, `M3 = 65.72%`, `M5 = 66.20%`).
  - Fine-tuned ESL E2E F1 was null (`M3 − M2-S9B = −0.09 pp`, `M3 − M4 = −0.13 pp`, `M5 − M2-S9B = +0.23 pp`, `M5 − M6 = +0.59 pp`, all topic $p > 0.43$). Frozen `M3` showed a thresholded F1 uptick (`+0.59 pp` vs. `M4`, topic $p = 0.018$) contradicted by a negative AP delta (`−0.54 pp`, `0/3` seeds), confirming threshold/operating-point variance rather than causal representation gain.

**Bottom line for Question A:** The original research hypothesis is **not supported** under the tested pure MLM masking protocols.

---

### Question B: Why did causal masking fail to produce a consistent improvement in the original experiments?

Stages 7–11 systematically tested six competing explanations for the null result, separating explanations **ruled out or strongly weakened by direct evidence** from the **leading remaining mechanistic explanation**:

| Competing Explanation | Experimental Test (Stages) | Verdict & Supporting Evidence |
|---|---|---|
| **1. Implementation, weight-transfer, or alignment bug** | Stage 7 deep audit + 57–100 automated unit/integration tests + SHA-256 checkpoint verification | **Ruled out.** Zero result-affecting bugs; exact weight transfer verified; all masking fairness audits passed with 0 violations. |
| **2. Co-masking of both causal endpoints (participant-only masking limitation)** | Stage 8B, 9B, 10 (`M5` independent-set causal-pair masking vs. `M6` shuffled-edge control) | **Weakened as a sufficient explanation.** `M5` dramatically increased visible causal partners and reproducibly improved causal-trigger MLM reconstruction accuracy, yet still yielded `−0.15 pp` vs. `M6` on Stage 10 `held_out_eval` (`p_Holm = 0.554`). Proximity-controlled partner-visibility diagnostics (Stage 9A/9B) further showed no measurable `M5` reconstruction advantage over `M6` once sentence proximity was matched. |
| **3. Limited downstream classifier readout capacity** | Stage 8A, 9B, 10 (`relational_h128` `[h_A; h_B; h_A-h_B; h_A*h_B]` vs. `concat_h256` `[h_A; h_B]`) | **Weakened.** `relational_h128` consistently improved absolute ECI scores across *all* encoders, but did not reveal any hidden causal-masking advantage for `M3` or `M5`. |
| **4. Downstream fine-tuning overwhelming intermediate encoder differences** | Stage 6, 8A, 9B, 10 (frozen probes + 10%/25% reduced downstream supervision) | **Partially relevant for explicit relational supervision (Stage 11), but weakened for pure MLM masking.** Pure masking (`M3`, `M5`) already failed to beat shuffled controls (`M4`, `M6`) even with **frozen encoders**, linear diagnostic probes, and **10%–25% supervision**. |
| **5. Insufficient intermediate MLM training budget (500 updates too short)** | Stage 9A (6× scaling from 500 to 3,000 updates on MAVEN-ERE) | **Weakened within the 2,622-doc corpus.** Longer MLM training improved token reconstruction but produced no consistent downstream causal advantage; `M3` showed causal-trigger exposure saturation and degraded frozen performance at 3,000 updates. (Remains open only at much larger corpus scales.) |
| **6. Objective mismatch between token-level MLM and directed pairwise causality** | Stage 7–10 diagnostics + Stage 11 (`M7` explicit directional auxiliary loss vs. `M2`, `M8`) + Stage 12 ESL probes | **Leading supported explanation (with important caveats).** Token reconstruction rewards predicting lexical fillers from local context regardless of directed causal structure. Replacing implicit causal masking with an explicit directional pair objective (`M7`) immediately produced large frozen representation and directional-probe gains on both MAVEN-ERE (Stage 11) and unseen ESL news articles (Stage 12 `Probe C`: `+4.89 pp` vs. `M2-S11`, `+3.01 pp` vs. `M8`), whereas pure masking (`M3`, `M5`) produced near-zero probe changes. |

---

### Question C: Does explicit relational supervision produce transferable improvements?

**Answer: Yes at the frozen representation level for directed causal asymmetry and participant-matched edges; No for end-to-end fine-tuning or standard undirected ESL F1.**

Comparing exploratory same-corpus results (Stage 11) against external cross-corpus transfer (Stage 12) yields a remarkably coherent mechanistic picture:

1. **Same-Corpus Exploratory Findings (Stage 11 — MAVEN-ERE `internal_dev`, $\lambda = 1.0$, 3 seeds):**
   - **Frozen 100% ECI (Outcome C):** `M7` significantly outperformed both `M2` (**+1.85 ± 0.33 pp F1**, **+1.79 ± 0.52 pp AP**, **+2.74 pp PM-AP**, `3/3` seeds) and rewired control `M8` (**+0.71 ± 0.48 pp F1**, **+1.08 ± 0.58 pp AP**, **+1.49 pp PM-AP**, `3/3` seeds), with strong gains on independent directional probes.
   - **Full Fine-Tuning 100%:** The advantage completely vanished (`M7 − M2 = −0.31 ± 0.17 pp F1`, `0/3` seeds; `M7 − M8 = −0.44 ± 0.05 pp F1`, `0/3` seeds).
   - **Low-Supervision vs. Annotation-Budget-Matched 25%:** Reduced downstream supervision *after full-corpus auxiliary training* favored `M7` (`10%`: `+2.67 pp` frozen / `+2.41 pp` FT vs. `M2`; `+1.74 pp` frozen / `+1.23 pp` FT vs. `M8`), reflecting additional gold-annotation exposure rather than data-free transfer. Under a **strictly annotation-budget-matched 25% experiment**, fine-tuned gains disappeared completely (`M7_25% − M2 = −0.42 pp F1`, `M7_25% − M8_25% = −0.44 pp F1`, `0/3` seeds).
2. **External Cross-Corpus Transfer Findings (Stage 12 — EventStoryLine v0.9, 20 unseen news topics, 3 seeds):**
   - **Independent Layer-6 Linear Probes confirm genuine out-of-distribution transfer of directed relational geometry:** Even on unseen news articles with `43.25%` MAVEN-OOV trigger types and `0` overlapping documents, `M7` outperformed `M2-S11` and `M8` across **all 3/3 seeds** on **ESL Probe C (Directionality)**: `69.91%` DirAcc / `75.92%` AP / `77.00%` AUROC (`+4.89 pp` DirAcc vs. `M2-S11`; **`+3.01 pp` DirAcc vs. `M8`**) and **ESL Probe B (Participant-Matched Undirected Edge)**: `37.91%` AP / `63.74%` AUROC (`+1.67 pp` AP / `+2.89 pp` AUROC vs. `M2-S11`; **`+0.62 pp` AP / `+1.95 pp` AUROC vs. `M8`**).
   - **Primary Undirected ESL E2E F1 shows Outcome D (no gain):** Frozen `M7` scored `37.33%` F1 vs. `38.33%` `M2-S11` (`−1.00 pp`, $p_{\text{Holm}} = 0.610$) and `38.11%` `M8` (`−0.78 pp`, $p_{\text{Holm}} = 0.610$), despite slightly edging `M2-S11` on threshold-free AP (`+0.65 pp`, 3/3 seeds) and PM-AP (`+0.91 pp`). Three concrete factors explain this gap: (i) undirected symmetric scoring discards `M7`'s directional signal; (ii) ESL's selective `PLOT_LINK` schema penalizes MAVEN-calibrated participation priors (`Probe A` AP `75.58%` vs. `76.32%` `M2-S11`); and (iii) two-topic dev thresholding placed frozen `M7` at a conservative lower-recall operating point (`42.89%` vs. `46.20%`).
   - **End-to-End Fine-Tuning on ESL confirms Stage 11:** Full fine-tuning erased any `M7` advantage over `M8` (`M7 − M8 = −0.68 pp` F1, `−0.75 pp` AP, `0/3` seeds), confirming that supervised target-corpus adaptation absorbs frozen relational initialization gains at this model scale.

---

## 3. Master Cross-Stage Evidence Table

| Stage | Evidence Tier | Benchmark & Protocol | Key Contrast | Metric & Result (3-Seed Mean) | Scientific Takeaway |
|---|---|---|---|---|---|
| **1–4** | Design Audit | MAVEN-ERE `train` masking | Shared 25% event cap (`M3` vs `M2`) | Identical windows `90.13% → 9.32%`; `+65%` causal targets | Eliminated masking-policy collapse before training. |
| **7–9A** | Diagnostic Dev | MAVEN-ERE `internal_dev` | 500 → 3,000 updates; `relational_h128`; 10%/25% data | No consistent `M3`/`M5` gain; `M3` saturates at 3k | Weakened bug, readout, fine-tuning, and short-budget explanations. |
| **10** | **Confirmatory Held-Out** | MAVEN-ERE `held_out_eval` (directed event E2E, FT `relational_h128`) | `M3−M2`, `M3−M4`, `M5−M2`, `M5−M6` | `−0.29`, `−0.46`, `−0.04`, `−0.15 pp` F1 (all $p_{\text{Holm}} \ge 0.072$) | **Confirms null result** for pure causal MLM masking. |
| **11** | Exploratory Same-Corpus | MAVEN-ERE `internal_dev` (directed event E2E, `relational_h128`) | `M7−M2` / `M7−M8` (Frozen vs FT vs 25%-matched FT) | Frozen: **`+1.85` / `+0.71 pp` F1**; FT: `−0.31` / `−0.44 pp`; Matched 25% FT: `−0.42` / `−0.44 pp` | Explicit directional objective improves frozen representations (**Outcome C**), erased by fine-tuning. |
| **12** | **External Transfer** | EventStoryLine v0.9 (undirected mention E2E, 20 unseen topics) | `M7−M2-S11` / `M7−M8` (Frozen primary; FT secondary) | Frozen F1: `−1.00` / `−0.78 pp` ($p_{\text{Holm}}=0.610$); Frozen AP: `+0.65` / `+0.24 pp`; FT vs `M8`: `−0.68 pp` F1 | **Outcome D** on undirected ESL F1 & fine-tuning; no transfer from `M3`/`M5`. |
| **12** | **External Transfer (Probes)** | EventStoryLine v0.9 Layer-6 OOF linear probes (20 unseen topics) | `M7−M2-S11` / `M7−M8` (`Probe C` DirAcc; `Probe B` PM-Edge AP) | Probe C: **`+4.89` / `+3.01 pp` DirAcc** (`3/3` seeds); Probe B: **`+1.67` / `+0.62 pp` AP** (`3/3` seeds) | **True directional & PM-edge geometry transfers cross-corpus**, hidden by undirected ESL F1 & erased by FT. |

---

## 4. Final Recommendation for the Research Paper / Course Report

**Conclude the experimental investigation after Stage 12.** All 12 stages form a complete, publication-grade scientific arc without requiring any further training stages:

1. **Keep the original hypothesis front and center without retrospective rewriting:** Frame the paper honestly as a rigorously controlled negative-result-plus-mechanistic-follow-up study showing that **changing *which* event tokens are masked in pure MLM (`M3`, `M5`) fails to improve downstream ECI** on both locked MAVEN-ERE held-out data (Stage 10) and external EventStoryLine transfer (Stage 12), despite clean experimental controls and improved MLM trigger reconstruction.
2. **Present the methodological contributions explicitly:** (i) diagnosing and fixing masking-policy collapse via dynamic-programming shared event budgets; (ii) matched shuffled-participant (`M4`), shuffled-edge (`M6`), and constrained rewired-graph (`M8`) controls; and (iii) multi-seed, paired cluster-bootstrap evaluation separating document/topic sampling uncertainty from seed variance.
3. **Present Stages 11–12 as the mechanistic payoff:** Explicit directional relational supervision (`M7`) validates the **objective-mismatch hypothesis** at the representation level—producing consistent frozen probe gains on both MAVEN-ERE and out-of-distribution EventStoryLine (`+4.89 pp` / `+3.01 pp` directional accuracy across 3/3 seeds)—while honestly documenting its practical boundaries (gains disappear under full fine-tuning, under strictly matched annotation budgets, and under standard undirected ESL E2E F1 due to schema/symmetry mismatch and two-topic threshold sensitivity).
