# Stage 8B Report — Actual Causal-Pair-Guided Masking (`M5` vs `M6`)

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Stage:** 8B (Edge-Aware Masking Design, Validation Gate, Matched 500-Update MLM, and Downstream Evaluation)  
**Date:** 2026-12-07  
**Encoders Compared:** `M0` (base), `M1` (random MLM), `M2` (generic event), `M3` (causal participant), `M4` (shuffled participant), **`M5` (actual causal-pair-guided)**, **`M6` (matched shuffled-edge control)**  
**Evaluation Split:** `internal_dev` (`291` documents, `326` windows, `171,998` candidate pairs, `3,505` gold directed causal pairs, `3,452` in-window reachable) — **`held_out_eval` strictly untouched (`held_out_eval_accessed = false`)**

---

## 1. Executive Summary

Stage 8B directly tested whether coordinating MLM masking decisions using **actual directed causal edges** (`M5`) improves downstream event causality identification beyond participant-only masking (`M3`), generic event masking (`M2`), and a topology- and proximity-matched shuffled-edge control (`M6`), without modifying the MLM objective, Transformer architecture, or 500-update training budget:

1. **Critical Diagnosis of `M3` & Validated `M5`/`M6` Manipulation (Training Gate: 5/5 PASSED):**
   - Preliminary feasibility auditing revealed that Stage 5's participant-only masking (`M3`) **simultaneously masked BOTH endpoints of `55.13%` of in-window causal edges**, leaving only **`29.26%`** of masked causal triggers with an unselected true causal partner (`38.91%` post-80/10/10 corruption; `15.15%` with all partners visible) — *half* the partner visibility of generic event masking (`M2`: `67.10%` post-corruption).
   - Our **balanced bidirectional independent-set policy (`M5`)** paired with an **isomorphic/rewired non-causal G2 shuffled-edge control (`M6`, `96.81%` pure G2 edges)** passed all 5 Training Gate checks across 9 multi-seed realizations (`3` seeds × `3` exposures):
     - Exact total MLM (`124,024`, `15.00%`) and event-token (`30,837`, `24.86%`) budget parity across `M2–M6` (`0` violations).
     - Tight marginal causal exposure (`M5 = 12.77%` vs `M6 = 12.63%`, `Δ = 0.14 pp`), coordinated pairs (`12,568` vs `12,356`), protected partner tokens (`18,014` vs `18,017`), target length (`1.187` vs `1.184`), and graph degrees (`1.82/4.41` vs `1.89/4.19`).
     - Massive true causal partner visibility contrast: post-80/10/10 any partner visible **`92.89%`** (`M5`) vs **`66.89%`** (`M6`, `+26.0 pp`) vs **`38.91%`** (`M3`, `+54.0 pp`); all partners visible **`90.55%`** (`M5`) vs **`36.54%`** (`M6`, `+54.0 pp`) vs **`15.15%`** (`M3`, `+75.4 pp`); co-masked true edges **`3.87%`** (`M5`) vs **`23.61%`** (`M6`) vs **`55.13%`** (`M3`).
     - Strong observable sequence separation: `M5 vs M6` mean event-target Jaccard **`0.3941`** on edge windows, with only **`6.28%`** identical corrupted input sequences.

2. **Intermediate MLM Reconstruction Results (`500` Matched Updates, Seed 42):**
   - `M5` and `M6` completed `500` matched optimizer updates with exact Stage 5 starting weights, exposure order, event quota, and non-event hashes, `0` AMP skips, and `0.0` MLM-to-downstream transfer error.
   - `M5` achieved the **highest fixed-dev causal-trigger MLM accuracy (`61.24%` vs `M6 = 59.29%`, `M3 = 60.00%`, `M2 = 59.65%`)** and the **largest paired partner-visibility CE benefit (`ΔCE = +0.0188` vs `M6 = +0.0164`, `M3 = +0.0127`)** on `1,123` paired `internal_dev` items.

3. **Downstream Event Causality Identification (`100%` Data, Seed 42): No Consistent `M5` Advantage:**
   - **Primary readout (`relational_h128`, `393,473` params):**
     - **Fine-Tuned:** `M5 = 37.04% F1 / 30.29% AP` (PM-AP `54.74%`) vs `M6 = 37.31% / 30.15%` (`M5 − M6 = -0.28 pp F1 [p=0.457], +0.14 pp AP [p=0.496]`), `M3 = 37.12% / 30.52%` (`M5 − M3 = -0.08 pp F1, -0.23 pp AP`), `M2 = 37.41% / 30.59%` (`M5 − M2 = -0.38 pp F1, -0.29 pp AP`), `M4 = 36.98% / 30.69%`.
     - **Frozen:** `M5 = 34.24% F1 / 27.67% AP` vs `M6 = 34.48% / 27.66%` (`M5 − M6 = -0.24 pp F1, +0.003 pp AP`), `M3 = 34.58% / 27.77%`, `M2 = 34.83% / 27.79%`.
   - **Reference readout (`concat_h256`, `393,729` params):**
     - **Fine-Tuned:** `M5 = 36.52% F1 / 29.02% AP` (modest positive bump: `M5 − M6 = +0.17 pp F1 [p=0.435], +0.42 pp AP [p<0.001]`; `M5 − M2 = +0.16 pp F1, +0.37 pp AP [p=0.007]`; `M5 − M3 = +0.09 pp F1, +0.23 pp AP [p=0.188]`).
     - **Frozen:** Completely flat (`M5 = 33.58% / 26.23%` vs `M6 = 33.66% / 26.23%`, `M3 = 33.78% / 26.29%`).
   - **Representation & probe diagnostics explain why:** Pre-FT Layer-6 representations of `M5` and `M6` still differ by only **`3.47%` relative L2 (`cos = 0.99941`, `CKA = 0.99928`)** — nearly identical to Stage 7's `M3 vs M2` (`3.81%`) — and Layer-6 linear probes are flat across `M2–M6` (linear participant-matched edge AP `33.47%–33.63%`).

**Bottom-line verdict (Section 12):** Stage 8B cleanly rules out a weak experimental manipulation—`M5` genuinely preserved causal partner context during MLM—yet actual causal-pair-guided masking **has not demonstrated a consistent downstream ECI advantage over `M2`, `M3`, or `M6` at 500 updates**. Because pre-FT representation divergence remains tiny (`3.5%` rel-L2) while MLM dev loss has not yet converged, **Stage 9A (longer matched MLM training: `1,500–3,000` updates on `M2, M3, M5, M6`)** is the decisive next experiment to resolve H2.

---

## 2. Masking Algorithm & Validation Summary

Full technical details, feasibility tables, and real MAVEN-ERE examples (both successful separation on *2009 Hong Kong Cricket Sixes* and documented collapse/fallback cases on *Wakestock* and *1962 Rangoon University protests*) are documented in [masking_design.md](file:///home/kubra/cmpe586/reports/stage8b/masking_design.md), [masking_feasibility.json](file:///home/kubra/cmpe586/reports/stage8b/masking_feasibility.json), [masking_audit.csv](file:///home/kubra/cmpe586/reports/stage8b/masking_audit.csv), and [masking_examples.json](file:///home/kubra/cmpe586/reports/stage8b/masking_examples.json).

| Condition | Event Share (%) | True Causal Share (%) | Any Partner Vis. (Pre / Post 80/10/10) | ALL Partners Vis. (Pre / Post) | Edges Both Masked (Pre) | 6-Ep Unique Causal Cov. | 6-Ep 100% Saturated |
|---|---:|---:|---:|---:|---:|---:|---:|
| **M2** | `24.86` | `12.29` | `62.62% / 67.10%` | `32.33% / 36.41%` | `23.51%` | `92.88%` | `5.31%` |
| **M3** | `24.86` | `20.23` | `29.26% / 38.91%` | `10.56% / 15.15%` | **`55.13%`** | `98.58%` | **`38.84%`** |
| **M4** | `24.86` | `12.26` | `63.44% / 67.90%` | `34.02% / 38.07%` | `22.05%` | `66.65%` | `19.62%` |
| **M5** | **`24.86`** | **`12.77`** | **`91.50% / 92.89%`** | **`89.95% / 90.55%`** | **`3.87%`** | **`91.39%`** | **`7.58%`** |
| **M6** | **`24.86`** | **`12.63`** | **`62.30% / 66.89%`** | **`32.60% / 36.54%`** | **`23.61%`** | **`89.74%`** | **`7.80%`** |

![Figure 1: Stage 8B Masking Contrast and Partner Visibility](figures/fig1_masking_contrast_and_visibility.png)

![Figure 2: Stage 8B Budget Parity and M5/M6 Confounder Matching](figures/fig2_exposure_and_confounder_matching.png)

---

## 3. Intermediate MLM Results & Partner-Visibility Diagnostic

Complete MLM metrics across `M0–M6` are in [mlm_results.csv](file:///home/kubra/cmpe586/reports/stage8b/mlm_results.csv) and [partner_visibility_mlm_diag.json](file:///home/kubra/cmpe586/reports/stage8b/partner_visibility_mlm_diag.json). Exact Stage 5 parity (`starting_weights`, `exposure_order_sha256`, `event_quota_sha256`, `non_event_positions_sha256`, `0` AMP skips, `0.0` transfer diff) is verified in [fairness_audit.json](file:///home/kubra/cmpe586/reports/stage8b/fairness_audit.json).

| Cond. | Updates | Train True-Causal Share | Fixed-Dev CE | Fixed-Dev Acc (%) | Causal Trigger Acc (%) | Other Event Acc (%) | Paired Diag. True-Vis CE | Paired Diag. Ctrl-Vis CE | Partner ΔCE (`Ctrl − True`) | Partner ΔAcc (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0** | `0` | `0.00%` | `2.0466` | `57.77` | `52.39` | `50.00` | `2.4962` | `2.4998` | `+0.0036` | `+0.22` |
| **M1** | `500` | `4.16%` | **`1.5228`** | **`67.31`** | `56.81` | `56.47` | `2.2735` | `2.2854` | `+0.0120` | `+0.00` |
| **M2** | `500` | `12.29%` | `1.5466` | `66.88` | `59.65` | **`59.31`** | `2.0043` | `2.0208` | `+0.0165` | `+0.80` |
| **M3** | `500` | `20.24%` | `1.5495` | `66.93` | `60.00` | `57.89` | **`1.9752`** | `1.9879` | `+0.0127` | `+0.59` |
| **M4** | `500` | `12.21%` | `1.5485` | `66.68` | `59.65` | `57.73` | `2.0004` | `2.0147` | `+0.0143` | `-0.73` |
| **M5** | `500` | `12.79%` | `1.5465` | `66.82` | **`61.24`** | `57.26` | `1.9837` | `2.0024` | **`+0.0188`** | `+0.15` |
| **M6** | `500` | `12.62%` | `1.5484` | `66.75` | `59.29` | `57.41` | `1.9822` | `1.9987` | `+0.0164` | `+0.22` |

*Paired diagnostic geometry (`1,123` `internal_dev` items):* True partners had mean token distance `48.5` (`51.3%` within-sentence) vs. distance-matched non-causal G2 distractors at `62.6` (`16.5%` within-sentence), reflecting the same structural MAVEN-ERE G2 within-sentence ceiling (`22.6%`) documented in the training audit. While `M5` showed the highest causal-trigger reconstruction accuracy (`61.24%`) and highest `ΔCE` (`+0.0188`), **per Section 10 we do NOT interpret MLM reconstruction accuracy alone as evidence of causal relation understanding.**

![Figure 3: Fixed-Dev MLM Validation and Partner-Visibility Diagnostic](figures/fig3_mlm_validation_and_partner_diag.png)

---

## 4. Downstream Event Causality Identification Results (`100%` Data, Seed 42)

Full metrics for all 28 runs (`7` encoders × `2` readouts × `2` training modes) are in [downstream_results.csv](file:///home/kubra/cmpe586/reports/stage8b/downstream_results.csv) and [stratified_results.csv](file:///home/kubra/cmpe586/reports/stage8b/stratified_results.csv). Pair-head initialization SHA-256 matched Stage 8A identically for both `relational_h128` (`393,473` params) and `concat_h256` (`393,729` params), with `0` non-finite AMP skips across all 8 new Stage 8B runs.

### Table 4A — Primary Readout: Parameter-Matched Relational Head (`relational_h128`, `internal_dev`, %)

| Mode | Cond. | Thr | E2E F1 | E2E AP | Prec | Rec | PM-Edge AP | Dir. Rank Acc | `CAUSE` Rec | `PRECOND` Rec | In-Window Rec (`3,452`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frozen** | **M0** | `0.70` | `34.05` | `27.32` | `33.24` | `34.89` | `50.41` | `92.87` | `59.00` | `29.91` | `35.43` |
| **Frozen** | **M1** | `0.70` | `34.41` | `27.56` | `32.92` | `36.03` | `51.37` | `92.61` | `64.00` | `30.26` | `36.59` |
| **Frozen** | **M2** | `0.70` | **`34.83`** | `27.79` | `33.55` | `36.21` | `51.66` | `92.84` | `64.17` | `30.43` | `36.76` |
| **Frozen** | **M3** | `0.70` | `34.58` | `27.77` | `33.36` | `35.89` | **`51.83`** | `92.93` | `63.67` | `30.15` | `36.44` |
| **Frozen** | **M4** | `0.65` | `34.39` | **`27.83`** | `29.45` | `41.34` | `51.67` | `92.84` | `68.83` | `35.66` | `41.98` |
| **Frozen** | **M5** | `0.70` | `34.24` | `27.67` | `32.93` | `35.66` | `51.62` | `92.87` | `63.50` | `29.91` | `36.21` |
| **Frozen** | **M6** | `0.65` | `34.48` | `27.66` | `29.61` | `41.26` | `51.80` | **`93.08`** | `69.17` | `35.49` | `41.89` |
| **Fine-Tuned** | **M0** | `0.80` | `36.91` | `30.29` | `31.82` | `43.94` | `54.91` | `94.29` | `66.17` | `39.35` | `44.61` |
| **Fine-Tuned** | **M1** | `0.80` | `37.29` | `30.09` | `32.68` | `43.42` | `54.48` | `94.15` | `66.67` | `38.62` | `44.09` |
| **Fine-Tuned** | **M2** | `0.75` | **`37.41`** | `30.59` | `30.38` | `48.67` | `55.16` | `94.18` | `70.50` | `44.17` | `49.42` |
| **Fine-Tuned** | **M3** | `0.80` | `37.12` | `30.52` | `31.24` | `45.73` | `55.13` | `94.21` | `69.50` | `40.83` | `46.44` |
| **Fine-Tuned** | **M4** | `0.75` | `36.98` | **`30.69`** | `29.36` | `49.96` | **`55.41`** | `94.29` | `74.00` | `44.99` | `50.72` |
| **Fine-Tuned** | **M5** | `0.80` | `37.04` | `30.29` | `32.83` | `42.48` | `54.74` | `94.24` | `65.83` | `37.66` | `43.13` |
| **Fine-Tuned** | **M6** | `0.75` | `37.31` | `30.15` | `30.56` | `47.90` | `54.40` | **`94.32`** | `71.83` | `42.96` | `48.64` |

*(Cross-window recall is identically `0.00%` across all models because the `53 / 3,505` cross-window gold pairs are structurally unreachable by single-window candidate generation; all `3,452` reachable gold pairs are in-window.)*

### Table 4B — Reference Readout: Original Concatenation Head (`concat_h256`, `internal_dev`, %)

| Mode | Cond. | Thr | E2E F1 | E2E AP | Prec | Rec | PM-Edge AP | Dir. Rank Acc | `CAUSE` Rec | `PRECOND` Rec |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Frozen** | **M0** | `0.65` | `33.07` | `25.70` | `29.58` | `37.49` | `48.17` | `92.76` | `61.67` | `32.50` |
| **Frozen** | **M1** | `0.65` | `33.38` | `25.96` | `29.20` | `38.94` | `49.02` | `92.96` | `65.00` | `33.56` |
| **Frozen** | **M2** | `0.65` | `33.42` | `26.25` | `29.29` | `38.92` | `49.36` | `93.31` | `66.33` | `33.25` |
| **Frozen** | **M3** | `0.65` | **`33.78`** | **`26.29`** | `29.63` | `39.29` | **`49.55`** | `93.34` | `66.67` | `33.63` |
| **Frozen** | **M4** | `0.65` | `33.32` | `26.28` | `29.17` | `38.83` | `49.31` | `93.34` | `66.33` | `33.15` |
| **Frozen** | **M5** | `0.65` | `33.58` | `26.23` | `29.42` | `39.12` | `49.34` | `93.31` | `67.00` | `33.36` |
| **Frozen** | **M6** | `0.65` | `33.66` | `26.23` | `29.53` | `39.14` | `49.39` | **`93.37`** | `65.83` | `33.63` |
| **Fine-Tuned** | **M0** | `0.80` | `36.13` | `28.68` | `31.26` | `42.80` | `53.02` | `94.38` | `66.67` | `37.87` |
| **Fine-Tuned** | **M1** | `0.80` | `36.46` | `28.88` | `32.26` | `41.91` | `52.53` | `94.64` | `65.50` | `37.04` |
| **Fine-Tuned** | **M2** | `0.75` | `36.35` | `28.65` | `29.17` | `48.22` | `53.20` | `94.67` | `71.50` | `43.41` |
| **Fine-Tuned** | **M3** | `0.75` | `36.42` | `28.79` | `29.08` | `48.73` | `53.25` | `94.61` | `72.33` | `43.86` |
| **Fine-Tuned** | **M4** | `0.75` | `36.44` | `28.99` | `29.43` | `47.85` | **`53.41`** | `94.47` | `71.83` | `42.89` |
| **Fine-Tuned** | **M5** | `0.75` | **`36.52`** | **`29.02`** | `29.71` | `47.36` | **`53.41`** | **`94.76`** | `71.50` | `42.38` |
| **Fine-Tuned** | **M6** | `0.75` | `36.35` | `28.60` | `29.21` | `48.10` | `53.14` | `94.52` | `71.00` | `43.37` |

![Figure 4: Downstream Event Causality Identification Across M0–M6](figures/fig4_downstream_all_conditions.png)

---

## 5. Key Paired Contrasts (`2,000` Document Bootstrap Resamples, `291` Dev Docs)

Full table in [paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage8b/paired_effect_sizes.csv).

| Mode & Readout | Comparison | ΔF1 (pp) | 95% CI (F1) | `p` (F1) | ΔAP (pp) | 95% CI (AP) | `p` (AP) | ΔPM-AP (pp) |
|---|---|---:|---|---:|---:|---|---:|---:|
| **FT `rel_h128` (Primary)** | **`M5 − M6`** | `-0.28` | `[-0.94, +0.45]` | `0.457` | `+0.14` | `[-0.27, +0.56]` | `0.496` | `+0.34` |
| **FT `rel_h128` (Primary)** | **`M5 − M3`** | `-0.08` | `[-0.94, +0.74]` | `0.874` | `-0.23` | `[-0.82, +0.39]` | `0.474` | `-0.39` |
| **FT `rel_h128` (Primary)** | **`M5 − M2`** | `-0.38` | `[-1.18, +0.49]` | `0.436` | `-0.29` | `[-0.89, +0.29]` | `0.333` | `-0.43` |
| **FT `rel_h128` (Primary)** | **`M6 − M3`** | `+0.19` | `[-0.46, +0.84]` | `0.592` | `-0.37` | `[-0.91, +0.18]` | `0.207` | `-0.74` |
| **Frozen `rel_h128`** | **`M5 − M6`** | `-0.24` | `[-1.03, +0.60]` | `0.643` | `+0.00` | `[-0.23, +0.26]` | `0.914` | `-0.18` |
| **Frozen `rel_h128`** | **`M5 − M3`** | `-0.34` | `[-0.81, +0.18]` | `0.187` | `-0.10` | `[-0.32, +0.16]` | `0.518` | `-0.20` |
| **Frozen `rel_h128`** | **`M5 − M2`** | `-0.59` | `[-0.98, -0.19]` | `0.004` | `-0.13` | `[-0.35, +0.12]` | `0.364` | `-0.04` |
| **FT `concat_h256` (Ref.)** | **`M5 − M6`** | `+0.17` | `[-0.26, +0.60]` | `0.435` | **`+0.42`** | `[+0.16, +0.72]` | `<0.001` | `+0.27` |
| **FT `concat_h256` (Ref.)** | **`M5 − M3`** | `+0.09` | `[-0.39, +0.58]` | `0.702` | `+0.23` | `[-0.12, +0.61]` | `0.188` | `+0.16` |
| **FT `concat_h256` (Ref.)** | **`M5 − M2`** | `+0.16` | `[-0.35, +0.62]` | `0.490` | **`+0.37`** | `[+0.11, +0.69]` | `0.007` | `+0.20` |
| **Frozen `concat_h256`** | **`M5 − M6`** | `-0.08` | `[-0.43, +0.27]` | `0.671` | `+0.01` | `[-0.19, +0.23]` | `0.900` | `-0.05` |
| **Frozen `concat_h256`** | **`M5 − M3`** | `-0.20` | `[-0.56, +0.20]` | `0.353` | `-0.05` | `[-0.22, +0.16]` | `0.647` | `-0.21` |

![Figure 5: Stage 8B Paired Bootstrap Effect Sizes](figures/fig5_paired_effects_stage8b.png)

---

## 6. Scientific Diagnostics: Representation Distances, Linear Probes & Agreement

Full diagnostics in [repr_and_probes.json](file:///home/kubra/cmpe586/reports/stage8b/repr_and_probes.json) and [summary.json](file:///home/kubra/cmpe586/reports/stage8b/summary.json).

### 6.1 Layer-6 Representation Similarity (`internal_dev`, Unmasked)
- **Pre-FT (after 500 MLM updates):**
  - `M5 vs M0`: `cos = 0.99327`, `rel_L2 = 12.39%` (`12.42%` causal vs `12.36%` other), `CKA = 0.99292`.
  - `M6 vs M0`: `cos = 0.99302`, `rel_L2 = 12.65%` (`12.67%` causal vs `12.64%` other), `CKA = 0.99297`.
  - **`M5 vs M6`:** `cos = 0.99941`, **`rel_L2 = 3.47%`** (`3.50%` causal vs `3.44%` other), **`CKA = 0.99928`**.
  - **`M5 vs M3`:** `cos = 0.99932`, `rel_L2 = 3.72%`, `CKA = 0.99921`; **`M5 vs M2`:** `rel_L2 = 3.62%`, `CKA = 0.99923`.
  - **Key takeaway:** Even with a strongly validated edge-guided masking contrast (`M5 vs M6` event Jaccard `0.394`), 500 MLM updates still leave `M5`, `M6`, `M3`, and `M2` clustered within `3.5%–3.8%` relative L2 (`CKA ≥ 0.9992`) with zero causal-vs-other representation selectivity.
- **Post-FT (`relational_h128`):** Fine-tuning shifts Layer-6 representations by **`55.74%` rel-L2 (`cos = 0.8466`, `CKA = 0.8984`)** for `M5` (`54.88%` for `M6`, `55.09%` for `M3`), ~16× larger than the pre-FT `M5 vs M6` gap (`3.47%`).

### 6.2 Stage 7 Linear Diagnostic Probes (Frozen Layer 6, `internal_dev`)

| Probe Family | M0 | M1 | M2 | M3 | M4 | **M5** | **M6** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Probe A: Causal Participation AP (%)** | `73.15` | `73.40` | `73.36` | `73.21` | `73.33` | **`73.46`** | `73.34` |
| **Probe B1: Linear Participant-Matched Edge AP (%)** | `32.51` | `33.36` | `33.53` | **`33.63`** | `33.38` | `33.57` | `33.47` |
| **Probe B2: Linear Reverse-Direction Rank Acc (%)** | `90.67` | `90.18` | `90.79` | **`90.82`** | `90.64` | `90.73` | `90.70` |

### 6.3 Prediction Agreement (`relational_h128`)
- **Frozen:** `M5 vs M6` `r_logit = 0.9980`, matched-top-K Jaccard `89.0%` (`42` vs `40` TP flips); `M5 vs M3` `r_logit = 0.9981`, matched-top-K Jaccard `89.8%` (`34` vs `45` TP flips).
- **Fine-Tuned:** `M5 vs M6` `r_logit = 0.9957`, matched-top-K Jaccard `86.7%` (`65` vs `62` TP flips); `M5 vs M3` `r_logit = 0.9880`, matched-top-K Jaccard `77.6%` (`113` vs `103` TP flips); `M5 vs M2` `r_logit = 0.9901`, matched-top-K Jaccard `79.3%` (`110` vs `113` TP flips).

![Figure 6: Participant-Matched Edge AP and Pre-FT Layer-6 Representation Distances](figures/fig6_participant_matched_and_repr.png)

---

## 7. Remaining Confounders, Limitations & Next-Stage Recommendations

- **Remaining confounders & limitations:**
  1. Single-seed (`42`) `internal_dev` evaluation is exploratory; small `±0.2–0.4 pp` fluctuations (like `M5`'s `+0.42 pp` AP on `concat_h256` vs `-0.29 pp` AP on `relational_h128`) are within single-seed fine-tuning variance.
  2. Structural MAVEN-ERE distance ceiling: non-causal G2 pairs are within-sentence only `6.2%` of the time (matching ceiling `22.6%`) vs. `38.1%` for true edges, so `M5` selected pairs remain closer (`51.6%` within-sentence) than `M6` (`17.0%`). Even with this mild proximity advantage, `M5` did not outperform controls on the primary relational readout.
  3. Annotation incompleteness in MAVEN-ERE means some unannotated G2 pairs used in `M6` may represent weak implicit preconditions.
- **Updated hypothesis assessment:** Detailed in [hypothesis_assessment.md](file:///home/kubra/cmpe586/reports/stage8b/hypothesis_assessment.md).
- **Stage 9A recommendation:** Detailed in [next_stage_recommendations.md](file:///home/kubra/cmpe586/reports/stage8b/next_stage_recommendations.md) — run longer matched-budget MLM training (`1,500` and `3,000` updates on `M2, M3, M5, M6`, evaluated primarily with `relational_h128` + `concat_h256` reference, keeping `held_out_eval` locked) to cleanly resolve **H2**.

---

## 8. Runtime, Verification & Artifact Inventory

- **Observed wall-clock timings (NVIDIA GeForce RTX 3060 Laptop GPU):**
  - Phase 1 (Feasibility + 9-realization multi-seed masking audit + examples): `2.89 min`
  - Phase 2 (`M5` + `M6` 500-update MLM training + paired partner-visibility diagnostic across `M0–M6`): `~10.9 min`
  - Phase 3 (`8` new downstream runs for `M5`/`M6` across `relational_h128` & `concat_h256`, frozen & fine-tuned): `28.57 min`
  - Phase 4 (`24` × `2,000`-resample paired bootstraps + Layer-6 representation distances + Stage 7 linear probes + `6` PNG/PDF figures): `~16.8 min`
- **Automated tests:** **`73 / 73` passed** (`pytest -q`, `82.36s`), including all `69` Stage 1–8A tests plus `4` new Stage 8B invariant tests in [test_stage8b.py](file:///home/kubra/cmpe586/tests/test_stage8b.py).
- **Artifacts generated:**
  - **Code & Config:** [stage8b.yaml](file:///home/kubra/cmpe586/configs/stage8b.yaml), [causal_pair_masking.py](file:///home/kubra/cmpe586/src/causal_pair_masking.py), [stage8b_audit.py](file:///home/kubra/cmpe586/src/stage8b_audit.py), [stage8b_analysis.py](file:///home/kubra/cmpe586/src/stage8b_analysis.py), [stage8b_plotting.py](file:///home/kubra/cmpe586/src/stage8b_plotting.py), [run_stage8b.py](file:///home/kubra/cmpe586/scripts/run_stage8b.py), [test_stage8b.py](file:///home/kubra/cmpe586/tests/test_stage8b.py)
  - **Reports:** [stage8b_report.md](file:///home/kubra/cmpe586/reports/stage8b/stage8b_report.md), [masking_design.md](file:///home/kubra/cmpe586/reports/stage8b/masking_design.md), [hypothesis_assessment.md](file:///home/kubra/cmpe586/reports/stage8b/hypothesis_assessment.md), [next_stage_recommendations.md](file:///home/kubra/cmpe586/reports/stage8b/next_stage_recommendations.md)
  - **Data & Audits:** [masking_feasibility.json](file:///home/kubra/cmpe586/reports/stage8b/masking_feasibility.json), [masking_audit.csv](file:///home/kubra/cmpe586/reports/stage8b/masking_audit.csv), [masking_examples.json](file:///home/kubra/cmpe586/reports/stage8b/masking_examples.json), [fairness_audit.json](file:///home/kubra/cmpe586/reports/stage8b/fairness_audit.json), [mlm_results.csv](file:///home/kubra/cmpe586/reports/stage8b/mlm_results.csv), [partner_visibility_mlm_diag.json](file:///home/kubra/cmpe586/reports/stage8b/partner_visibility_mlm_diag.json), [downstream_results.csv](file:///home/kubra/cmpe586/reports/stage8b/downstream_results.csv), [paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage8b/paired_effect_sizes.csv), [stratified_results.csv](file:///home/kubra/cmpe586/reports/stage8b/stratified_results.csv), [summary.json](file:///home/kubra/cmpe586/reports/stage8b/summary.json), [execution_log.json](file:///home/kubra/cmpe586/reports/stage8b/execution_log.json)
  - **Figures (`PNG` + `PDF`):** `reports/stage8b/figures/fig1_masking_contrast_and_visibility.*` through `fig6_participant_matched_and_repr.*`
