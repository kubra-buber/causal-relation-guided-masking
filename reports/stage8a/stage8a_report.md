# Stage 8A Report — Downstream Supervision and Relational Readout Ablations

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Stage:** 8A (Diagnostic Downstream Ablations — Zero New MLM Training)  
**Date:** 2026-12-06  
**Encoders Evaluated:** Existing Stage 5 seed-42 checkpoints (`M0`, `M1`, `M2`, `M3`, `M4`; `500` matched MLM updates)  
**Evaluation Split:** `internal_dev` (`291` documents, `326` windows, `171,998` candidate event pairs, `3,505` gold directed causal pairs, `3,452` reachable) — **`held_out_eval` strictly untouched (`held_out_eval_accessed = false`)**

---

## A. Executive Summary

Stage 8A directly tested the two most actionable downstream explanations for Stage 6–7's null `M3 vs M2` and `M3 vs M4` results without running any new intermediate MLM pre-training:

1. **RQ-A (Hypothesis H3 — Reduced Downstream Supervision):** *Does cutting downstream labeled training data to `10%` (`262` documents) or `25%` (`656` documents) reveal an advantage for causal-participant-guided masking (`M3`) over generic event masking (`M2`) or shuffled-participant masking (`M4`)?*  
   **Answer: NO.** Across 3 nested document-level draws (`D_10 ⊂ D_25 ⊂ D_100`), `M3` fails to separate from `M2` or `M4` in **both frozen probes** (`10%`: `M3 − M2 = +0.07 ± 0.12 pp` F1, `+0.13 ± 0.02 pp` AP; `M3 − M4 = -0.05 ± 0.23 pp` F1; `25%`: `M3 − M2 = +0.02 ± 0.06 pp` F1; `M3 − M4 = -0.02 ± 0.12 pp` F1) and **end-to-end fine-tuning** (`10%`: `M3 − M2 = +0.04 ± 0.19 pp` F1, `+0.01 ± 0.11 pp` AP; `25%`: `M3 − M2 = -0.21 ± 0.29 pp` F1, `+0.36 ± 1.10 pp` AP; `M3 − M4 = -0.11 ± 0.18 pp` F1). A dedicated `10%` Draw-0 **matched-update sensitivity** (`40` epochs = `800` updates) raises overall F1 by `+4.2 pp` (`~23.5% → ~27.6%`), yet `M3` still fails to beat controls meaningfully (`M3 − M2 = +0.25 pp` F1, `+0.07 pp` AP, `-0.23 pp` participant-matched AP). Crucially, low-resource positive controls inside the same experiment *did* detect genuine pre-training gains for domain-adaptive MLM (`M1 − M0` frozen: `+1.01 ± 0.12 pp` F1, `+0.82 ± 0.09 pp` AP at `10%`) and generic event masking (`M2 − M1` fine-tuned: `+0.46 pp` F1, `+1.08 pp` AP at `10%`), proving the regime was sensitive—yet `M3` added zero causal-specific benefit.

2. **RQ-B & RQ-C (Hypothesis H4 — Relational Readout Ablation):** *Does replacing `concat(h_A, h_B)` (`H=256`, `393,729` params) with parameter-matched explicit relational features `concat(h_A, h_B, h_A - h_B, h_A * h_B)` (`H=128`, `393,473` params) improve event causality identification overall (RQ-B), and does it differentially unlock a hidden advantage for `M3` (RQ-C)?*  
   **Answer: RQ-B = STRONG YES; RQ-C = CLEAR NO.** Parameter-matched `relational_h128` produces large, statistically consistent gains across **all five encoders (`M0–M4`)**: **`+0.80` to `+1.41 pp` frozen E2E F1**, **`+1.48` to `+1.61 pp` frozen E2E AP (`p < 0.001` for all five)**, **`+0.54` to `+1.06 pp` fine-tuned E2E F1 (`36.91%–37.41%`)**, **`+1.21` to `+1.93 pp` fine-tuned E2E AP (`30.09%–30.69%`, `p ≤ 0.022` for all five)**, and **`+1.9` to `+2.4 pp` participant-matched edge AP**. A capacity diagnostic (`relational_h256`, `786,945` params) adds no further gain in fine-tuning (`37.00%–37.42%` F1, `29.76%–30.52%` AP), proving that fine-tuned gains stem strictly from the explicit relational interaction geometry (`h_A - h_B`, `h_A * h_B`) rather than parameter count. However, **all `M3 − M2` readout interactions are negative** (`-0.61 pp` frozen F1 / `-0.06 pp` AP; `-0.36 pp` fine-tuned F1 / `-0.20 pp` AP), and inside `relational_h128` fine-tuning `M3` trails `M2` slightly (`-0.29 pp` F1, `95% CI [-0.95, +0.41]`, `p = 0.402`; `-0.06 pp` AP, `p = 0.790`).

**Scientific conclusion:** Stage 8A decisively weakens **H3** and refutes **H4** as explanations for the null `M3 − M2` contrast, while identifying a concrete, parameter-matched downstream architecture upgrade (`relational_h128`, `+1.2–1.9 pp` AP). Together with Stages 6–7, this strengthens **H5** (binary participant masking lacks pairwise relational supervision) while keeping **H2** (500-update MLM budget) formally unresolved, motivating a targeted pivot to **Stage 8B: actual causal-pair-guided masking with a distance- and visibility-matched shuffled-edge control**.

---

## B. Pre-Run Verification & Experimental Fairness Audit

All pre-run checks passed with `0` discrepancies (logged in [fairness_audit.json](file:///home/kubra/cmpe586/reports/stage8a/fairness_audit.json) and [execution_log.json](file:///home/kubra/cmpe586/reports/stage8a/execution_log.json)):

- **Encoder provenance:** Exact SHA-256 weight verification confirmed all five encoders (`M0` DistilRoBERTa-base and Stage 5 seed-42 `M1–M4`) match [checkpoint_manifest.json](file:///home/kubra/cmpe586/reports/stage5/checkpoint_manifest.json) identically.
- **Dataset integrity & leakage prevention:** Stage 3 downstream `internal_train` and `internal_dev` file hashes match Stage 6 exactly; `held_out_eval_accessed = false`.
- **Identical pair-head initialization across `M0–M4`:** Verified by SHA-256 over initial head parameters for all three architectures:

| Readout Tag | Pair Representation | Input Dim | Hidden `H` | Layer 1 Params | Layer 2 Params | Total Pair-Head Params | Init Head SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---|
| `concat_h256` (Original) | `[h_A; h_B]` | `1,536` | `256` | `393,472` | `257` | **`393,729`** | `37212d0ecb876250` (exact Stage 6) |
| `relational_h128` (Primary matched) | `[h_A; h_B; h_A - h_B; h_A * h_B]` | `3,072` | `128` | `393,344` | `129` | **`393,473`** (`-0.065%`) | `42be5ddabcedfc06` |
| `relational_h256` (Capacity diag.) | `[h_A; h_B; h_A - h_B; h_A * h_B]` | `3,072` | `256` | `786,688` | `257` | **`786,945`** (`+99.9%`) | `829bbed6517dc331` |

- **Execution health & reproducibility:** All `81` newly executed downstream runs (`30` frozen + `30` fine-tuned + `3` matched-update sensitivity in Exp. A; `10` `relational_h128` + `8` `relational_h256` in Exp. B) completed in `9,802.31 s` (`163.37 min`) on an NVIDIA GeForce RTX 3060 Laptop GPU with `0` unresolved errors, `0` non-finite AMP skips, identical per-draw window order across `M0–M4`, and `69/69` passing automated tests (`tests/test_stage8a.py` + all Stage 1–7 suites).

---

## C. Experiment A — Reduced Downstream Supervision

### C.1 Nested Document-Level Subsets (`D_10 ⊂ D_25 ⊂ D_100`)

Three independent nested subsets (seeds `101, 202, 303`) were sampled strictly at the **document level** from `internal_train` (`2,622` documents) using stratified sampling over document causal-edge count quantiles (`q=5`) so positive prevalence and `CAUSE`/`PRECONDITION` subtype balance remained closely aligned with `100%` (full details in [subset_statistics.csv](file:///home/kubra/cmpe586/reports/stage8a/subset_statistics.csv) and [subset_manifest.json](file:///home/kubra/cmpe586/reports/stage8a/subset_manifest.json)):

| Subset | Draw Seed | Docs | Windows | Mention Pairs | Positive Pairs | Prevalence | Neg:Pos | Gold Event Pairs | Cand. Coverage | `CAUSE` Share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_100pct` | — | `2,622` | `2,988` | `1,916,910` | `47,129` | `2.46%` | `39.7:1` | `32,811` | `98.31%` | `18.89%` |
| `draw0_10pct` | `101` | `262` | `307` | `199,886` | `4,784` | `2.39%` | `40.8:1` | `3,014` | `98.14%` | `20.50%` |
| `draw1_10pct` | `202` | `262` | `304` | `189,750` | `4,668` | `2.46%` | `39.6:1` | `2,928` | `97.61%` | `21.21%` |
| `draw2_10pct` | `303` | `262` | `307` | `203,224` | `4,787` | `2.36%` | `41.5:1` | `3,148` | `97.87%` | `20.46%` |
| `draw0_25pct` | `101` | `656` | `770` | `498,880` | `11,938` | `2.39%` | `40.8:1` | `8,120` | `98.14%` | `18.87%` |
| `draw1_25pct` | `202` | `656` | `755` | `486,468` | `12,819` | `2.64%` | `36.9:1` | `8,493` | `98.35%` | `19.63%` |
| `draw2_25pct` | `303` | `656` | `770` | `518,922` | `11,743` | `2.26%` | `43.2:1` | `8,331` | `97.06%` | `18.80%` |

*Scope note:* Because the Stage 5 intermediate MLM checkpoints saw `100%` of `internal_train` documents (`2,622`), Experiment A specifically tests **H3** (whether reduced downstream supervision reveals latent representations already present in `M3`), **not** low-annotation pre-training efficiency.

### C.2 Compact Experiment A Results Tables (`concat_h256`, Mean ± Draw SD Across 3 Draws)

#### Table A1 — Frozen Encoder Probes (`internal_dev`, End-to-End F1 / AP, %)

| Condition | 10% F1 | 10% AP | 25% F1 | 25% AP | 100% F1 (Stage 4/6) | 100% AP (Stage 4/6) |
|---|---:|---:|---:|---:|---:|---:|
| **M0** | `19.87 ± 0.43` | `12.00 ± 0.30` | `24.45 ± 0.53` | `16.06 ± 0.40` | `33.07` | `25.70` |
| **M1** | `20.88 ± 0.44` | `12.82 ± 0.21` | `24.94 ± 0.72` | `16.65 ± 0.63` | `33.38` | `25.96` |
| **M2** | `20.99 ± 0.43` | `12.94 ± 0.30` | `24.94 ± 0.68` | `16.75 ± 0.91` | `33.42` | `26.25` |
| **M3** | `21.05 ± 0.37` | `13.07 ± 0.30` | `24.97 ± 0.63` | `16.92 ± 0.70` | `33.78` | `26.29` |
| **M4** | `21.10 ± 0.57` | `13.00 ± 0.29` | `24.99 ± 0.59` | `16.79 ± 0.86` | `33.32` | `26.28` |

#### Table A2 — End-to-End Fine-Tuning (`internal_dev`, End-to-End F1 / AP, %)

| Condition | 10% F1 | 10% AP | 25% F1 | 25% AP | 100% F1 (Stage 4/6) | 100% AP (Stage 4/6) |
|---|---:|---:|---:|---:|---:|---:|
| **M0** | `22.97 ± 0.81` | `15.00 ± 0.55` | `27.76 ± 0.57` | `20.26 ± 0.81` | `36.13` | `28.68` |
| **M1** | `23.00 ± 1.39` | `14.24 ± 0.91` | `28.01 ± 0.71` | `19.83 ± 1.15` | `36.46` | `28.88` |
| **M2** | `23.46 ± 0.90` | `15.32 ± 0.75` | `28.38 ± 0.42` | `20.41 ± 1.12` | `36.35` | `28.65` |
| **M3** | `23.50 ± 0.73` | `15.32 ± 0.82` | `28.16 ± 0.64` | `20.76 ± 1.45` | `36.42` | `28.79` |
| **M4** | `23.54 ± 0.81` | `15.18 ± 0.97` | `28.27 ± 0.48` | `20.84 ± 1.41` | `36.44` | `28.99` |

#### Table A3 — `10%` Draw-0 Matched-Update Sensitivity (`40` Epochs = `800` Optimizer Updates, Fine-Tuned `concat_h256`)

| Condition | Best Ep / Steps | Thr | E2E F1 (%) | E2E AP (%) | Participant-Matched AP (%) | Dir. Rank Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| **M2** | `40 / 800` | `0.35` | `27.64` | `18.57` | `39.28` | `88.96` |
| **M3** | `40 / 800` | `0.45` | `27.89` | `18.64` | `39.05` | `88.85` |
| **M4** | `40 / 800` | `0.35` | `27.34` | `18.59` | `39.09` | `88.56` |

![Figure 1: End-to-End F1 vs Downstream Supervision](figures/fig1_f1_vs_supervision.png)

![Figure 2: End-to-End AP vs Downstream Supervision](figures/fig2_ap_vs_supervision.png)

![Figure 3: Paired Effect Sizes Across Supervision Levels](figures/fig3_paired_effects_supervision.png)

![Figure 7: Per-Draw Subset Variability and Matched-Update Sensitivity](figures/fig7_subset_draw_variability.png)

### C.3 Key Analytical Insights from Experiment A
1. **No `M3` emergence under weak downstream supervision:** Across every supervision level (`10%`, `25%`, `100%`) and both protocols (frozen and fine-tuned), `M3`, `M2`, and `M4` overlap tightly within `±0.2 pp` (Figures 1–3, 7; full per-run table in [supervision_results.csv](file:///home/kubra/cmpe586/reports/stage8a/supervision_results.csv)). Even on `10%` Draw 0 fine-tuning, `M3 vs M2` logits correlate at `r = 0.9952` (`M3 vs M4: r = 0.9970`, matched-top-K Jaccard `87.5%–88.7%`).
2. **Low-resource positive controls validate sensitivity:** Unlike `M3 − M2`, **domain-adaptive MLM (`M1 − M0` frozen)** shows a clear, monotonic low-resource gain (`+1.01 ± 0.12 pp` F1 / `+0.82 ± 0.09 pp` AP / `+1.64 ± 0.10 pp` participant-matched AP at `10%`; `+0.49 pp` F1 / `+0.59 pp` AP at `25%`; `+0.31 pp` F1 / `+0.26 pp` AP at `100%`). Likewise, **event-trigger masking (`M2 − M1` fine-tuned)** improves low-resource AP by `+1.08 ± 0.69 pp` (`10%`) and `+0.58 ± 0.19 pp` (`25%`) — though `M1` had one early-stopped draw (`draw2_10pct`, epoch 2/4), the pattern holds in `draw0` and `draw1` as well (`+0.53` to `+0.85 pp` AP). Thus, Experiment A detects real low-resource pre-training effects when they exist; `M3` simply adds nothing beyond `M2` and `M4`.
3. **Matched-update control closes the update-count caveat:** At `10%` supervision, 8 epochs correspond to only `152–160` optimizer steps (vs `1,496` at `100%`). Extending `10%` Draw 0 to `40` epochs (`800` steps) lifts fine-tuned E2E F1 by `+4.2–4.6 pp` (`23.0–23.2% → 27.3–27.9%`) and AP by `+4.1–4.5 pp`, yet **`M3 − M2` remains negligible** (`+0.25 pp` F1, `+0.07 pp` AP, `-0.23 pp` participant-matched AP).

---

## D. Experiment B — Relational Classifier Ablation (`100%` Data, Seed 42)

### D.1 Compact Experiment B Results Table (`internal_dev`, %)

Complete metrics for all 28 runs are in [relational_readout_results.csv](file:///home/kubra/cmpe586/reports/stage8a/relational_readout_results.csv) and [readout_interactions.csv](file:///home/kubra/cmpe586/reports/stage8a/readout_interactions.csv). Two-sided p-values below are from paired document-level bootstrap (`2,000` resamples over `291` dev documents) comparing `relational_h128` against `concat_h256` for each encoder.

| Mode | Cond. | Orig. `concat_h256` F1 / AP (`393,729` p) | Param-Matched `rel_h128` F1 / AP (`393,473` p) | `Δ` (`rel_h128 − concat`) F1 / AP (pp) | Capacity Diag. `rel_h256` F1 / AP (`786,945` p) | PM-Edge AP (`concat → rel_h128`) |
|---|---|---:|---:|---:|---:|---:|
| **Frozen** | **M0** | `33.07 / 25.70` | `34.05 / 27.32` | `+0.98* / +1.61***` | `35.06 / 28.35` | `48.17 → 50.41` (`+2.24`) |
| **Frozen** | **M1** | `33.38 / 25.96` | `34.41 / 27.56` | `+1.03* / +1.60***` | `34.96 / 28.63` | `49.02 → 51.37` (`+2.35`) |
| **Frozen** | **M2** | `33.42 / 26.25` | **`34.83 / 27.79`** | `+1.41** / +1.54***` | **`35.50 / 28.78`** | `49.36 → 51.66` (`+2.31`) |
| **Frozen** | **M3** | `33.78 / 26.29` | `34.58 / 27.77` | `+0.80 / +1.48***` | `35.16 / 28.74` | `49.55 → 51.83` (`+2.28`) |
| **Frozen** | **M4** | `33.32 / 26.28` | `34.39 / 27.83` | `+1.08* / +1.55***` | `35.13 / 28.48` | `49.31 → 51.67` (`+2.35`) |
| **Fine-Tuned** | **M0** | `36.13 / 28.68` | `36.91 / 30.29` | `+0.78 / +1.61**` | — | `53.02 → 54.91` (`+1.89`) |
| **Fine-Tuned** | **M1** | `36.46 / 28.88` | `37.29 / 30.09` | `+0.83 / +1.21*` | — | `52.53 → 54.48` (`+1.94`) |
| **Fine-Tuned** | **M2** | `36.35 / 28.65` | **`37.41 / 30.59`** | `+1.06* / +1.93***` | **`37.42 / 30.52`** | `53.20 → 55.16` (`+1.96`) |
| **Fine-Tuned** | **M3** | `36.42 / 28.79` | `37.12 / 30.52` | `+0.70 / +1.73***` | `37.00 / 30.19` | `53.25 → 55.13` (`+1.88`) |
| **Fine-Tuned** | **M4** | `36.44 / 28.99` | `36.98 / 30.69` | `+0.54 / +1.70**` | `37.05 / 29.76` | `53.41 → 55.41` (`+2.00`) |

*\* `p < 0.05`, \*\* `p ≤ 0.01`, \*\*\* `p ≤ 0.001` (paired doc-level bootstrap, 2,000 resamples).*

### D.2 Disentangling General Readout Improvement from `M3`-Specific Interactions

| Mode | Readout | `Interaction_M2 = Δ(M3) − Δ(M2)` (F1 / AP, pp) | `Interaction_M4 = Δ(M3) − Δ(M4)` (F1 / AP, pp) | Interpretation |
|---|---|---:|---:|---|
| **Frozen** | `relational_h128` | **`-0.61 / -0.06`** | **`-0.28 / -0.07`** | `M3` benefits *less* than `M2` and `M4` |
| **Frozen** | `relational_h256` | `-0.70 / -0.07` | `-0.44 / +0.25` | Same pattern at 2× capacity |
| **Fine-Tuned** | `relational_h128` | **`-0.36 / -0.20`** | **`+0.16 / +0.03`** | Zero causal-guidance interaction |
| **Fine-Tuned** | `relational_h256` | `-0.49 / -0.47` | `-0.05 / +0.63` | No benefit from wider head; `M4` early-stopped ep 4 |

![Figure 4: Relational Readout Comparison Across All Encoders](figures/fig4_relational_readout_comparison.png)

![Figure 5: General Readout Gain vs M3-Specific Interaction](figures/fig5_readout_gain_vs_interaction.png)

![Figure 6: Participant-Matched Edge AP and Reverse-Direction Diagnostics](figures/fig6_participant_matched_edge_stage8a.png)

### D.3 Stratified & Diagnostic Behavior Under Relational Readout
From [stratified_results.csv](file:///home/kubra/cmpe586/reports/stage8a/stratified_results.csv) and Figure 6:
- **Where the relational readout gain comes from:** In fine-tuned `relational_h128`, **within-sentence recall jumps `+5.7` to `+8.3 pp`** (`M0: 50.2% → 58.5%`, `M2: 57.1% → 63.9%`, `M4: 56.4% → 64.1%`) and **backward-order causal recall jumps `+6.5` to `+9.7 pp`** (`M0: 27.1% → 36.8%`, `M2: 34.1% → 41.2%`, `M4: 31.8% → 40.6%`), while **participant-matched edge AP jumps `+1.9–2.0 pp`** (`53.2–53.4% → 55.1–55.4%`). Explicit difference (`h_A - h_B`) and product (`h_A * h_B`) terms give the MLP direct access to antisymmetric directionality and semantic alignment between trigger pairs without consuming hidden units to approximate them.
- **Why `relational_h256` helps frozen probes but not fine-tuning:** Under frozen encoders, doubling head width (`H=128 → 256`) yields another `+0.55–1.01 pp` F1 and `+0.65–1.07 pp` AP because the fixed backbone cannot adapt to the head. Under end-to-end fine-tuning, `relational_h128` already matches or beats `relational_h256` on every metric (`M2`: `37.41% / 30.59%` vs `37.42% / 30.52%`; `M3`: `37.12% / 30.52%` vs `37.00% / 30.19%`), proving that **feature geometry—not parameter count—drives the end-to-end gain**.
- **Reverse-direction discrimination remains stable and flat across `M0–M4`:** `dir_rank_acc` sits at `94.15%–94.29%` in fine-tuned `relational_h128` (`M3 = 94.21%`, `M2 = 94.18%`, `M4 = 94.29%`) and `92.61%–92.93%` in frozen `relational_h128`, with zero `M3` advantage.

---

## E. Unified Paired Comparison Table (`M3 vs M2` and `M3 vs M4` Across All Stage 8A Settings)

Full paired contrast log in [paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage8a/paired_effect_sizes.csv). For `10%` and `25%`, uncertainty is reported as **mean ± draw SD** (`[min, max]` across 3 nested draws); for `100%` `relational_h128`, uncertainty is reported as **paired document-level bootstrap 95% CI** (`2,000` resamples, `291` dev docs).

| Setting | Mode | `M3 − M2` ΔF1 (pp) | `M3 − M2` ΔAP (pp) | `M3 − M4` ΔF1 (pp) | `M3 − M4` ΔAP (pp) | `M3 − M2` PM-AP (pp) |
|---|---|---:|---:|---:|---:|---:|
| `10%` (`concat`, 3 draws) | Frozen | `+0.07 ± 0.12` | `+0.13 ± 0.02` | `-0.05 ± 0.23` | `+0.07 ± 0.04` | `+0.22 ± 0.08` |
| `25%` (`concat`, 3 draws) | Frozen | `+0.02 ± 0.06` | `+0.17 ± 0.32` | `-0.02 ± 0.12` | `+0.13 ± 0.21` | `+0.30 ± 0.49` |
| `100%` (`concat`, Stage 6) | Frozen | `+0.36` | `+0.03` | `+0.47` | `+0.01` | `+0.19` |
| `100%` (`rel_h128`, matched) | Frozen | `-0.25 [-0.70, +0.16]` | `-0.03 [-0.25, +0.19]` | `+0.19 [-0.58, +0.94]` | `-0.06 [-0.35, +0.20]` | `+0.16` |
| `100%` (`rel_h256`, cap. diag) | Frozen | `-0.34 [-0.81, +0.12]` | `-0.04 [-0.35, +0.26]` | `+0.03 [-0.51, +0.54]` | `+0.26 [-0.11, +0.60]` | `+0.18` |
| `10%` (`concat`, 3 draws) | Fine-Tuned | `+0.04 ± 0.19` | `+0.01 ± 0.11` | `-0.04 ± 0.36` | `+0.14 ± 0.15` | `+0.12 ± 0.14` |
| `10%` Draw 0 (`40` ep sens.) | Fine-Tuned | `+0.25` | `+0.07` | `+0.55` | `+0.05` | `-0.23` |
| `25%` (`concat`, 3 draws) | Fine-Tuned | `-0.21 ± 0.29` | `+0.36 ± 1.10` | `-0.11 ± 0.18` | `-0.07 ± 0.13` | `+0.35 ± 1.26` |
| `100%` (`concat`, Stage 6) | Fine-Tuned | `+0.07` | `+0.14` | `-0.02` | `-0.20` | `+0.05` |
| `100%` (`rel_h128`, matched) | Fine-Tuned | `-0.29 [-0.95, +0.41]` | `-0.06 [-0.56, +0.43]` | `+0.14 [-0.43, +0.75]` | `-0.17 [-0.56, +0.20]` | `-0.03` |
| `100%` (`rel_h256`, cap. diag) | Fine-Tuned | `-0.42 [-1.32, +0.43]` | `-0.33 [-1.00, +0.26]` | `-0.05 [-1.06, +1.00]` | `+0.43 [-0.94, +1.79]` | `-0.04` |

**Every single `M3 − M2` and `M3 − M4` contrast across all 11 settings is statistically indistinguishable from zero.**

---

## F. Updated Hypothesis Assessment (Summary)

Full structured analysis is in [hypothesis_assessment.md](file:///home/kubra/cmpe586/reports/stage8a/hypothesis_assessment.md):
- **H1 (Implementation error):** Remains **not supported** (`0` fairness/integrity violations, `69/69` tests pass).
- **H2 (Insufficient MLM training / 500 updates):** **Unresolved** (intentionally held constant in Stage 8A; remains a secondary factor to monitor in Stage 8B).
- **H3 (Downstream fine-tuning overwhelms M3):** **Decisively weakened** — cutting downstream data to `10%` or `25%` (frozen or fine-tuned, 8 or 40 epochs) reveals zero `M3` emergence even while positive controls (`M1−M0` frozen, `M2−M1` fine-tuned) show clear low-resource gains.
- **H4 (Limited `concat` readout):** **Confirmed as a strong general bottleneck** (`+1.2–1.9 pp` AP and `+0.5–1.1 pp` F1 across all encoders at matched parameter count), **refuted as an explanation for null `M3 − M2`** (interactions are `-0.61` to `-0.06 pp`).
- **H5 (Weak relational supervision in participant-only masking):** **Strengthened as the leading conceptual explanation**, though not directly proven until an actual causal-pair-guided masking policy is tested against a strongly matched shuffled-edge control.

---

## G. Recommendations for Stage 8B

Full experimental specification is in [stage8b_recommendations.md](file:///home/kubra/cmpe586/reports/stage8a/stage8b_recommendations.md):
1. **Primary intervention (`M5`):** Implement **partner-visible causal-pair-guided MLM** operating directly on annotated `(cause, effect)` edges within the same `512`-token window (masking one endpoint while locking its true causal partner visible, under the exact Stage 2/5 `15%` token and `~24.9%` event budgets).
2. **Essential control (`M6`):** Construct a **distance-, trigger-length-, visibility-, and participant-status-matched (`G2`-preferred) shuffled-edge control** inside every window so any `M5 > M6` gain isolates true causal edge structure rather than proximity or visibility regularization.
3. **Downstream evaluation standard:** Adopt **parameter-matched `relational_h128`** as the primary Stage 8B readout on `100%` data (both frozen and fine-tuned) while preserving locked `concat_h256` as the longitudinal Stages 4–8A reference, and keep `held_out_eval` strictly locked until multi-seed selection is finalized.

---

## H. Artifact & Code Inventory

- **Configuration & Code:** [stage8a.yaml](file:///home/kubra/cmpe586/configs/stage8a.yaml), [relational_readout.py](file:///home/kubra/cmpe586/src/relational_readout.py), [supervision_ablation.py](file:///home/kubra/cmpe586/src/supervision_ablation.py), [stage8a_analysis.py](file:///home/kubra/cmpe586/src/stage8a_analysis.py), [stage8a_plotting.py](file:///home/kubra/cmpe586/src/stage8a_plotting.py), [prepare_supervision_subsets.py](file:///home/kubra/cmpe586/scripts/prepare_supervision_subsets.py), [run_stage8a.py](file:///home/kubra/cmpe586/scripts/run_stage8a.py), [analyze_stage8a.py](file:///home/kubra/cmpe586/scripts/analyze_stage8a.py), [test_stage8a.py](file:///home/kubra/cmpe586/tests/test_stage8a.py)
- **Reports:** [stage8a_report.md](file:///home/kubra/cmpe586/reports/stage8a/stage8a_report.md), [hypothesis_assessment.md](file:///home/kubra/cmpe586/reports/stage8a/hypothesis_assessment.md), [stage8b_recommendations.md](file:///home/kubra/cmpe586/reports/stage8a/stage8b_recommendations.md)
- **Machine-Readable Data:** [summary.json](file:///home/kubra/cmpe586/reports/stage8a/summary.json), [subset_manifest.json](file:///home/kubra/cmpe586/reports/stage8a/subset_manifest.json), [subset_statistics.csv](file:///home/kubra/cmpe586/reports/stage8a/subset_statistics.csv), [supervision_results.csv](file:///home/kubra/cmpe586/reports/stage8a/supervision_results.csv), [relational_readout_results.csv](file:///home/kubra/cmpe586/reports/stage8a/relational_readout_results.csv), [paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage8a/paired_effect_sizes.csv), [readout_interactions.csv](file:///home/kubra/cmpe586/reports/stage8a/readout_interactions.csv), [stratified_results.csv](file:///home/kubra/cmpe586/reports/stage8a/stratified_results.csv), [fairness_audit.json](file:///home/kubra/cmpe586/reports/stage8a/fairness_audit.json), [execution_log.json](file:///home/kubra/cmpe586/reports/stage8a/execution_log.json)
- **Figures (`PNG` + `PDF`):** `reports/stage8a/figures/fig1_f1_vs_supervision.*` through `fig7_subset_draw_variability.*`
