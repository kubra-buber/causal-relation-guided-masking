# Stage 9A — Longer Matched-Budget Intermediate MLM Training Report

## 1. Executive Summary

Stage 9A directly tested **Hypothesis H2** (*whether the 500-update intermediate MLM budget in Stages 5–8B was too short for causal-relation-guided masking to separate from generic event-aware or shuffled controls*) under a strictly pre-registered protocol (`reports/stage9a/experimental_protocol.md`, `configs/stage9a.yaml`). All six intermediate MLM conditions — **`M1`** (random MLM), **`M2`** (generic event-trigger MLM), **`M3`** (causal-participant MLM), **`M4`** (shuffled causal-participant MLM), **`M5`** (actual causal-pair independent-set MLM), and **`M6`** (topology-matched shuffled-edge MLM) — were trained from identical `distilroberta-base` weights (`seed = 42`) along a single common **`3,000`-update** schedule (`32.09` passes over training windows), with atomic milestones saved at **`500`**, **`1,500`**, and **`3,000`** successful optimizer updates (`18` checkpoints × `2` readouts × `2` modes = **`72` downstream evaluations**, plus reused `M0` and historical `dedicated_500` references).

### Headline Findings
1. **Exact Protocol & Fairness Integrity:** Across all `18,000` MLM optimizer updates (`6 × 3,000`), there were **`0` AMP skips**, **`0` masking/schema violations**, identical chained SHA-256 `exposure_order` hashes across `M1–M6` and identical `event_quota` / `non_event` hashes across `M2–M6` at every milestone, `0.0` max hidden diff on all `18` MLM→downstream transfers, `0` non-finite skips across all `72` downstream runs, and **`held_out_eval_accessed = false`**.
2. **Hypothesis H2 is Refuted (Outcome B — Clear Null for Causal-Guidance Scaling):** Extending intermediate MLM training `6×` moved every encoder substantially farther from `M0` (Layer-6 causal-trigger `rel_L2` grew from `14.7–15.5%` at `500` to `16.9–21.5%` at `3,000`; encoder `param_rel_l2` doubled from `~1.17%` to `2.48–2.55%`) and improved fixed-dev overall MLM cross-entropy monotonically (`2.0466 → 1.4518–1.4995`), yet **neither `M5` nor `M3` developed a downstream ECI advantage over `M6`, `M2`, or `M4` at `1,500` or `3,000` updates**.
   - At `3,000` updates in primary fine-tuned `relational_h128`, `M6` (`37.26% F1 / 30.27% AP`) and `M2` (`37.22% F1 / 30.06% AP`) slightly edged out `M5` (`37.11% F1 / 30.00% AP`) and `M3` (`37.01% F1 / 30.02% AP`). Every primary fine-tuned `3,000`-vs-`500` budget interaction was negative (`M5 − M6`: `-0.44 pp` F1 / `-0.29 pp` AP; `M5 − M2`: `-0.64 pp` F1 / `-0.33 pp` AP; `M3 − M2`: `-0.08 pp` F1 / `-0.28 pp` AP; `M3 − M4`: `-0.06 pp` F1 / `-0.94 pp` AP).
   - In reference fine-tuned `concat_h256` at `3,000` updates, `M6` significantly beat `M5` in AP (`M5 − M6 = -0.50 pp`, `95% CI [-0.91, -0.08]`, `p = 0.016`), extinguishing Stage 8B's isolated single-seed `concat_h256` bump.
3. **Localized Causal-Trigger Saturation in `M3` (Secondary Outcome D):** Under `M3`, `30.24%` of unique causal trigger positions were selected on `100%` of training exposures (`80.41%` on `≥50%`). By `3,000` updates, `M3`'s fixed-dev causal-trigger CE degraded (`1.8228 → 1.8427`), Probe A dropped below `M0` (`72.84%` vs `73.15%`), and frozen `relational_h128` AP collapsed to `26.98%` (`-0.86 pp` vs `M2`, `p = 0.005`; `-0.85 pp` vs `M6`, `p = 0.003`; `-0.75 pp` vs `M5`, `p = 0.009`).
4. **Proximity-Controlled Partner-Visibility MLM Audit:** On the proximity-matched common-support subset (`n = 375`, `201` docs, matched `48.07` vs `47.85` token distance and `36.53%` within-sentence share), `M5 − M6` partner-visibility CE sensitivity at `3,000` updates was **`+0.00009` (`95% CI [-0.0116, +0.0116]`, `p = 0.971`)**, showing that positive raw sensitivity on `all_paired` (`n = 1,123`; `M5 − M6 = +0.0028`, `p = 0.470`) reflects local token proximity rather than uniquely learned causal-pair reconstruction.
5. **Scientific Takeaway:** Having ruled out implementation defects (H1), training budget (H2), downstream supervision/readout bottlenecks (H3), and co-masking of causal pairs (H5), **objective mismatch (H4)** remains the primary surviving explanation: pure token-level MLM reconstruction does not align with pairwise directed causal-edge discrimination.

---

## 2. Experimental Design, Compute, and Fairness Audit

- **Common 3,000-Update Schedule (`configs/stage9a.yaml`):** `distilroberta-base`, `max_length = 512`, `seed = 42`, `AdamW` (`lr = 5.0e-5`, `weight_decay = 0.01`, `10%` linear warmup = `300` updates → linear decay to `0.0` at `3,000`), `microbatch_size = 8`, `grad_accum_steps = 4` (effective batch `32` windows/update), FP16 AMP (`init_scale = 1024.0`), `LengthGroupedBatchSampler` (`pool_multiplier = 32`).
- **Trajectory Distinction (Pre-Registered Transparency Rule):** Because the `3,000`-update schedule still has `lr = 4.63e-5` at update `500` (whereas Stage 5/8B's `500`-update schedule decayed to `0.0` at update `500`), all tables and figures explicitly separate **`stage9a_common_3000`** (`500 / 1,500 / 3,000`) from **`m0_base`** (`0`) and **`historical_dedicated_500`** (Stages 5/6/8A/8B). All budget interactions are anchored to `stage9a_common_3000` at update `500`.
- **Downstream Protocol:** Locked Stage 4/6/8A/8B hyperparameters (`100%` data, `seed = 42`, `pos_weight = 10.0`, `lr_head = 1e-3`, `lr_encoder = 2e-5`, `epochs = 8`, `patience = 2`), evaluated on primary **`relational_h128`** (`393,473` head params) and reference **`concat_h256`** (`393,729` head params) in both `frozen` and `finetuned` modes, with `2,000`-resample paired document bootstraps.
- **Compute & Audit (`reports/stage9a/execution_log.json`, `reports/stage9a/fairness_audit.json`):** Total GPU wall time on NVIDIA GeForce RTX 3060 Laptop GPU was **`416.05 min`** (`6.93 h`): `train_mlm` `147.4 min`, `mlm_diag` `21.0 min`, `downstream_frozen` `48.5 min`, `downstream_ft_rel` `86.4 min`, `downstream_ft_concat` `85.3 min`, `analyze` `27.5 min`. All `77 / 77` automated repository tests (`pytest -q`) passed, including exact bit-for-bit mid-run resumption equivalence (`tests/test_stage9a.py`).

---

## 3. Intermediate MLM Optimization & Stratified Validation

| Condition | Updates | Passes | Event Share (%) | Causal Share (%) | Dev CE (↓) | Dev Acc (%) | Dev PPL (↓) | True Causal CE | True Causal Acc (%) | Other Event CE | Other Event Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0** | 0 | 0.00 | — | — | 2.0466 | 57.77 | 7.74 | 2.4163 | 52.39 | 2.6820 | 50.00 |
| **M1** | 500 | 5.35 | 8.41 | 4.16 | 1.5562 | 66.92 | 4.74 | 1.9375 | 57.88 | 2.1280 | 56.62 |
| **M1** | 1,500 | 16.04 | 8.44 | 4.18 | 1.4885 | 68.29 | 4.43 | 1.8761 | 59.65 | 2.0618 | 57.41 |
| **M1** | 3,000 | 32.09 | 8.45 | 4.19 | **1.4518** | **69.00** | **4.27** | 1.8351 | 60.89 | 2.0533 | 58.04 |
| **M2** | 500 | 5.35 | 24.86 | 12.29 | 1.5669 | 66.54 | 4.79 | 1.8147 | 58.41 | 2.0002 | 59.78 |
| **M2** | 1,500 | 16.04 | 24.86 | 12.28 | 1.5157 | 67.96 | 4.55 | 1.7902 | **62.30** | 2.0067 | 58.83 |
| **M2** | 3,000 | 32.09 | 24.86 | 12.28 | 1.4841 | 68.45 | 4.41 | **1.7873** | 61.59 | 2.0082 | 58.68 |
| **M3** | 500 | 5.35 | 24.86 | 20.24 | 1.5670 | 66.48 | 4.79 | 1.8228 | 58.58 | 2.0770 | 56.94 |
| **M3** | 1,500 | 16.04 | 24.86 | 20.23 | 1.5298 | 67.77 | 4.62 | 1.8363 | 60.18 | 2.1237 | 56.94 |
| **M3** | 3,000 | 32.09 | 24.86 | 20.23 | 1.4992 | 68.60 | 4.48 | 1.8427 | 60.89 | 2.1277 | 56.94 |
| **M4** | 500 | 5.35 | 24.86 | 12.21 | 1.5744 | 66.42 | 4.83 | 1.8424 | 57.35 | 2.0581 | 56.94 |
| **M4** | 1,500 | 16.04 | 24.86 | 12.23 | 1.5236 | 67.74 | 4.59 | 1.8407 | 61.59 | 2.0704 | 58.04 |
| **M4** | 3,000 | 32.09 | 24.86 | 12.23 | 1.4995 | 68.47 | 4.48 | 1.8520 | 60.89 | 2.0938 | 57.26 |
| **M5** | 500 | 5.35 | 24.86 | 12.79 | 1.5641 | 66.54 | 4.78 | 1.8317 | 57.88 | 2.0131 | 58.20 |
| **M5** | 1,500 | 16.04 | 24.86 | 12.79 | 1.5168 | 67.85 | 4.56 | 1.8084 | 60.71 | 2.0115 | 58.83 |
| **M5** | 3,000 | 32.09 | 24.86 | 12.78 | 1.4872 | 68.56 | 4.42 | 1.7995 | **62.30** | 2.0271 | 58.36 |
| **M6** | 500 | 5.35 | 24.86 | 12.62 | 1.5697 | 66.58 | 4.81 | 1.8306 | 58.76 | 2.0129 | 57.41 |
| **M6** | 1,500 | 16.04 | 24.86 | 12.65 | 1.5165 | 67.80 | 4.56 | 1.8217 | 60.53 | 2.0351 | 56.78 |
| **M6** | 3,000 | 32.09 | 24.86 | 12.64 | 1.4897 | 68.38 | 4.44 | 1.8148 | 60.89 | 2.0306 | 58.52 |

- **No catastrophic overfitting occurred:** Overall fixed-dev MLM CE dropped smoothly for all 6 methods through `3,000` updates (`M1` achieved the lowest overall CE `1.4518` / `69.00%` acc because its random masking matches the unbiased fixed-dev mask distribution).
- **Causal-trigger CE diverged cleanly between `M3` and `M2`/`M5`:** `M3`'s true-causal CE *worsened* monotonically from `500` to `3,000` (`1.8228 → 1.8427`), whereas `M2` (`1.7873`) and `M5` (`1.7995`, tied-best `62.30%` accuracy at `3,000`) improved continuously.

![Fig 1: MLM Loss vs Updates](figures/fig1_mlm_loss_vs_updates.png)

![Fig 2: MLM Accuracy vs Updates](figures/fig2_mlm_accuracy_vs_updates.png)

---

## 4. Training-Stream Exposure Coverage, Saturation, and Concentration Audit

Replaying the exact `3,000`-update training stream (`95,872` window exposures; `4,154,784` total MLM targets; `36,118` unique corpus causal trigger positions) yields (`reports/stage9a/masking_exposure_analysis.csv`):

| Method (at 3,000 upd) | Cum. Causal Targets | Unique Coverage (%) | Mean Sel. Count | 100%-Saturated (%) | ≥50%-Repeated (%) | High-Deg (≥3) Share (%) [base=26.9%] | Freq-Word (≥20) Share (%) [base=59.7%] | Partner Vis. Any Post (%) | Partner Vis. All Post (%) | Edges Both Masked Pre (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1** | 173,905 | 99.48 | 4.82 | 0.00 | 0.00 | 26.87 | 59.67 | 90.26 | 69.71 | 3.28 |
| **M2** | 510,356 | 99.66 | 14.13 | 2.54 | 33.84 | 25.63 | 60.57 | 66.83 | 36.25 | 23.53 |
| **M3** | 840,343 | 99.93 | 23.27 | **30.24** | **80.41** | 24.49 | 58.45 | 38.85 | 15.27 | 54.97 |
| **M4** | 508,162 | 70.82 | 14.07 | 14.67 | 46.37 | 25.39 | 59.28 | 67.89 | 37.69 | 22.05 |
| **M5** | 530,828 | 97.13 | 14.70 | 5.33 | 41.53 | **20.18** | 59.01 | **92.80** | **90.50** | **3.88** |
| **M6** | 525,252 | 95.10 | 14.54 | 5.76 | 40.83 | 25.09 | 59.14 | 66.99 | 36.75 | 23.42 |

- **Sustained `M5` vs `M6` mechanistic contrast:** Over `32.09` passes, `M5` executed `402,072` coordinated causal-pair selections with `0` G1 fallbacks, preserving `92.80%` any-partner and `90.50%` all-partner post-corruption visibility vs `66.99%` / `36.75%` for `M6` (`11,376` G1 fallbacks) and `38.85%` / `15.27%` for `M3`.
- **Two important concentration diagnostics:** (i) `M3`'s `30.24%` 100%-saturation and `80.41%` ≥50%-repetition explain its causal-trigger CE overfitting and frozen AP collapse; (ii) `M5`'s independent-set protection mildly under-samples high-degree (`deg ≥ 3`) causal hubs (`20.18%` vs `26.89%` corpus baseline and `25.09%` for `M6`), because protecting hubs blocks their adjacent neighbors.

![Fig 3: Exposure Coverage and Saturation](figures/fig3_exposure_coverage_saturation.png)

---

## 5. Paired Partner-Visibility MLM Diagnostic (Full vs. Proximity-Matched Common Support)

On `internal_dev`, the `1,123`-item paired partner-visibility diagnostic (`272` documents) had an inherent proximity asymmetry in `all_paired` (true partners: mean `48.54` tokens, `51.29%` within-sentence; matched non-causal controls: `62.59` tokens, `16.47%` within-sentence). Stage 9A therefore audited the **proximity-matched common-support subset** (`same within_sent` AND `|td_true − td_ctrl| ≤ 15`: **`n = 375` items, `201` docs**, mean distance `48.07` vs `47.85` tokens, `36.53%` vs `36.53%` within-sentence) with `2,000`-resample document bootstraps (`reports/stage9a/partner_visibility_summary.json`):

| Milestone | Stratum | `n` (docs) | M5 Sens. CE | M6 Sens. CE | **M5 − M6 ΔCE** | 95% Doc Bootstrap CI | Two-Sided `p` |
|---:|---|---:|---:|---:|---:|---:|---:|
| 500 | `all_paired` | 1,123 (272) | +0.01155 | +0.01035 | +0.00120 | [-0.00700, +0.00862] | 0.763 |
| 500 | `proximity_matched` | 375 (201) | -0.02761 | -0.02674 | -0.00088 | [-0.01581, +0.01314] | 0.942 |
| 1,500 | `all_paired` | 1,123 (272) | +0.01363 | +0.01482 | -0.00119 | [-0.00867, +0.00596] | 0.756 |
| 1,500 | `proximity_matched` | 375 (201) | -0.03163 | -0.03637 | +0.00474 | [-0.00976, +0.01905] | 0.532 |
| 3,000 | `all_paired` | 1,123 (272) | +0.01984 | +0.01703 | +0.00280 | [-0.00431, +0.00955] | 0.470 |
| **3,000** | **`proximity_matched`** | **375 (201)** | **-0.03003** | **-0.03011** | **+0.00009** | **[-0.01161, +0.01163]** | **0.971** |

Even after `3,000` updates, **`M5` shows no statistically significant partner-visibility sensitivity advantage over `M6`**, and once distance is matched on common support the difference vanishes completely (`+0.00009`, `p = 0.971`).

![Fig 4: Partner Visibility vs Updates](figures/fig4_partner_visibility_vs_updates.png)

---

## 6. Representation Evolution & Layer-6 Diagnostic Probes

Across `500 → 1,500 → 3,000` updates (`reports/stage9a/representation_similarity.csv`, `reports/stage9a/diagnostic_probe_results.csv`):
- **Distance from `M0` grows substantially:** Encoder `param_rel_l2` vs `M0` doubles from `1.17–1.19%` (`500`) to `2.48%` (`M1`), `2.51%` (`M2`), `2.52%` (`M5`, `M6`), and `2.55%` (`M3`, `M4`) at `3,000`. Layer-6 `true_causal_trigger` `rel_L2` vs `M0` rises from `14.65–15.52%` (`500`) to `16.87%` (`M1`), `18.90%` (`M2`), `19.51%` (`M6`), `19.91%` (`M5`), `20.99%` (`M3`), and `21.50%` (`M4`).
- **Pairwise divergence across matched masking policies stays small:** At `3,000` updates, Layer-6 `true_causal_trigger` representations remain highly aligned between `M5 vs M6` (`rel_L2 = 5.20%`, `cos = 0.9987`, `CKA = 0.9988`, `param_rel_l2 = 1.11%`), `M5 vs M2` (`5.53%`, `CKA = 0.9984`), `M3 vs M2` (`6.87%`, `CKA = 0.9981`), and `M3 vs M4` (`7.78%`, `CKA = 0.9975`).
- **Layer-6 Linear Probes (A, B, C) at `0` vs `3,000` updates:**
  - **Probe A (Causal Participation AP):** `M0 = 73.15%` → `M1 = 73.52%`, `M6 = 73.19%`, `M5 = 73.18%`, `M2 = 73.15%`, `M4 = 72.91%`, `M3 = 72.84%`.
  - **Probe B (Participant-Matched Causal Edge AP):** `M0 = 32.51%` → `M6 = 33.75%`, `M2 = 33.68%`, `M4 = 33.56%`, `M5 = 33.53%`, `M3 = 33.44%`, `M1 = 33.39%` (uniform `+0.9–+1.2 pp` domain-adaptation lift across all conditions, with controls slightly ahead of `M5`/`M3`).
  - **Probe C (Reverse-Direction Rank Accuracy):** `M0 = 90.67%` → `M1 = 90.90%`, `M6 = 90.41%`, `M2 = 90.38%`, `M3 = 90.30%`, `M4 = 90.18%`, `M5 = 89.92%`.

![Fig 5: Representations and Probes vs Updates](figures/fig5_repr_and_probes_vs_updates.png)

---

## 7. Downstream Event Causality Identification Results

### 7.1 Primary Readout (`relational_h128`): End-to-End F1 / AP (%) and Participant-Matched Edge AP (%)

| Trajectory | Updates | Condition | FT E2E F1 | FT E2E AP | FT PM-Edge AP | FT Dir. Acc | Frz E2E F1 | Frz E2E AP | Frz PM-Edge AP |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `m0_base` | 0 | **M0** | 36.91 | 30.29 | 54.91 | 94.29 | 34.05 | 27.32 | 50.41 |
| `stage9a_common_3000` | 500 | **M1** | 36.66 | 29.02 | 53.49 | 94.18 | 34.63 | 27.65 | 51.86 |
| `stage9a_common_3000` | 500 | **M2** | 36.75 | 29.99 | 55.05 | 94.44 | 34.33 | 27.46 | 51.44 |
| `stage9a_common_3000` | 500 | **M3** | 36.62 | 30.23 | 54.76 | 94.00 | 34.57 | 27.57 | 51.75 |
| `stage9a_common_3000` | 500 | **M4** | 36.66 | 29.38 | 53.77 | 93.95 | 34.63 | 27.75 | 51.92 |
| `stage9a_common_3000` | 500 | **M5** | 37.28 | 30.26 | 54.58 | 94.03 | 34.27 | 27.60 | 51.87 |
| `stage9a_common_3000` | 500 | **M6** | 37.00 | 30.23 | 55.22 | 94.29 | 34.46 | 27.53 | 51.63 |
| `stage9a_common_3000` | 1,500 | **M1** | 37.10 | **30.37** | **55.51** | **94.52** | 34.52 | 27.55 | 52.04 |
| `stage9a_common_3000` | 1,500 | **M2** | 37.09 | 30.27 | 54.82 | 94.21 | 34.57 | 27.50 | 51.62 |
| `stage9a_common_3000` | 1,500 | **M3** | 37.09 | 30.36 | 54.85 | 93.89 | **34.76** | 27.62 | 51.92 |
| `stage9a_common_3000` | 1,500 | **M4** | 37.10 | 30.34 | 54.62 | 94.35 | 34.59 | 27.61 | 52.13 |
| `stage9a_common_3000` | 1,500 | **M5** | **37.28** | 30.22 | 54.86 | 94.50 | 34.60 | 27.66 | 52.14 |
| `stage9a_common_3000` | 1,500 | **M6** | 36.91 | 30.18 | 54.77 | 94.41 | 34.54 | 27.61 | 51.69 |
| `stage9a_common_3000` | 3,000 | **M1** | 36.91 | 29.89 | 55.09 | **94.58** | 34.56 | 27.57 | 52.21 |
| `stage9a_common_3000` | 3,000 | **M2** | 37.22 | 30.06 | **55.42** | 94.15 | **34.73** | **27.84** | 52.22 |
| `stage9a_common_3000` | 3,000 | **M3** | 37.01 | 30.02 | 54.53 | 93.80 | 34.70 | 26.98 | 51.37 |
| `stage9a_common_3000` | 3,000 | **M4** | 37.11 | 30.12 | 54.70 | 94.15 | 34.53 | 27.76 | 52.30 |
| `stage9a_common_3000` | 3,000 | **M5** | 37.11 | 30.00 | 54.61 | 94.18 | 34.55 | 27.74 | **52.32** |
| `stage9a_common_3000` | 3,000 | **M6** | **37.26** | **30.27** | 54.83 | 94.06 | 34.68 | 27.83 | 52.21 |
| `historical_dedicated_500` | 500 | **M2** *(ref)* | 37.41 | 30.59 | 55.16 | 94.18 | 34.83 | 27.79 | 51.66 |
| `historical_dedicated_500` | 500 | **M3** *(ref)* | 37.12 | 30.52 | 55.13 | 94.21 | 34.58 | 27.77 | 51.83 |
| `historical_dedicated_500` | 500 | **M5** *(ref)* | 37.04 | 30.29 | 54.74 | 94.24 | 34.24 | 27.67 | 51.62 |
| `historical_dedicated_500` | 500 | **M6** *(ref)* | 37.31 | 30.15 | 54.40 | 94.32 | 34.48 | 27.66 | 51.80 |

### 7.2 Reference Readout (`concat_h256`): Fine-Tuned & Frozen at `3,000` Updates

At `3,000` updates on reference `concat_h256` (`M0`: FT `36.13 / 28.68`, Frz `33.07 / 25.70`):
- **Fine-tuned `concat_h256`:** `M1 = 36.03 / 28.18`, `M2 = 36.64 / 29.03`, `M3 = 36.42 / 28.70`, `M4 = 36.79 / 28.75`, `M5 = 36.37 / 28.79`, **`M6 = 36.46 / 29.29`** (highest AP across all conditions; `M5 − M6 = -0.50 pp` AP, `p = 0.016`; `M6 − M3 = +0.60 pp` AP, `p = 0.018`; `M2 − M1 = +0.86 pp` AP, `p = 0.007`).
- **Frozen `concat_h256`:** `M1 = 33.37 / 26.14`, `M2 = 33.57 / 26.63`, `M3 = 33.59 / 26.47`, `M4 = 33.61 / 26.59`, `M5 = 33.58 / 26.54`, **`M6 = 33.93 / 26.72`** (`M2 − M1 = +0.49 pp` AP, `p = 0.028`; `M5 − M6 = -0.19 pp` AP, `p = 0.182`).

![Fig 6: Downstream Performance vs Budget](figures/fig6_downstream_vs_budget.png)

---

## 8. Paired Document Bootstraps & Training-Budget Interactions

Key primary fine-tuned `relational_h128` paired contrasts (`2,000` document resamples) and `3,000`-vs-`500` budget interactions (`reports/stage9a/paired_effect_sizes.csv`, `reports/stage9a/budget_interactions.csv`):

| Comparison | `500` ΔF1 (pp) [`p`] | `1,500` ΔF1 (pp) [`p`] | `3,000` ΔF1 (pp) [`p`] | **Int3k ΔF1** | `500` ΔAP (pp) [`p`] | `1,500` ΔAP (pp) [`p`] | `3,000` ΔAP (pp) [`p`] | **Int3k ΔAP** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M5 − M6** | +0.28 [0.420] | +0.37 [0.283] | -0.16 [0.716] | **-0.44** | +0.03 [0.918] | +0.04 [0.855] | -0.26 [0.236] | **-0.29** |
| **M5 − M2** | +0.53 [0.195] | +0.19 [0.560] | -0.11 [0.862] | **-0.64** | +0.27 [0.458] | -0.05 [0.877] | -0.06 [0.895] | **-0.33** |
| **M5 − M3** | +0.66 [0.032] | +0.19 [0.631] | +0.10 [0.746] | **-0.56** | +0.03 [0.914] | -0.14 [0.615] | -0.02 [0.954] | **-0.05** |
| **M3 − M2** | -0.13 [0.779] | +0.01 [0.992] | -0.21 [0.693] | **-0.08** | +0.24 [0.446] | +0.10 [0.710] | -0.04 [0.926] | **-0.28** |
| **M3 − M4** | -0.04 [0.955] | -0.01 [0.950] | -0.10 [0.734] | **-0.06** | +0.85 [0.288] | +0.02 [0.985] | -0.10 [0.709] | **-0.94** |
| **M2 − M1** | +0.09 [0.915] | -0.01 [0.992] | +0.30 [0.424] | **+0.22** | +0.97 [0.293] | -0.10 [0.780] | +0.17 [0.619] | **-0.80** |

Notice that even the lone `p = 0.032` F1 contrast at common-trajectory `500` (`M5 − M3 = +0.66 pp` F1, `ΔAP = +0.03 pp`) **vanished** at `1,500` (`+0.19 pp`, `p = 0.631`) and `3,000` (`+0.10 pp`, `p = 0.746`). Meanwhile, in **frozen `relational_h128` at `3,000` updates**, `M3`'s saturation produced statistically significant AP losses relative to every comparator (`M3 − M2 = -0.86 pp`, `p = 0.005`; `M3 − M4 = -0.78 pp`, `p = 0.012`; `M5 − M3 = +0.75 pp`, `p = 0.009`; `M6 − M3 = +0.85 pp`, `p = 0.003`), while `M5 − M6` remained null (`-0.10 pp`, `p = 0.650`).

![Fig 7: Paired Effects and Budget Interactions](figures/fig7_paired_effects_vs_budget.png)

---

## 9. Relational Disentanglement, Distance-Stratified Diagnostics, and Prediction Agreement

- **Participant-Matched Edge AP & Directionality (Fig. 8):** In primary fine-tuned `relational_h128` at `3,000` updates, `M2` led participant-matched edge AP (`55.42%`) and `M1` led reverse-direction rank accuracy (`94.58%`), ahead of `M5` (`54.61%` / `94.18%`), `M6` (`54.83%` / `94.06%`), and `M3` (`54.53%` / `93.80%`).
- **Distance-Stratified & Relation-Type Breakdown (`reports/stage9a/stratified_results.csv`):** Across close (`≤15` words), medium (`16–60`), and far (`>60`) causal pairs — as well as within-sentence vs cross-sentence and `CAUSE` vs `PRECONDITION` — no causal-masking advantage appeared at `3,000` updates. Differences in recall at `thr = 0.75` vs `0.80` (e.g., `M5` selected `thr = 0.80` with higher precision `32.5%` / lower recall `43.2%`, while `M6` selected `thr = 0.75` with `29.8%` precision / `49.7%` recall) reflect threshold discretization rather than ranking quality, confirmed by threshold-free AP (`M6 = 30.27%` vs `M5 = 30.00%`) and matched-top-k agreement.
- **High Prediction Agreement Persists Through `3,000` Updates:** In primary fine-tuned `relational_h128` at `3,000` updates, `M5 vs M6` logit correlation is **`r = 0.9936`** with matched-top-k Jaccard **`0.8544`** (even *higher* than `0.8000` at `500` updates!), `M5 vs M3` has `r = 0.9907` / Jaccard `0.8175`, and `M3 vs M4` has `r = 0.9897` / Jaccard `0.8004`. Longer MLM training did not diversify downstream causal predictions across masking policies.

![Fig 8: Participant-Matched Edge AP and Directionality vs Budget](figures/fig8_participant_matched_edge_vs_budget.png)

---

## 10. Artifacts Index

- **Configuration & Pre-Registered Protocol:** `configs/stage9a.yaml`, `reports/stage9a/experimental_protocol.md`
- **Source & Tests:** `src/stage9a_analysis.py`, `src/stage9a_plotting.py`, `scripts/run_stage9a.py`, `tests/test_stage9a.py`
- **Data & Audit Outputs:** `reports/stage9a/checkpoint_manifest.json`, `reports/stage9a/training_history.csv`, `reports/stage9a/mlm_milestone_results.csv`, `reports/stage9a/masking_exposure_analysis.csv`, `reports/stage9a/partner_visibility_results.csv`, `reports/stage9a/partner_visibility_summary.json`, `reports/stage9a/representation_similarity.csv`, `reports/stage9a/diagnostic_probe_results.csv`, `reports/stage9a/downstream_results.csv`, `reports/stage9a/stratified_results.csv`, `reports/stage9a/paired_effect_sizes.csv`, `reports/stage9a/budget_interactions.csv`, `reports/stage9a/fairness_audit.json`, `reports/stage9a/summary.json`, `reports/stage9a/execution_log.json`
- **Reports:** `reports/stage9a/stage9a_report.md`, `reports/stage9a/hypothesis_assessment.md`, `reports/stage9a/next_stage_recommendations.md`
- **Figures (PNG + PDF):** `reports/stage9a/figures/fig1_mlm_loss_vs_updates.*` through `fig8_participant_matched_edge_vs_budget.*`
