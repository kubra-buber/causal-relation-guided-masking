# Stage 10 Report — Locked Held-Out Evaluation of Causal-Relation-Guided Masking

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Repository:** `/home/kubra/cmpe586`  
**Evaluation Split:** `held_out_eval` (`710` documents, `813` non-overlapping 512-token windows, `492,394` ordered mention pairs, `419,552` unique directed event-pair candidates, `9,698` gold directed causal event pairs, `9,451` reachable [`97.45%`], `247` unreachable cross-window false negatives)  
**Locked Matrix:** `7` conditions (`M0–M6`) × `3` seeds (`42, 137, 2026`) × `2` readouts (`relational_h128` primary, `concat_h256` reference) × `2` modes (`finetuned` primary, `frozen` probe) = **`84` locked checkpoints**  
**Protocol Compliance:** Zero retraining, zero threshold recalibration, zero checkpoint re-selection, zero hyperparameter tuning on `held_out_eval`.

---

## 1. Executive Summary

The locked held-out evaluation on `held_out_eval` (`710` previously untouched MAVEN-ERE documents) **directly confirms and strengthens the Stage 9B development conclusions**:

1. **Primary Answer — No Causal-Masking Advantage:** Under the primary evaluation setting (**fine-tuned `relational_h128`**), neither causal-participant masking (`M3`: `36.49 ± 0.53%` E2E F1, `29.45 ± 0.37%` E2E AP) nor actual causal-pair independent-set masking (`M5`: `36.74 ± 0.18%` F1, `29.56 ± 0.16%` AP) outperforms generic event-trigger masking (`M2`: `36.78 ± 0.23%` F1, `29.56 ± 0.17%` AP), their matched shuffled controls (`M4`: `36.95 ± 0.17%` F1, `29.45 ± 0.27%` AP; `M6`: `36.89 ± 0.28%` F1, `29.63 ± 0.06%` AP), random MLM (`M1`: `36.86 ± 0.11%` F1, `29.51 ± 0.21%` AP), or the unadapted base encoder (`M0`: `36.87 ± 0.36%` F1, `29.64 ± 0.33%` AP).
2. **All Four Primary Masking-Specific Contrasts Are Slightly Negative:** On fine-tuned `relational_h128` (seed-averaged 2,000-resample paired document bootstrap), every primary contrast point estimate is $\le 0$:
   - `M3 - M2`: `-0.29 ± 0.30 pp` F1 (`0/3` seeds > 0, `95% CI [-0.60, +0.01]`, `p = 0.069`, `p_Holm = 0.207`), `-0.12 ± 0.34 pp` AP (`p = 0.292`, `p_Holm = 1.000`).
   - `M3 - M4`: `-0.46 ± 0.43 pp` F1 (`1/3` seeds > 0, `95% CI [-0.84, -0.09]`, `p = 0.018`, `p_Holm = 0.072`), `-0.01 ± 0.10 pp` AP (`p = 0.901`, `p_Holm = 1.000`).
   - `M5 - M2`: `-0.04 ± 0.33 pp` F1 (`2/3` seeds > 0, `95% CI [-0.30, +0.21]`, `p = 0.757`, `p_Holm = 0.757`), `-0.01 ± 0.31 pp` AP (`p = 0.868`, `p_Holm = 1.000`).
   - `M5 - M6`: `-0.15 ± 0.44 pp` F1 (`1/3` seeds > 0, `95% CI [-0.42, +0.12]`, `p = 0.277`, `p_Holm = 0.554`), `-0.07 ± 0.17 pp` AP (`p = 0.506`, `p_Holm = 1.000`).
3. **Stage 9B's Small Dev `M5 - M6` AP Hint Did Not Replicate:** Stage 9B's modest non-significant `M5 - M6` development AP lead (`+0.27 ± 0.26 pp`, `3/3` seeds > 0, `p = 0.165`) vanished on held-out data (`-0.07 ± 0.17 pp`, `p = 0.506`, `p_Holm = 1.000`).
4. **Clear Frozen-vs-Fine-Tuned Dissociation for General Intermediate MLM:** In **frozen probes**, intermediate MLM delivers a robust, reproducible held-out gain over `M0` (`M1 - M0 = +0.96 pp` AP in `relational_h128` and `+1.06 pp` AP in `concat_h256`, both `3/3` seeds, `p < 0.001`), and generic event masking (`M2`) adds a smaller reproducible AP gain over random MLM (`M2 - M1 = +0.21 pp` in `relational_h128`, `p = 0.009`; `+0.14 pp` in `concat_h256`, `p = 0.031`; `3/3` seeds in both). Yet even in frozen probes, causal masking (`M3`, `M5`) yields **zero threshold-free AP benefit** over `M2`, `M4`, or `M6` (`|ΔAP| ≤ 0.08 pp`, all `p_Holm ≥ 0.348`), and full fine-tuning erases even the general `M1/M2 - M0` frozen advantage.
5. **Downstream Architecture & Mode Dominate Masking Policy:** Replacing `concat_h256` with parameter-matched `relational_h128` adds **`+1.19 pp` E2E F1** and **`+1.22 pp` E2E AP** across all 7 fine-tuned conditions (`+4.28 pp` F1 / `+3.93 pp` AP for fine-tuning over frozen probes), dwarfing all masking-policy differences by an order of magnitude.

---

## 2. Pre-Access Verification, Integrity, and Determinism

All pre-access checks completed and passed before any `held_out_eval` content was read (full record in [checkpoint_verification.json](file:///home/kubra/cmpe586/reports/stage10/checkpoint_verification.json), [held_out_access_log.json](file:///home/kubra/cmpe586/reports/stage10/held_out_access_log.json), and [execution_log.json](file:///home/kubra/cmpe586/reports/stage10/execution_log.json)):

- **Split integrity:** `train` (`2,622`), `internal_dev` (`291`), and `held_out_eval` (`710`) are strictly disjoint (`0` document overlaps across all three split pairs).
- **Held-out file integrity:** All three Stage 3 downstream held-out files (`held_out_eval_windows.jsonl`, `held_out_eval_labels.jsonl`, `held_out_eval_gold_event_pairs.jsonl`) matched their pre-recorded Stage 3 SHA-256 checksums (`100%` match).
- **Checkpoint integrity:** `84/84` downstream `model_state.pt` files matched both `reports/stage9b/checkpoint_manifest.json` and `reports/stage9b/downstream_results.csv` SHA-256 digests (`0` mismatches); `18/18` MLM checkpoints reloaded cleanly with `100%` backbone `encoder_state_sha256` verification.
- **Discrepancies resolved prior to access:**
  1. `reports/stage9b/final_evaluation_protocol.md` formatted thresholds to 2 decimals for display, whereas `model_config.json` and `reports/stage9b/downstream_results.csv` agree exactly (`< 1e-12`) across all 84 checkpoints; Stage 10 applied exact unrounded floating-point thresholds.
  2. The `56` checkpoints trained on the lab workstation recorded `/dev/shm/cmpe586_kubra/...` encoder paths in `model_config.json`; Stage 10 remapped that prefix in memory to the local repository root without modifying any file on disk, verifying every frozen MLM backbone SHA-256 at load time.
- **Candidate parity & determinism:** All `84/84` runs produced the exact same `419,552` unique directed event-pair candidates and identical per-pair mention counts (`0` parity violations). A repeat GPU FP16 inference pass on `finetuned_relational_h128_M5_s42` yielded `max_abs_logit_diff = 0.0` and `100%` binary prediction agreement across all `419,552` pairs (`4.23 s`).

---

## 3. Main Held-Out Results (3-Seed Aggregated)

Complete per-seed results for all 84 checkpoints are stored in [downstream_results.csv](file:///home/kubra/cmpe586/reports/stage10/downstream_results.csv) and seed-aggregated statistics in [aggregate_results.csv](file:///home/kubra/cmpe586/reports/stage10/aggregate_results.csv). End-to-end metrics penalize all `247` unreachable cross-window gold relations (`2.55%` of `9,698` gold pairs) as false negatives; candidate-restricted metrics evaluate strictly on the `9,451` reachable gold positives and `410,101` reachable negatives.

### 3.1 Primary Setting: Fine-Tuned `relational_h128` (`held_out_eval`, 3 Seeds)

| Cond | Seeds (`42 / 137 / 2026`) E2E F1 (%) | E2E F1 Mean ± SD | E2E AP Mean ± SD | E2E Prec (%) | E2E Rec (%) | Cand F1 (%) | Cand AP (%) | PM-AP (%) | DirAcc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **M0** | `36.89 / 36.50 / 37.22` | `36.87 ± 0.36` | **`29.64 ± 0.33`** | `34.59` | `39.51` | `37.31` | `30.42` | `53.16` | **`93.82`** |
| **M1** | `36.78 / 36.99 / 36.81` | `36.86 ± 0.11` | `29.51 ± 0.21` | `34.22` | `40.04` | `37.30` | `30.28` | `52.84` | `93.72` |
| **M2** | `37.03 / 36.74 / 36.58` | `36.78 ± 0.23` | `29.56 ± 0.17` | `33.78` | `40.57` | `37.21` | `30.34` | **`53.19`** | `93.49` |
| **M3** | `37.02 / 36.50 / 35.97` | `36.49 ± 0.53` | `29.45 ± 0.37` | `35.20` | `38.23` | `36.95` | `30.22` | `52.73` | `93.72` |
| **M4** | `37.00 / 37.09 / 36.76` | **`36.95 ± 0.17`** | `29.45 ± 0.27` | `32.54` | `43.08` | **`37.36`** | `30.22` | `52.94` | `93.60` |
| **M5** | `36.61 / 36.95 / 36.67` | `36.74 ± 0.18` | `29.56 ± 0.16` | `33.63` | `40.71` | `37.17` | `30.33` | `52.69` | `93.54` |
| **M6** | `37.21 / 36.68 / 36.78` | `36.89 ± 0.28` | `29.63 ± 0.06` | `33.87` | `40.62` | `37.32` | `30.40` | `53.17` | `93.60` |

![Figure 1: Held-Out F1 and AP across M0-M6](figures/fig1_heldout_f1_ap_multiseed.png)

### 3.2 Secondary Robustness Settings (`held_out_eval`, 3-Seed Mean ± SD)

| Cond | FT `concat_h256` F1 / AP (%) | Frozen `relational_h128` F1 / AP (%) | Frozen `concat_h256` F1 / AP (%) |
|---|---:|---:|---:|
| **M0** | `35.81 ± 0.77` / `28.45 ± 0.63` | `31.84 ± 0.31` / `24.67 ± 0.29` | `31.13 ± 0.05` / `23.90 ± 0.13` |
| **M1** | `35.64 ± 0.69` / `28.41 ± 0.33` | `32.45 ± 0.79` / `25.62 ± 0.39` | `31.96 ± 0.16` / `24.96 ± 0.09` |
| **M2** | `35.59 ± 1.10` / `28.39 ± 0.24` | `32.28 ± 0.25` / `25.83 ± 0.20` | `32.38 ± 0.13` / `25.11 ± 0.07` |
| **M3** | `35.75 ± 0.60` / `28.23 ± 0.11` | `32.76 ± 0.50` / `25.75 ± 0.41` | `32.31 ± 0.26` / `25.15 ± 0.16` |
| **M4** | `35.08 ± 1.14` / `28.28 ± 0.33` | `32.62 ± 0.76` / `25.77 ± 0.38` | `31.92 ± 0.49` / `25.11 ± 0.19` |
| **M5** | `35.72 ± 0.61` / `28.23 ± 0.17` | `32.73 ± 0.57` / `25.82 ± 0.37` | `32.09 ± 0.35` / `25.09 ± 0.16` |
| **M6** | `35.72 ± 0.61` / `28.27 ± 0.23` | `32.96 ± 0.70` / `25.84 ± 0.23` | `32.06 ± 0.43` / `25.06 ± 0.17` |

*Interpretation note:* Do not rank conditions by raw mean score alone — across fine-tuned `relational_h128`, the entire spread between `M0, M1, M2, M4, M5, M6` is only `0.21 pp` in F1 (`36.74%–36.95%`) and `0.19 pp` in AP (`29.45%–29.64%`), comparable to or smaller than single-condition 3-seed standard deviations (`0.11–0.53 pp`).

---

## 4. Paired Statistical Comparisons and Multiplicity Control

Full per-seed paired differences are in [paired_seed_differences.csv](file:///home/kubra/cmpe586/reports/stage10/paired_seed_differences.csv) and all 128 bootstrap rows (per-seed + `seed_avg`, 2,000 identical document resamples across `709` active held-out documents) in [bootstrap_results.csv](file:///home/kubra/cmpe586/reports/stage10/bootstrap_results.csv). Holm-Bonferroni adjusted p-values (`p_Holm`) control family-wise error across the 4 pre-registered primary masking-specific contrasts (`M3-M2`, `M3-M4`, `M5-M2`, `M5-M6`) within each `(mode, readout_tag, seed_scope, metric)` family while preserving unadjusted p-values.

### 4.1 Primary Setting (`finetuned relational_h128`, Seed-Averaged Paired Document Bootstrap)

| Family | Contrast | Mean ΔF1 ± Seed SD (pp) | Seeds > 0 | 95% Doc-Boot CI (F1) | `p` (`p_Holm`) | Mean ΔAP ± Seed SD (pp) | Seeds > 0 | 95% Doc-Boot CI (AP) | `p` (`p_Holm`) |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| **Primary** | **M3 − M2** | `-0.29 ± 0.30` | `0/3` | `[-0.60, +0.01]` | `0.069` (`0.207`) | `-0.12 ± 0.34` | `1/3` | `[-0.35, +0.10]` | `0.292` (`1.000`) |
| **Primary** | **M3 − M4** | `-0.46 ± 0.43` | `1/3` | `[-0.84, -0.09]` | `0.018` (`0.072`) | `-0.01 ± 0.10` | `2/3` | `[-0.18, +0.18]` | `0.901` (`1.000`) |
| **Primary** | **M5 − M2** | `-0.04 ± 0.33` | `2/3` | `[-0.30, +0.21]` | `0.757` (`0.757`) | `-0.01 ± 0.31` | `2/3` | `[-0.23, +0.22]` | `0.868` (`1.000`) |
| **Primary** | **M5 − M6** | `-0.15 ± 0.44` | `1/3` | `[-0.42, +0.12]` | `0.277` (`0.554`) | `-0.07 ± 0.17` | `2/3` | `[-0.28, +0.15]` | `0.506` (`1.000`) |
| Secondary | M5 − M3 | `+0.25 ± 0.58` | `2/3` | `[-0.02, +0.54]` | `0.085` (—) | `+0.11 ± 0.35` | `1/3` | `[-0.06, +0.28]` | `0.240` (—) |
| Secondary | M1 − M0 | `-0.01 ± 0.46` | `1/3` | `[-0.30, +0.31]` | `0.991` (—) | `-0.14 ± 0.36` | `1/3` | `[-0.45, +0.18]` | `0.400` (—) |
| Secondary | M2 − M1 | `-0.08 ± 0.28` | `1/3` | `[-0.37, +0.22]` | `0.586` (—) | `+0.06 ± 0.38` | `1/3` | `[-0.20, +0.32]` | `0.670` (—) |
| Secondary | M2 − M0 | `-0.09 ± 0.48` | `2/3` | `[-0.46, +0.29]` | `0.674` (—) | `-0.08 ± 0.40` | `1/3` | `[-0.42, +0.29]` | `0.707` (—) |

![Figure 2: Paired Masking Effects with 95% CIs](figures/fig2_paired_effects_heldout.png)

### 4.2 Secondary Settings — Key Contrasts & Threshold-Transfer Artifacts

- **Fine-tuned `concat_h256`:** Threshold-free AP shows zero causal advantage across all primary contrasts (`M3 - M2 = -0.17 pp`, `p_Holm = 0.720`; `M3 - M4 = -0.05 pp`, `p_Holm = 1.000`; `M5 - M2 = -0.17 pp`, `p_Holm = 0.720`; `M5 - M6 = -0.04 pp`, `p_Holm = 1.000`). On F1, `M3 - M4 = +0.67 ± 0.55 pp` (`3/3` seeds, `p_Holm < 0.001`) reflects `M4`'s unusually low held-out F1 (`35.08%`, especially seed 2026 at `34.05%` due to an early dev checkpoint epoch 4 / threshold `0.728` transfer mismatch) rather than a superior `M3` representation, as confirmed by `M3 - M4` AP (`-0.05 pp`, `p = 0.679`) and `M3 - M2` F1 (`+0.16 pp`, `p_Holm = 1.000`).
- **Frozen `relational_h128`:** Domain adaptation (`M1 - M0 = +0.96 ± 0.12 pp` AP, `p < 0.001`; `M2 - M0 = +1.16 ± 0.09 pp` AP, `p < 0.001`) and generic event masking (`M2 - M1 = +0.21 ± 0.20 pp` AP, `3/3` seeds, `p = 0.009`) are clear and reproducible. Conversely, every primary causal contrast is slightly negative in threshold-free AP (`M3 - M2 = -0.08 pp`, `M3 - M4 = -0.02 pp`, `M5 - M2 = -0.01 pp`, `M5 - M6 = -0.03 pp`; all `p_Holm ≥ 0.348`). Nominal frozen F1 advantages for `M3 - M2` (`+0.48 pp`, `p_Holm = 0.004`) and `M5 - M2` (`+0.45 pp`, `p_Holm = 0.004`) are threshold-transfer artifacts (`M2` carried conservative dev thresholds `0.69–0.70`, lowering held-out recall to `30.58%`, whereas `M3`/`M5` carried `0.65` on seeds 137/2026; meanwhile `M6` reached `32.96%` F1 and beat `M5` by `+0.23 pp`, `p_Holm = 0.038`).
- **Frozen `concat_h256`:** Strong domain adaptation (`M1 - M0 = +1.06 pp` AP, `+0.83 pp` F1, `p ≤ 0.001`) and generic event masking (`M2 - M1 = +0.42 pp` F1 [`p = 0.004`], `+0.14 pp` AP [`p = 0.031`], `3/3` seeds in both), with no causal AP advantage (`M3 - M2 = +0.04 pp`, `M3 - M4 = +0.04 pp`, `M5 - M2 = -0.02 pp`, `M5 - M6 = +0.02 pp`; all `p_Holm = 1.000`).

**Uncertainty distinction:** Document-bootstrap 95% CIs reflect document-sampling uncertainty across the `709` active held-out documents conditional on the trained models; the 3-seed SD reflects observed training-replication variability (`0.10–0.58 pp`), which is frequently as large as or larger than the document-bootstrap half-widths. Non-significant differences describe small observed effect sizes and do **not** constitute formal proof of statistical equivalence across unseen seeds or setups.

---

## 5. Development (`Stage 9B`) vs. Held-Out (`Stage 10`) Comparison

Full side-by-side metrics are in [dev_vs_heldout.csv](file:///home/kubra/cmpe586/reports/stage10/dev_vs_heldout.csv).

- **Absolute level shift:** Applying locked dev-selected thresholds to `held_out_eval` produces a modest, uniform shift of `-0.22` to `-0.46 pp` F1 and `-0.65` to `-1.18 pp` AP in fine-tuned `relational_h128` (and `-1.1` to `-2.2 pp` in frozen probes), reflecting normal generalization gap plus `held_out_eval`'s slightly higher unreachable-gold rate (`2.55%` vs `1.51%` on `internal_dev`).
- **Do Stage 9B conclusions reproduce?**
  - **Null causal-masking contrasts:** **Yes, completely.** Neither `M3` nor `M5` beats its matched controls on either split.
  - **`M5`'s small dev AP advantage (`+0.27 pp` over `M6`):** **Does NOT persist** (`-0.07 pp` on `held_out_eval`; and Stage 9B's isolated `concat_h256` dev `M5 - M6` AP gap of `+0.89 pp` also collapsed to `-0.04 pp` on held-out).
  - **Generic event masking (`M2`) over random MLM (`M1`):** **Reproduces reliably in frozen probes** (`+0.42 pp` dev AP $\to$ `+0.21 pp` held-out AP in `relational_h128`, `p = 0.009`; `+0.11 pp` $\to$ `+0.14 pp` in `concat_h256`, `p = 0.031`), **but does not survive end-to-end fine-tuning** (`-0.08 pp` F1 / `+0.06 pp` AP on held-out).
  - **Relational classifier (`relational_h128`) over `concat_h256`:** **Reproduces strongly and uniformly** (`+1.19 pp` fine-tuned F1 and `+1.22 pp` fine-tuned AP on held-out, matching Stage 8A/9B).
  - **Masking effects vs. seed variability:** Across fine-tuned models, every primary masking contrast (`|ΔF1| ≤ 0.46 pp`, `|ΔAP| ≤ 0.12 pp`) sits within or near the 3-seed paired SD (`0.10–0.44 pp`).

![Figure 3: Development vs. Held-Out Comparison](figures/fig3_dev_vs_heldout.png)

![Figure 4: Frozen vs. Fine-Tuned Held-Out Results](figures/fig4_frozen_vs_finetuned_heldout.png)

![Figure 5: Relational vs. Concatenation Readout Comparison](figures/fig5_relational_vs_concat_heldout.png)

---

## 6. Exploratory Error Analysis and Real-Data Held-Out Examples

Complete stratified metrics appear in [stratified_results.csv](file:///home/kubra/cmpe586/reports/stage10/stratified_results.csv) and concrete examples in [error_examples.json](file:///home/kubra/cmpe586/reports/stage10/error_examples.json).

### 6.1 Stratified Performance (`finetuned relational_h128`, 3-Seed Mean across `M0–M6`)

- **`CAUSE` vs. `PRECONDITION` recall:** `CAUSE` recall is consistently ~27 pp higher than `PRECONDITION` recall across all conditions (`61.3%–66.1%` vs. `33.6%–38.5%`; e.g., `M2`: `62.35%` vs `36.19%`, `M3`: `61.27%` vs `33.60%`, `M5`: `63.77%` vs `36.07%`).
- **Sentence scope & trigger distance:** Intra-sentence recall (`53.4%–59.2%`) exceeds cross-sentence recall (`30.3%–34.6%`) by ~24 pp. Recall decays steeply with trigger word distance: `0–15 words` (`49.6%–55.5%`) $\to$ `16–60 words` (`34.6%–39.3%`) $\to$ `61+ words` (`30.2%–34.1%`). Backward-order relations (`tgt` before `src`) remain much harder (`25.6%–29.2%`) than forward-order relations (`39.6%–44.6%`).
- **Negative FPR by causal participation & participant-matched edge discrimination:** Normalized negative FPR increases monotonically with endpoint causal participation across every condition (`Group 0` neither causal: `1.19%–1.56%`; `Group 1` one causal: `1.73%–2.19%`; `Group 2` both causal: `2.14%–2.66%`). Critically, on the hardest participant-matched subset (`Group 2` negatives vs. gold positives), causal masking does **not** improve edge discrimination: `M0 = 53.16%`, `M2 = 53.19%`, `M6 = 53.17%`, `M4 = 52.94%`, `M1 = 52.84%`, `M3 = 52.73%`, `M5 = 52.69%` PM-AP.
- **Reverse-direction discrimination:** Directional ranking accuracy is high and tightly clustered across all conditions (`93.49%–93.82%`, with `M0` highest at `93.82%`), and reverse-direction FPR is low (`0.42%–0.73%`).
- **Massive error convergence across all 21 primary checkpoints:** Of `9,451` reachable gold relations, **`4,213` (`44.58%`) are missed by all 21 checkpoints** (`5,126` missed by $\ge 15/21$). Conversely, **`3,366` negative pairs are predicted positive by all 21 checkpoints** (`5,793` by $\ge 15/21$).

![Figure 6: Stratified Error Analysis on Held-Out Eval](figures/fig6_stratified_error_analysis.png)

### 6.2 Representative Real-Data Held-Out Examples (`finetuned relational_h128`)

1. **Shared False Positive (all 21/21 checkpoints, mean prob `0.992`):** *Doc `998a23de...`*, `Allegations` $\to$ `transformed` (`gold=0`, Group 0): *"Allegations of foreign support for the rebels led to a United States intervention in the conflict, which later transformed into an Organization of American States occupation..."* — Models conflate chained indirect discourse transitions (`led to ... which later transformed`) with a direct gold causal link.
2. **Shared False Negative (all 21/21 checkpoints, mean prob `0.000`):** *Doc `3a6a8b62...`*, `suffered` $\to$ `appointed` (`gold=1`, `PRECONDITION`, 4 sentences / 81 words apart): *"The Highland Brigade suffered the worst casualties... [4 sentences later] General Lord Roberts was appointed Commander in Chief..."* — Long-range historical preconditions without explicit local causal connectives remain opaque to all encoders.
3. **Reverse-Direction Error (all 21/21 checkpoints, mean prob `0.955`):** *Doc `30050efdc...`*, `signed` $\to$ `ended` (`gold=0`, reverse `ended -> signed` annotated gold, backward lexical order): *"The war ended in 1967 when ... signed a ceasefire..."* — All encoders strongly predict `signed -> ended` due to real-world causal plausibility even when the annotation marks the reverse/lexical pairing.
4. **Symmetric Policy Disagreements (`M3`/`M5` vs. `M2`/`M4`/`M6`):** Disagreements occur symmetrically in both directions on borderline pairs (probs `0.55–0.82`) with no systematic structural gain for causal masking:
   - *Favorable to `M3`/`M5`:* *Doc `f4609147...`*, `Disguised` $\to$ `deaths` (`PRECONDITION`, 65 words apart: *"Disguised as Arab workmen ... planted a bomb ... inflicted deaths"*): `M3 = 0.731` (`2/3`), `M5 = 0.730` (`2/3`) vs `M2 = 0.560` (`1/3`), `M6 = 0.582` (`1/3`), though `M0` (`0.703`, `2/3`) and `M1` (`0.709`, `2/3`) also recovered it.
   - *Unfavorable to `M3`:* *Doc `6fc6538b...`*, `deployed` $\to$ `provide` (`PRECONDITION`, intra-sentence: *"volunteers were deployed to restore ... provide food"*): `M2 = 0.873` (`3/3`), `M4 = 0.843` (`3/3`) vs `M3 = 0.743` (`1/3`).
   - *Unfavorable to `M5`:* *Doc `d9bf6f72...`*, `inspired` $\to$ `write` (`PRECONDITION`, intra-sentence: *"The clash inspired British Major John André to write a satirical ballad"*): `M2 = 0.818` (`3/3`), `M6 = 0.805` (`3/3`) vs `M5 = 0.684` (`0/3`).

### 6.3 MLM Reconstruction Gain vs. Held-Out Downstream Gain

![Figure 7: MLM Causal Reconstruction Gain vs. Held-Out Downstream Gain](figures/fig7_mlm_vs_downstream_heldout.png)

Across `M2–M6` (matched `25%` event budget), Stage 9B's reproducible causal-trigger MLM reconstruction gains (especially `M5`'s `+8.6 pp` causal-trigger accuracy over `M0` and `+1.5 pp` over `M6`) do **not** correlate positively with held-out fine-tuned E2E F1 or frozen E2E AP.

---

## 7. Artifacts Generated

All Stage 10 artifacts are saved under `reports/stage10/`:
- Reports: `experimental_protocol.md`, `stage10_report.md`, `final_project_assessment.md`, `research_questions_and_answers.md`, `limitations.md`, `next_stage_recommendations.md`.
- Verification & logs: `checkpoint_verification.json`, `held_out_access_log.json`, `execution_log.json`, `summary.json`, `error_examples.json`.
- Tables: `downstream_results.csv` (84 rows), `aggregate_results.csv` (28 rows), `paired_seed_differences.csv` (32 rows), `bootstrap_results.csv` (128 rows), `stratified_results.csv` (476 rows), `dev_vs_heldout.csv` (60 rows).
- Saved event-level predictions: `predictions/{mode}_{readout_tag}_{condition}_s{seed}_event_preds.jsonl.gz` (84 files) + `predictions/candidate_metadata.jsonl.gz`.
- Publication figures (`figures/`, PNG + PDF): `fig1_heldout_f1_ap_multiseed`, `fig2_paired_effects_heldout`, `fig3_dev_vs_heldout`, `fig4_frozen_vs_finetuned_heldout`, `fig5_relational_vs_concat_heldout`, `fig6_stratified_error_analysis`, `fig7_mlm_vs_downstream_heldout`.
