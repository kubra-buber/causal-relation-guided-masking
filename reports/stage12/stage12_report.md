# Stage 12 Report: External Cross-Corpus Transfer Evaluation on EventStoryLine v0.9

## 1. Executive Summary

Stage 12 tests whether intermediate-trained encoders developed on **MAVEN-ERE** (English Wikipedia) transfer out-of-distribution to an independent news event causality benchmark, **EventStoryLine (ESL) v0.9** (ECB+ multi-outlet web news, 22 topics, 258 documents, 5,334 event mentions, 5,625 extended causal pairs). All 27 imported intermediate encoders (Stage 11 `M2-S11`, `M7`, `M8`; Stage 9B `M2-S9B`, `M3`, `M4`, `M5`, `M6`; plus `M0` original DistilRoBERTa-base) across seeds `{42, 137, 2026}` passed SHA-256 verification with **0** exported auxiliary-head keys. Both the **primary transfer matrix** (`M0`, `M2-S11`, `M7`, `M8`: 120 runs) and the **secondary original-masking transfer matrix** (`M2-S9B`, `M3`, `M4`, `M5`, `M6`: 150 runs) were executed completely across all 5 topic-disjoint CV folds and both evaluation regimes (**270/270 fold runs**, **54 pooled out-of-fold seed runs**, `all_fairness_invariants_passed = true`, `maven_held_out_eval_accessed = false`).

### Headline Findings (RQ1–RQ5)

1. **Primary Endpoint — Frozen Encoder Undirected ESL ECI Transfer (Outcome D on E2E F1):**
   - `M7` (MLM + true directional causal auxiliary loss) achieves **37.33 ± 0.37% E2E F1** and **31.49 ± 1.64% E2E AP** (PM-AP **46.69%**), compared with `M2-S11` (**38.33 ± 1.19% F1**, **30.84 ± 0.93% AP**, PM-AP 45.78%) and `M8` (**38.11 ± 0.77% F1**, **31.26 ± 0.34% AP**, PM-AP 46.36%).
   - Paired topic-level bootstrap contrasts (20 unseen test topics, 2,000 resamples, Holm-Bonferroni adjusted $m=2$):
     - `M7 − M2-S11`: **−1.00 ± 1.12 pp F1** (`1/3` seeds, `1/5` folds, 95% topic CI `[-2.59, +1.06]`, $p = 0.335$, $p_{\text{Holm}} = 0.610$); **+0.65 ± 0.72 pp AP** (`3/3` seeds, 95% topic CI `[-1.15, +3.19]`, $p = 0.489$, $p_{\text{Holm}} = 0.978$); **+0.91 pp PM-AP**.
     - `M7 − M8`: **−0.78 ± 0.48 pp F1** (`0/3` seeds, `2/5` folds, 95% topic CI `[-2.22, +0.68]`, $p = 0.305$, $p_{\text{Holm}} = 0.610$); **+0.24 ± 1.94 pp AP** (`2/3` seeds, 95% topic CI `[-1.83, +2.24]`, $p = 0.832$, $p_{\text{Holm}} = 0.978$); **+0.32 pp PM-AP**.
   - Thus, on the standard undirected thresholded ESL E2E F1 benchmark, `M7` does **not** outperform `M2-S11` or `M8` (**Outcome D**).

2. **Crucial Mechanistic Discovery — Genuine Cross-Corpus Directional & Edge Representation Transfer (Independent ESL Layer-6 Probes):**
   - When evaluated with independent 5-fold OOF linear probes on frozen Layer-6 representations (`esl_probe_results.csv`):
     - **ESL Probe C (Causal Directionality on 5,602 directed `PRECONDITION`/`FALLING_ACTION` pairs):** `M7` achieves **69.91% directional accuracy / 75.92% AP / 77.00% AUROC**, outperforming `M2-S11` (**+4.89 pp** DirAcc / **+6.93 pp** AP / **+6.40 pp** AUROC) and `M8` (**+3.01 pp** DirAcc / **+3.91 pp** AP / **+3.66 pp** AUROC) across **all 3/3 seeds**.
     - **ESL Probe B (Participant-Matched Undirected Edge):** `M7` achieves **37.91% AP / 46.88% F1 / 63.74% AUROC**, beating `M2-S11` (**+1.67 pp** AP / **+2.89 pp** AUROC) and `M8` (**+0.62 pp** AP / **+1.95 pp** AUROC) across **all 3/3 seeds**.
     - **ESL Probe A (Causal Participation):** `M7` is slightly *lower* (**75.58% AP**) than `M2-S11` (76.32%), `M0` (76.40%), and `M8` (76.82%).
   - **Why Probe B/C transfer does not translate into primary ESL E2E F1:** (i) standard ESL evaluation is **undirected** (symmetrizing $(h_A, h_B)$ and $(h_B, h_A)$ discards the strong directional asymmetry learned by `M7`); (ii) full-document ESL candidate pools are dominated by non-participating pairs where MAVEN-trained participation priors (`Probe A`) do not match ESL's selective news `PLOT_LINK` schema; and (iii) dev-threshold calibration on only two dev topics (`37`, `41`) places frozen `M7` at a conservative lower-recall operating point (**42.89% recall** vs 46.20% `M2-S11` and 48.68% `M8`) even though its threshold-free frozen AP (31.49%) and PM-AP (46.69%) slightly edge out `M2-S11` in 3/3 seeds.

3. **End-to-End Fine-Tuning on ESL (RQ3):**
   - Full fine-tuning erases any `M7` advantage over `M8` and even slightly favors `M8` (**38.00 ± 0.72% F1 / 32.45 ± 0.50% AP**) over `M7` (**37.32 ± 0.75% F1 / 31.70 ± 0.33% AP**; `M7 − M8 = −0.68 ± 1.39 pp F1`, $p = 0.391$; `−0.75 ± 0.46 pp AP`, `0/3` seeds, $p = 0.300$). `M2-S11` fine-tuned exhibits elevated seed variance (`36.26 ± 3.68% F1` due to a single seed-2026 threshold/recall drop to `32.22%`), leaving `M7 − M2-S11 = +1.06 ± 4.41 pp F1` (`1/3` seeds, $p = 0.370$).

4. **Secondary Original-Masking Transfer (`M2-S9B`, `M3`, `M4`, `M5`, `M6` — RQ4):**
   - Pure causal masking (`M3`, `M5`) yields **zero** directional or edge probe transfer (`Probe C`: `M3 = 65.72%`, `M5 = 66.20%`, `M2-S9B = 65.75%`) and **no consistent cross-corpus ECI gain**. While frozen `M3` shows a thresholded F1 uptick over `M2-S9B` (`+1.15 pp`, topic $p = 0.011$) and `M4` (`+0.59 pp`, topic $p = 0.018$), its threshold-free AP disagrees (`+0.05 pp` vs `M2-S9B`, $p = 0.971$; **−0.54 pp vs `M4`**, `0/3` seeds favoring `M3`), and fine-tuned `M3` is completely null (`−0.09 pp` vs `M2-S9B`, `−0.13 pp` vs `M4`). Fine-tuned `M5` is null on F1 (`+0.23 pp` vs `M2-S9B`, `+0.59 pp` vs `M6`, $p > 0.43$) with a secondary unadjusted AP uptick (`+1.11 pp` vs `M2-S9B`, `+1.22 pp` vs `M6`) that does not appear in frozen F1 (`−0.10 pp` vs `M6`).

---

## 2. Dataset Provenance, Schema Mapping, and Leakage Audit

Full machine-readable audits are stored in [dataset_provenance.json](file:///home/kubra/cmpe586/reports/stage12/dataset_provenance.json), [dataset_audit.json](file:///home/kubra/cmpe586/reports/stage12/dataset_audit.json), [schema_mapping.md](file:///home/kubra/cmpe586/reports/stage12/schema_mapping.md), [overlap_audit.json](file:///home/kubra/cmpe586/reports/stage12/overlap_audit.json), and [split_manifest.json](file:///home/kubra/cmpe586/reports/stage12/split_manifest.json).

| Property | Measured Value |
|---|---|
| Authoritative Source | `tommasoc80/EventStoryLine` (`master.tar.gz`, CC BY 3.0) |
| Archive SHA-256 | `3b641362038d6378c222697f77b3376cda23a608c143479ca373b55e01998cbe` |
| Selected Version | **v0.9** (`annotated_data/v0.9` + `evaluation_format/full_corpus/v0.9/event_mentions_extended`) |
| Corpus Size | **22 topics**, **258 news documents** (5 with 0 gold causal relations), **5,334 event mentions** (`30` discontinuous spans preserved via exact subword pooling), **0** alignment failures |
| Extended Causal Pairs | **5,625** unordered mention pairs (`1,770` intra-sentence, `3,855` cross-sentence; `2,709 PRECONDITION`, `2,893 FALLING_ACTION`, `23 null`; **5,602** unambiguous directed pairs for Probe C) |
| Windowing (`L=512, O=0%`) | `357` windows; **100.00%** mention coverage; **96.18%** total causal-pair ceiling (`5,410/5,625`; **99.83%** intra, **94.50%** cross); `215` unreachable cross-window gold pairs counted as FN in E2E F1 |
| Candidate Pool (All 258 Docs) | `66,495` in-window unordered pairs (`10,318` intra, `56,177` cross), positive rate **8.14%** (`11.29:1` neg:pos) |
| Standard Split Protocol | 5-fold topic-disjoint CV over first 20 numeric topics (`233` docs, `5,069` total gold pairs, `4,854` reachable, `215` unreachable) + fixed Dev topics `37, 41` (`25` docs, `556` gold pairs, `0` unreachable) |
| MAVEN-ERE Train Overlap Audit | **0** exact text matches, **0** near-duplicates (`8-gram Jaccard >= 0.20`; max overall `0.004505`), **0** Wikipedia URLs in ESL; `56.75%` unique ESL trigger types (`74.09%` mention occurrences) appear in MAVEN-ERE train (**43.25%** MAVEN-OOV trigger types) |

> **Base-model pre-training caveat:** DistilRoBERTa-base was originally pre-trained on OpenWebText (2019), which may contain 2012–2014 web news articles from outlets present in ECB+/ESL. Stage 12 makes **no** claim that ESL text was unseen during DistilRoBERTa-base's original pre-training; rather, all intermediate conditions share identical DistilRoBERTa-base starting weights, and zero document overlap exists with the MAVEN-ERE intermediate-training corpus.

![Figure 1: Cross-corpus transfer architecture](figures/fig1_transfer_architecture.png)

![Figure 2: ESL dataset composition and candidate coverage](figures/fig2_esl_dataset_and_coverage.png)

---

## 3. Dev-Only Pilot Calibration and Protocol Lock

Before inspecting any comparative model or touching any CV test fold, a dev-only technical pilot on `M0` (Fold 0 train $\rightarrow$ dev Topics `37, 41`; [pilot_diagnostics.json](file:///home/kubra/cmpe586/reports/stage12/pilot_diagnostics.json)) established common optimization settings frozen identically across all 9 conditions:

- **Undirected Symmetric Scoring:** Using the existing `relational_h128` head (`Linear(3072,128) -> GELU -> Dropout(0.1) -> Linear(128,1)`), each unordered mention pair $\{A, B\}$ receives the symmetric average logit $\ell_{\text{sym}}(A, B) = \tfrac{1}{2}\big(f(z_{AB}) + f(z_{BA})\big)$, preserving the exact Stage 8A/9B/10/11 head geometry while honoring ESL v0.9's undirected benchmark convention.
- **Class Weighting:** Training-fold-only `pos_weight = sqrt(N_neg_train / N_pos_train)` ($\approx 3.28$–$3.40$), which outperformed MAVEN's `10.0` by `+2.34 pp` frozen and `+2.19 pp` fine-tuned on `M0` dev.
- **Optimization:** Frozen: `lr_head = 1e-3`, `15` epochs, patience `5`; Fine-tuned: `lr_encoder = 2e-5`, `lr_head = 5e-4`, `12` epochs, patience `4`. Best epoch and probability threshold ($\tau \in \{0.10, 0.12, \dots, 0.94\}$) were selected strictly on Dev Topics `37, 41` and applied unchanged to each fold's unseen test topics.
- **Fairness Invariants ([fairness_audit.json](file:///home/kubra/cmpe586/reports/stage12/fairness_audit.json)):** `270/270` fold runs verified; `100%` frozen encoder immutability (`SHA-256` identical before/after training); `100%` paired head initialization parity within every `(mode, seed, fold)`; `100%` test-fold candidate parity (`57,935` pooled OOF test candidates per seed); `0` AMP non-finite skips; `maven_held_out_eval_accessed = false`.

---

## 4. Main Multi-Seed External Transfer Results (Pooled OOF, 20 Unseen Topics)

All metrics below are **pooled micro out-of-fold** across all 20 CV test topics (`233` documents, `5,069` total gold pairs, `4,854` in-window reachable pairs, `215` unreachable cross-window gold pairs counted as FN in End-to-End metrics). Mean fold F1 is reported separately to avoid conflating macro-fold averages with pooled micro F1. Source: [aggregate_results.csv](file:///home/kubra/cmpe586/reports/stage12/aggregate_results.csv) and [downstream_results.csv](file:///home/kubra/cmpe586/reports/stage12/downstream_results.csv).

### 4.1 Primary Regime: Frozen Encoder Transfer (`relational_h128`, Undirected ESL v0.9)

| Matrix | Condition | E2E F1 (%) | E2E AP (%) | Prec (%) | Rec (%) | Cand F1 (%) | Cand AP (%) | Mean Fold F1 (%) | Intra F1 (%) | Cross F1 (%) | PM-AP (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary | `M0` | 37.78 ± 1.37 | 31.08 ± 1.33 | 30.86 | 48.85 | 38.41 | 32.45 | 36.85 | 48.74 | 33.29 | 46.01 |
| Primary | `M2-S11` | **38.33 ± 1.19** | 30.84 ± 0.93 | 32.81 | 46.20 | **39.02** | 32.21 | **37.03** | 48.50 | **33.94** | 45.78 |
| Primary | `M8` | 38.11 ± 0.77 | 31.26 ± 0.34 | 31.35 | 48.68 | 38.75 | 32.64 | 36.75 | **49.21** | 33.49 | 46.36 |
| Primary | `M7` | 37.33 ± 0.37 | **31.49 ± 1.64** | **33.15** | 42.89 | 38.03 | **32.89** | 36.08 | 48.24 | 32.64 | **46.69** |
| Secondary | `M2-S9B` | 37.23 ± 1.59 | 31.04 ± 1.63 | 31.03 | 46.60 | 37.87 | 32.42 | 36.27 | 48.27 | 32.65 | 45.96 |
| Secondary | `M3` | **38.38 ± 0.64** | 31.10 ± 1.79 | 32.49 | 47.27 | **39.06** | 32.47 | **36.71** | **48.54** | **34.03** | 45.92 |
| Secondary | `M4` | 37.79 ± 0.74 | **31.64 ± 1.76** | **33.05** | 44.91 | 38.48 | **33.04** | 35.71 | 47.51 | 33.61 | **46.69** |
| Secondary | `M5` | 37.48 ± 1.55 | 31.48 ± 1.99 | 30.62 | **48.46** | 38.10 | 32.88 | 36.56 | 48.18 | 33.03 | 46.43 |
| Secondary | `M6` | 37.58 ± 0.75 | 31.07 ± 1.03 | 31.21 | 47.25 | 38.23 | 32.44 | 36.66 | 48.39 | 33.04 | 46.06 |

### 4.2 Secondary Regime: End-to-End Fine-Tuned Transfer (`relational_h128`, Undirected ESL v0.9)

| Matrix | Condition | E2E F1 (%) | E2E AP (%) | Prec (%) | Rec (%) | Cand F1 (%) | Cand AP (%) | Mean Fold F1 (%) | Intra F1 (%) | Cross F1 (%) | PM-AP (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary | `M0` | 37.21 ± 1.61 | 30.54 ± 1.00 | **30.96** | 46.72 | 37.85 | 31.90 | 35.72 | 48.19 | 32.59 | 44.95 |
| Primary | `M2-S11` | 36.26 ± 3.68 | 30.84 ± 1.68 | 28.13 | 51.50 | 36.81 | 32.21 | 34.39 | 47.91 | 31.76 | 45.00 |
| Primary | `M8` | **38.00 ± 0.72** | **32.45 ± 0.50** | 29.91 | 52.08 | **38.60** | **33.88** | 36.72 | **48.46** | **33.64** | **46.91** |
| Primary | `M7` | 37.32 ± 0.75 | 31.70 ± 0.33 | 26.85 | **61.24** | 37.81 | 33.11 | **37.87** | 48.31 | 32.81 | 46.48 |
| Secondary | `M2-S9B` | 37.57 ± 2.37 | 31.14 ± 1.21 | **31.83** | 47.41 | 38.22 | 32.52 | 34.97 | 48.33 | 33.10 | 45.24 |
| Secondary | `M3` | 37.48 ± 2.65 | 31.70 ± 0.72 | 31.67 | 46.20 | 38.14 | 33.10 | 35.99 | 48.73 | 32.77 | 45.53 |
| Secondary | `M4` | 37.60 ± 1.43 | 31.73 ± 0.19 | 31.09 | 48.85 | 38.24 | 33.13 | 35.66 | **48.75** | 32.97 | 45.98 |
| Secondary | `M5` | **37.80 ± 1.91** | **32.25 ± 0.82** | 30.73 | **50.45** | **38.42** | **33.68** | 35.89 | 48.68 | **33.34** | **46.59** |
| Secondary | `M6` | 37.21 ± 2.20 | 31.03 ± 1.19 | 30.26 | 49.72 | 37.82 | 32.40 | **36.50** | 48.55 | 32.50 | 45.29 |

*Individual seed E2E F1 (%) — Frozen:* `M0`: 38.83, 38.29, 36.23; `M2-S11`: 38.59, 39.37, 37.03; `M8`: 38.95, 37.44, 37.94; `M7`: 37.75, 37.18, 37.06; `M2-S9B`: 39.07, 36.25, 36.38; `M3`: 39.05, 38.33, 37.77; `M4`: 38.62, 37.56, 37.20; `M5`: 39.24, 36.88, 36.31; `M6`: 37.77, 38.22, 36.75.  
*Individual seed E2E F1 (%) — Fine-Tuned:* `M0`: 39.00, 36.75, 35.89; `M2-S11`: 39.45, 37.09, 32.22; `M8`: 37.88, 38.78, 37.34; `M7`: 36.87, 36.89, 38.19; `M2-S9B`: 39.31, 38.52, 34.87; `M3`: 39.60, 38.32, 34.51; `M4`: 38.53, 38.31, 35.96; `M5`: 39.97, 36.35, 37.08; `M6`: 39.49, 37.05, 35.10.

![Figure 3: Frozen vs fine-tuned ESL F1 and AP](figures/fig3_frozen_vs_finetuned_f1_ap.png)

---

## 5. Paired Statistical Comparisons (Topic-Level Primary & Doc-Level Sensitivity)

Primary inference uses paired **topic-level** bootstrap resampling ($N_{\text{clusters}} = 20$ topics, $B = 2{,}000$ resamples) sharing identical resampled topic indices across compared conditions and seeds, with Holm-Bonferroni adjustment ($m = 2$) on the two pre-registered primary frozen contrasts (`M7 − M2-S11` and `M7 − M8`). Paired **document-level** bootstrap ($N_{\text{clusters}} = 233$ documents) is reported strictly as a secondary sensitivity check because documents within the same news topic are correlated. Source: [paired_seed_differences.csv](file:///home/kubra/cmpe586/reports/stage12/paired_seed_differences.csv) and [bootstrap_results.csv](file:///home/kubra/cmpe586/reports/stage12/bootstrap_results.csv).

### 5.1 Frozen Encoder Contrasts (Primary)

| Family | Contrast | $\Delta$ F1 (pp) | Seed SD | Seeds+ | Folds+ | Topic 95% CI (F1) | $p_{\text{topic}}$ ($p_{\text{Holm}}$) | Doc 95% CI (F1) | $\Delta$ AP (pp) | Topic 95% CI (AP) | $p_{\text{topic}}$ (AP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Primary** | `M7 − M2-S11` | **−1.00** | 1.12 | 1/3 | 1/5 | `[-2.59, +1.06]` | 0.335 (**0.610**) | `[-2.17, +0.11]` | +0.65 | `[-1.15, +3.19]` | 0.489 (0.978) |
| **Primary** | `M7 − M8` | **−0.78** | 0.48 | 0/3 | 2/5 | `[-2.22, +0.68]` | 0.305 (**0.610**) | `[-1.64, +0.07]` | +0.24 | `[-1.83, +2.24]` | 0.832 (0.978) |
| Secondary | `M8 − M2-S11` | −0.22 | 1.51 | 2/3 | 2/5 | `[-1.06, +0.80]` | 0.733 | `[-0.99, +0.53]` | +0.42 | `[-0.81, +2.59]` | 0.502 |
| Secondary | `M7 − M0` | −0.45 | 1.12 | 1/3 | 3/5 | `[-2.75, +1.49]` | 0.739 | `[-1.70, +0.70]` | +0.42 | `[-1.28, +2.51]` | 0.587 |
| Secondary | `M2-S11 − M0` | +0.55 | 0.69 | 2/3 | 3/5 | `[-0.99, +1.90]` | 0.518 | `[-0.41, +1.50]` | −0.23 | `[-1.25, +0.74]` | 0.590 |
| Masking | `M3 − M2-S9B` | +1.15 | 1.07 | 2/3 | 3/5 | `[+0.23, +2.02]` | 0.011 | `[+0.63, +1.64]` | +0.05 | `[-0.83, +0.63]` | 0.971 |
| Masking | `M3 − M4` | +0.59 | 0.17 | 3/3 | 5/5 | `[+0.09, +1.28]` | 0.018 | `[+0.18, +1.01]` | **−0.54** | `[-1.20, +0.07]` | 0.096 |
| Masking | `M5 − M2-S9B` | +0.24 | 0.36 | 2/3 | 4/5 | `[-0.11, +0.62]` | 0.179 | `[-0.07, +0.54]` | +0.44 | `[-0.27, +1.00]` | 0.303 |
| Masking | `M5 − M6` | −0.10 | 1.44 | 1/3 | 2/5 | `[-0.50, +0.28]` | 0.562 | `[-0.45, +0.25]` | +0.42 | `[-0.34, +0.87]` | 0.328 |
| Masking | `M5 − M3` | −0.91 | 0.95 | 1/3 | 2/5 | `[-1.86, +0.11]` | 0.090 | `[-1.40, -0.38]` | +0.39 | `[-0.27, +1.00]` | 0.264 |

### 5.2 Fine-Tuned Encoder Contrasts (Secondary)

| Family | Contrast | $\Delta$ F1 (pp) | Seed SD | Seeds+ | Folds+ | Topic 95% CI (F1) | $p_{\text{topic}}$ | $\Delta$ AP (pp) | Topic 95% CI (AP) | $p_{\text{topic}}$ (AP) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Secondary | `M7 − M2-S11` | +1.06 | 4.41 | 1/3 | 4/5 | `[-1.74, +3.35]` | 0.370 | +0.86 | `[-0.92, +2.87]` | 0.431 |
| Secondary | `M7 − M8` | −0.68 | 1.39 | 1/3 | 3/5 | `[-1.99, +0.88]` | 0.391 | −0.75 | `[-2.36, +0.59]` | 0.300 |
| Secondary | `M8 − M2-S11` | +1.74 | 3.35 | 2/3 | 3/5 | `[-0.51, +3.58]` | 0.123 | +1.61 | `[+0.25, +3.09]` | 0.021 |
| Secondary | `M7 − M0` | +0.11 | 2.21 | 2/3 | 3/5 | `[-2.76, +2.94]` | 0.939 | +1.16 | `[-0.13, +2.52]` | 0.093 |
| Secondary | `M2-S11 − M0` | −0.96 | 2.34 | 2/3 | 1/5 | `[-2.34, +0.41]` | 0.180 | +0.30 | `[-0.97, +1.55]` | 0.574 |
| Masking | `M3 − M2-S9B` | −0.09 | 0.34 | 1/3 | 3/5 | `[-1.01, +1.02]` | 0.818 | +0.55 | `[-0.59, +1.30]` | 0.376 |
| Masking | `M3 − M4` | −0.13 | 1.26 | 2/3 | 4/5 | `[-1.85, +1.37]` | 0.924 | −0.03 | `[-1.30, +1.09]` | 0.867 |
| Masking | `M5 − M2-S9B` | +0.23 | 2.22 | 2/3 | 3/5 | `[-1.29, +1.89]` | 0.778 | +1.11 | `[+0.36, +1.65]` | 0.002 |
| Masking | `M5 − M6` | +0.59 | 1.34 | 2/3 | 2/5 | `[-0.91, +1.96]` | 0.437 | +1.22 | `[+0.16, +2.28]` | 0.016 |

![Figure 4: Paired effects and 95% topic-level bootstrap CIs](figures/fig4_paired_effects_ci.png)

> **Statistical interpretation note:** Non-significant $p$-values and 95% CIs including zero do **not** establish formal statistical equivalence; with only 20 independent test topics and 3 training seeds, topic-level CIs have half-widths of ~1.5–2.5 pp, which can mask sub-1 pp effects. Conversely, all observed primary F1 point estimates for `M7` vs `M2-S11` (−1.00 pp) and `M7` vs `M8` (−0.78 pp) are negative, providing no evidence of a frozen undirected F1 transfer gain.

---

## 6. Mechanistic Diagnostics: Independent ESL Probes & Stratified Error Analysis

### 6.1 Independent 5-Fold OOF ESL Layer-6 Linear Probes (`esl_probe_results.csv`)

To isolate representation geometry from dev-threshold transfer and undirected MLP scoring, we trained independent L2-regularized logistic regression probes ($C = 1.0$) on frozen Layer-6 representations across the exact same 5 topic-disjoint CV folds (zero test-topic leakage):

- **Probe A (Causal Participation):** Trigger embedding $h_A$ predicting whether an ESL mention participates in any gold causal relation.
- **Probe B (Participant-Matched Undirected Edge):** Symmetrized pair features $[h_A + h_B;\ |h_A - h_B|;\ h_A \odot h_B]$ on participant-matched pairs only (both mentions causally participate).
- **Probe C (Causal Directionality Ranking):** Asymmetric directional pair features $[h_A;\ h_B;\ h_A - h_B;\ h_A \odot h_B]$ distinguishing gold $(A \to B)$ from reversed $(B \to A)$ on all **5,602** directed `PRECONDITION`/`FALLING_ACTION` ESL pairs.

| Condition | Probe A: Partic. AP (%) | Probe B: PM-Edge AP (%) | Probe B: PM-Edge F1 (%) | Probe B: AUROC (%) | Probe C: DirAcc (%) | Probe C: AP (%) | Probe C: AUROC (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M0` | 76.40 | 35.95 | 44.55 | 60.45 | 66.25 | 69.39 | 71.38 |
| `M2-S11` | 76.32 | 36.25 | 44.95 | 60.86 | 65.03 | 68.98 | 70.60 |
| `M8` | **76.82** | 37.29 | 45.65 | 61.80 | 66.91 | 72.01 | 73.34 |
| **`M7`** | 75.58 | **37.91** | **46.88** | **63.74** | **69.91** | **75.92** | **77.00** |
| `M2-S9B` | 76.24 | 36.53 | 45.04 | 61.11 | 65.75 | 70.05 | 71.52 |
| `M3` | 75.79 | 36.54 | 45.46 | 61.46 | 65.72 | 69.87 | 71.47 |
| `M5` | 75.78 | 36.75 | 45.60 | 61.71 | 66.20 | 70.40 | 72.04 |

**Key Mechanistic Insights:**
1. **`M7` transfers genuine directed causal-asymmetry geometry across corpora:** Across **all 3/3 seeds**, `M7` beats `M2-S11` by **+4.89 pp** DirAcc (**+6.93 pp** AP, **+6.40 pp** AUROC) and beats `M8` by **+3.01 pp** DirAcc (**+3.91 pp** AP, **+3.66 pp** AUROC) on unseen ESL news topics (`Probe C`), and beats both on participant-matched undirected edges (`Probe B`: **+1.67 pp** AP / **+2.89 pp** AUROC over `M2-S11`; **+0.62 pp** AP / **+1.95 pp** AUROC over `M8`, 3/3 seeds).
2. **`M8` structural confounder effect is also visible:** `M8` itself outperforms `M2-S11` on `Probe B` (+1.04 pp AP) and `Probe C` (+1.88 pp DirAcc, +3.03 pp AP). As audited in Stage 11 (`pair_sampling_audit.json`), `M8`'s constrained graph rewiring had `0%` exact true-edge overlap but retained a partial forward text-order bias (`~65%` vs `~82%` in `M7`), `~10.0%` reverse-edge overlap, `0.873` participant Jaccard, and residual degree shifts (`out_degree_tv ≈ 0.36`, `in_degree_tv ≈ 0.12`). Thus `M8` still trains generic pairwise and partial positional-order subspaces, while `M7`'s additional `+3.01 pp` DirAcc and `+1.95 pp` PM-Edge AUROC over `M8` isolates true causal supervision beyond `M8`'s generic pairwise objective.
3. **Pure causal masking (`M3`, `M5`) shows no cross-corpus probe transfer:** Both `M3` and `M5` remain within `±0.5 pp` of `M2-S9B` on all three ESL probes.

![Figure 5: Intra- vs cross-sentence F1 and independent ESL Layer-6 probes](figures/fig5_intra_vs_cross_sentence.png)

### 6.2 Stratified Breakdown and Fold/Seed Variability (`stratified_results.csv`, `fold_results.csv`)

- **Intra- vs. Cross-Sentence:** All models perform ~14–16 pp higher on intra-sentence ECI (`47.5`–`49.2%` F1) than cross-sentence ECI (`31.8`–`34.0%` F1). Frozen `M7` lags `M2-S11` mainly on cross-sentence F1 (`32.64%` vs `33.94%`, −1.31 pp) due to lower recall (`42.89%` vs `46.20%`) rather than worse ranking (cross-sentence E2E AP is actually higher for `M7`: `26.02%` vs `25.32%` `M2-S11` and `25.15%` `M8`).
- **False Positive Rates by Causal Participation Group (Frozen):** `M7` produces the **lowest** Group-2 (both causal participants) FPR (`19.77%` vs `22.27%` `M2-S11` and `24.70%` `M8`) and Group-1 FPR (`6.18%` vs `6.62%` `M2-S11` and `7.53%` `M8`). After fine-tuning, however, dev-selected thresholds for `M7` drop to `0.10`–`0.32`, driving `M7` into high recall (`61.24%`) and high Group-2 FPR (`35.04%` vs `27.92%` `M8`).
- **Relation Types, Distance, Rare & MAVEN-OOV Triggers (Frozen):** Because frozen `M7` operates at a stricter threshold, its recall is lower across every stratum (`PRECONDITION` 43.00% vs 45.08% `M2-S11`; `FALLING_ACTION` 42.85% vs 47.25%; `0–15w` 56.04% vs 59.10%; `61+w` 29.40% vs 31.82%; rare triggers `freq <= 2` 32.19% vs 35.86%; MAVEN-OOV triggers 36.83% vs 39.55%).
- **Topic Shift Dominates Seed Variance (Figure 6):** Across the 5 topic-disjoint folds, F1 swings by **>25–35 percentage points** (e.g., Fold 0 ~`16`–`25%` frozen vs Fold 3 ~`47`–`51%` frozen), vastly exceeding both seed SD (`0.4`–`1.6 pp` frozen) and between-model differences.

![Figure 6: Fold-level (topic shift) vs seed-level variability](figures/fig6_fold_and_seed_variability.png)

### 6.3 Representative Real-Data Error & Disagreement Examples (`error_examples.json`)

Inspecting frozen seed-42 OOF predictions reveals three illuminating patterns:

1. **`M7`-only True Positives over `M2-S11` and `M8` (cross-sentence & indirect causal links):**
   - `30_10ecbplus`: **restored** $\leftarrow$ **outage** (`FALLING_ACTION`, cross-sentence, 59 words apart; `M7 = 0.677` [pred 1] vs `M2-S11 = 0.382` [0], `M8 = 0.360` [0]) — *"Seacom restored for commercial ISPs... following an outage..."*
   - `20_11ecbplus`: **Levels** $\leftarrow$ **earthquake** (`FALLING_ACTION`, cross-sentence, 166 words; `M7 = 0.470` [1] vs `M2-S11 = 0.215` [0], `M8 = 0.156` [0]) — *"Earthquake Levels Villages... 'The earthquake was really strong...'"*
   - `18_10ecbplus`: **violence** $\leftarrow$ **dead** (`FALLING_ACTION`, intra-sentence, 14 words; `M7 = 0.654` [1] vs `M2-S11 = 0.372` [0], `M8 = 0.287` [0]).
2. **Shared Hard Group-2 False Positives (exposing ESL `PLOT_LINK` annotation incompleteness / schema divergence from MAVEN-ERE):**
   - `33_1ecbplus`: **shot** / **killed** (`label = 0 / NONE`, intra-sentence, 2 words; `M2-S11 = 0.980`, `M7 = 0.971`, `M8 = 0.987`) — *"Mother of 13 Zurana Horton shot and killed in a gang shooting..."*
   - `33_3ecbplus`: **shot** / **dead** (`label = 0 / NONE`, intra-sentence, 1 word; `M2-S11 = 0.983`, `M7 = 0.969`, `M8 = 0.988`) — *"innocent mother is shot dead shielding her child..."*
   - `18_9ecbplus`: **shot** / **fleeing** (`label = 0 / NONE`, intra-sentence, 8 words; `M2-S11 = 0.969`, `M7 = 0.973`, `M8 = 0.965`).
   - Under MAVEN-ERE guidelines, `shot -> killed` and `shot -> dead` are textbook causal relations; ESL v0.9 selectively annotates storyline-salient `PLOT_LINK`s, penalizing encoders calibrated to MAVEN-ERE's exhaustive causal schema.
3. **`M7`-Unique False Positives (plausible semantic causality not annotated in ESL, plus coreference confounds after fine-tuning):**
   - Frozen: `18_8ecbplus` **job** / **wounding** (`M7 = 0.851` vs `0.385`/`0.229`, *"lost his job, then returned... wounding both"* — plausible indirect motive unannotated in ESL).
   - Fine-tuned: `18_5ecbplus` **fired** / **fired** (`M7 = 0.921` vs `0.107`/`0.163`) and `14_9ecbplus` **charged** / **charged** (`M7 = 0.796` vs `0.029`/`0.061`) — coreferent identical triggers across sentences predicted as causal by `M7` due to its low fine-tuned threshold.
4. **Shared Long-Range Cross-Sentence False Negatives:**
   - `7_3ecbplus` **keep a hold on** $\leftarrow$ **ended** (`word_distance = 265`, all models `< 0.002`) and `1_1ecbplus` **continue** $\leftarrow$ **established** (`word_distance = 60`, all models `< 0.002`), requiring discourse-level coreference and world knowledge beyond DistilRoBERTa-base's pairwise span readout.

---

## 7. Runtime, Resource Usage, and Cross-Stage Synthesis Figure

- **Execution Environment:** Primary (`M0`, `M2-S11`, `M7`, `M8`, 120 runs) and Secondary (`M2-S9B`, `M3`, `M4`, `M5`, `M6`, 150 runs) matrices ran in parallel on the lab workstation `neonmind` (**2× NVIDIA GeForce RTX 4090**, 24 GB VRAM each) in `13.5 min` (GPU 0, `811.5 s`) and `16.7 min` (GPU 1, `1,001.5 s`) wall time (`1,786.93 s` summed per-run GPU time; peak VRAM `~0.49 GB` frozen, `~1.96 GB` fine-tuned). Prepare (`52.1 s`), dev-only pilots (`149.7 s`), and full pooled OOF analysis + 2,000-resample topic/doc bootstraps + independent ESL linear probes + 7 figures (`741.3 s`) ran locally ([execution_log.json](file:///home/kubra/cmpe586/reports/stage12/execution_log.json)).

![Figure 7: Within-protocol paired F1 effects across MAVEN-ERE and EventStoryLine v0.9](figures/fig7_maven_vs_esl_synthesis.png)

---

## 8. Answers to Stage 12 Research Questions (RQ1–RQ5)

- **RQ1 (Does explicit causal auxiliary supervision improve cross-corpus frozen encoder transfer?):** **Mixed — representation-level Yes, primary undirected E2E F1 No.** `M7` clearly transfers stronger frozen Layer-6 directional (`+4.89 pp` DirAcc vs `M2-S11`, 3/3 seeds) and participant-matched edge (`+1.67 pp` AP, `+2.89 pp` AUROC, 3/3 seeds) geometry to unseen ESL news topics, and edges out `M2-S11` on frozen E2E AP (`+0.65 pp`, 3/3 seeds, $p_{\text{Holm}} = 0.978$) and PM-AP (`+0.91 pp`). However, on the primary thresholded undirected E2E F1 endpoint it scores **−1.00 pp** below `M2-S11` ($p_{\text{Holm}} = 0.610$, Outcome D).
- **RQ2 (Does `M7` outperform both `M2-S11` and `M8` on ESL?):** **On directional and PM-edge probes Yes (`+3.01 pp` DirAcc and `+1.95 pp` PM-Edge AUROC over `M8`, 3/3 seeds); on standard undirected ESL ECI No** (`M7 − M8 = −0.78 pp` frozen F1, `0/3` seeds, $p_{\text{Holm}} = 0.610$; `−0.68 pp` fine-tuned F1, `−0.75 pp` fine-tuned AP, `0/3` seeds).
- **RQ3 (Does any frozen advantage persist after full fine-tuning on ESL?):** **No.** End-to-end fine-tuning on ESL eliminates any `M7` advantage over `M8` (`M8 = 38.00% F1 / 32.45% AP` vs `M7 = 37.32% F1 / 31.70% AP`), replicating the same pattern observed on MAVEN-ERE in Stage 11.
- **RQ4 (Do original causal masking methods `M3` and `M5` provide any external transfer advantage?):** **No consistent advantage.** Neither `M3` nor `M5` shows probe transfer or consistent F1+AP gains over `M2-S9B`, `M4`, and `M6` across frozen and fine-tuned regimes.
- **RQ5 (Are effects specific to intra-sentence, cross-sentence, or directionality?):** **Strongly specific to causal directionality and participant-matched edge discrimination (`Probe C` and `Probe B`), not intra- vs. cross-sentence undirected F1.** Standard undirected ESL evaluation hides `M7`'s strongest cross-corpus signal because symmetrizing $(A,B)$ and $(B,A)$ removes directional asymmetry, while selective ESL `PLOT_LINK` annotation penalizes MAVEN-style causal priors on non-storyline pairs.
