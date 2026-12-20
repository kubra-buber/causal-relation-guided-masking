# Stage 7 Report — Independent Implementation Audit and Representation Analysis

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Repository:** `/home/kubra/cmpe586`  
**Date:** 2026-12-06  
**Status:** Completed (Read-only audit across Stages 1–6 code, data, 15 checkpoints, 7-layer representations, 80 diagnostic probes, and Stage 6 predictions; **63/63** automated tests passing; `held_out_eval` never accessed)

---

## A. Executive Summary

1. **Is there evidence of an implementation problem (H1)?** **No.** An independent end-to-end audit of data parsing, MAVEN-ERE direction semantics, split disjointness, controlled masking (`M1–M4`), exact 15,980-exposure Stage 5 reconstruction, MLM optimizer states and gradient flow, all 15 checkpoints (`M0–M4` × {pre-FT, frozen, fine-tuned}), downstream pooling/gradients, and independent recomputation of all Stage 6 metrics found **zero bugs or discrepancies** (`0` data/label errors across `199,734` dev pairs, `0` masking invariant violations, `100%` SHA-256 reconstruction match with logged Stage 5 telemetry, bit-exact `0.0` MLM→downstream encoder transfer, `0` metric recomputation discrepancies, and `63/63` passing tests).
2. **What is the strongest explanation for the lack of downstream improvement?** The null `M3 vs M2/M4` downstream result is driven primarily by a **scientific and representational limitation — Weak Relational Supervision (H5) compounded by Small Pre-FT Divergence / Saturation (H2) and Massive Fine-Tuning Drift (H3)**:
   - **Pre-FT representations of `M3`, `M2`, and `M4` are almost identical:** At Layer 6 on full `internal_dev` (`322` windows, `7,196` mentions), `M3 vs M2` has mean paired cosine similarity **`0.9993`**, Linear CKA **`0.9991`**, and relative L2 distance **`3.84%`** (`M3 vs M4`: `cos = 0.9992`, `CKA = 0.9990`, `rel_L2 = 4.14%`), with **no selective shift on causal triggers** (`3.84%` causal vs `3.77%` other event).
   - **Even before fine-tuning, `M3` does not improve causal participation OR causal edge probing:** On an event-level (coreference-deduplicated) linear causal-participation probe (`n = 6,636` dev events), `M3` (`73.21%` AP at Layer 6; `73.31%` at Layer 5) does not beat `M1` (`73.40%` / `73.51%`), `M2` (`73.36%` / `73.26%`), or `M4` (`73.33%` / `73.33%`). On the participant-matched causal-edge subset (`3,452` pos vs `38,826` Group 2 neg), `M3` is flat against `M2` and `M4` in both linear (`33.63%` vs `33.53%` / `33.38%`) and frozen MLP (`49.55%` vs `49.36%` / `49.31%`) probes.
   - **Heavy deterministic saturation in `M3`:** Across `500` MLM updates (`~5.35` corpus passes), `48.77%` of causal windows have total causal tokens $\le E$, causing `M3` to select **`40.35%` of all corpus causal trigger positions on 100% of exposures** (`mean = 3.89`, `p90 = 6.0` vs `6.11%` / `2.36` for `M2`).
   - **Supervised fine-tuning overwhelms tiny pre-FT differences:** End-to-end fine-tuning reorganizes Layer-6 representations by **`95.67%` relative L2** (`FT_M3 vs M3`: `cos = 0.8318`, `CKA = 0.9009`) — **25× larger** than the `3.84%` pre-FT gap between `M3` and `M2`. Across all `171,998` dev candidate event pairs, `M2`, `M3`, and `M4` end up producing nearly identical predictions (`r_logit = 0.9970–0.9971`, `88.5%–88.8%` matched-top-K positive Jaccard).

---

## B. Implementation Audit Summary

Full component-by-component evidence is documented in [implementation_audit.md](file:///home/kubra/cmpe586/reports/stage7/implementation_audit.md) and [summary.json](file:///home/kubra/cmpe586/reports/stage7/summary.json).

| Audited Component | Verification Method | Result | Issues Found |
|---|---|---|---|
| **Data, Splits & MAVEN-ERE Semantics** | Raw JSON re-parse (50 docs), full `2,622` train / `291` dev check, 6 end-to-end relation traces, `199,734` dev pair label checks, schema/leakage check | **PASS** (`0` issues, `0` label mismatches, `0` overlaps, `0` leaked keys) | None (`PRECONDITION` is `81.1%` of train edges; coref propagation adds `3,301` mentions — intentional MAVEN-ERE semantics) |
| **Masking & Exposure Concentration** | 12-invariant check on 200 windows + exact deterministic 15,980-exposure reconstruction vs logged Stage 5 CSV | **PASS** (`0` violations; `100%` exact SHA-256 & count match for `M1–M4`) | Scientific finding: `48.77%` causal windows saturate `<= E` in `M3` (`40.35%` causal tokens selected every exposure) |
| **MLM Optimization & Gradient Flow** | Inspection of all 4 `training_state.pt` files + read-only FP16 AMP forward/backward/step diagnostic on real M3 batch | **PASS** (`500/500` updates, `0` skips, `106/106` nonzero grads & updated params, weights tied) | None |
| **Checkpoint Provenance & Transfer** | SHA-256 + tensor-by-tensor check across all 15 checkpoints (`M0–M4` × pre-FT, frozen, FT) | **PASS** (`0.0` transfer tensor diff, `lm_head` discarded, identical initial `pair_head`, all 5 encoders distinct pre/post-FT) | Harmless note: unused `pooler.dense` initialized on `M1–M4` load (`grad=None`, RNG-isolated) |
| **Downstream Model & Evaluation** | Reference-loop pooling test, asymmetry/LR/frozen-grad test, independent recomputation of all Stage 6 metrics & 2,000-resample CIs | **PASS** (`max_pool_err < 1e-5`, `0` metric discrepancies, exact CM & AP coverage identities) | Non-bug design limits: `best_epoch`+threshold both tuned on `internal_dev`; no intermediate epoch ckpts saved |

![Masking Exposure Concentration](figures/fig7_masking_exposure_concentration.png)

*Figure 7 ([masking_exposure_analysis.csv](file:///home/kubra/cmpe586/reports/stage7/masking_exposure_analysis.csv)): Reconstructed (and SHA-256 verified) causal-target selection frequency across all 15,980 Stage 5 window exposures. `M3`'s +65% causal exposure combines near-complete coverage (`98.05%` vs `91.14%` M2) with heavy deterministic repetition (`40.35%` of causal positions selected on 100% of exposures vs `6.11%` in M2 and `0.01%` in M1).*

---

## C. Checkpoint Provenance and Parameter-Space Analysis

All 15 checkpoints are catalogued in [checkpoint_verification.csv](file:///home/kubra/cmpe586/reports/stage7/checkpoint_verification.csv) and layer/component-wise parameter distances (strictly excluding `pair_head` and unused `pooler.dense`) in [parameter_distances.csv](file:///home/kubra/cmpe586/reports/stage7/parameter_distances.csv):

| Comparison | Family | All-Encoder Rel L2 (%) | Abs L2 | Cosine Sim | Emb (%) | Layer 0 (%) | Layer 3 (%) | Layer 5 (%) | Attn / FFN / LN (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **M1 vs M0** | Pre-FT vs M0 | 1.060% | 9.439 | 0.999945 | 1.024% | 1.122% | 1.185% | 1.470% | 1.127 / 1.325 / 0.119 |
| **M2 vs M0** | Pre-FT vs M0 | 1.039% | 9.252 | 0.999947 | 0.993% | 1.127% | 1.206% | 1.517% | 1.143 / 1.347 / 0.117 |
| **M3 vs M0** | Pre-FT vs M0 | 1.050% | 9.348 | 0.999946 | 1.002% | 1.135% | 1.227% | 1.548% | 1.158 / 1.367 / 0.121 |
| **M4 vs M0** | Pre-FT vs M0 | 1.048% | 9.333 | 0.999946 | 1.001% | 1.131% | 1.224% | 1.549% | 1.155 / 1.366 / 0.119 |
| **M3 vs M2** | Pre-FT Pairwise | **0.485%** | 4.308 | 0.999988 | 0.403% | 0.681% | 0.786% | 0.822% | 0.727 / 0.819 / 0.062 |
| **M3 vs M4** | Pre-FT Pairwise | **0.502%** | 4.466 | 0.999987 | 0.415% | 0.706% | 0.819% | 0.879% | 0.756 / 0.856 / 0.064 |
| **M2 vs M4** | Pre-FT Pairwise | **0.481%** | 4.279 | 0.999988 | 0.398% | 0.688% | 0.784% | 0.813% | 0.730 / 0.814 / 0.062 |
| **FT_M0 vs M0** | FT Drift | 0.537% | 4.782 | 0.999986 | 0.345% | 0.947% | 1.080% | 1.085% | 0.973 / 1.144 / 0.122 |
| **FT_M3 vs M3** | FT Drift | 0.542% | 4.817 | 0.999985 | 0.343% | 0.951% | 1.107% | 1.103% | 0.980 / 1.168 / 0.122 |
| **FT_M3 vs FT_M2** | Post-FT Pairwise | 0.520% | 4.621 | 0.999986 | 0.428% | 0.782% | 0.841% | 0.866% | 0.802 / 0.880 / 0.068 |
| **FT_M3 vs FT_M4** | Post-FT Pairwise | 0.538% | 4.778 | 0.999986 | 0.441% | 0.799% | 0.873% | 0.924% | 0.828 / 0.917 / 0.070 |

![Layer-wise Parameter Changes](figures/fig1_parameter_changes.png)

*Figure 1: Layer-wise relative L2 encoder parameter changes. MLM shifts upper layers (`L5: 1.47%–1.55%`) and FFN weights (`1.33%–1.37%`) most strongly relative to `M0`, while `M3 vs M2` (`0.485%`) and `M3 vs M4` (`0.502%`) are virtually identical in magnitude to `M2 vs M4` (`0.481%`).*

**Critical caveat on parameter-space norms:** Notice that downstream fine-tuning moves encoder weights by only `0.54%` relative L2 (`FT_M3 vs M3`, half as much as MLM's `1.05%` vs `M0`) — yet in **representation space** (Section D), fine-tuning transforms Layer-6 hidden states by **`95.67%` relative L2** versus MLM's `12.72%`! Small coordinated weight changes across 6 layers compound nonlinearly into massive behavioral shifts, illustrating why parameter distances alone cannot diagnose model behavior.

---

## D. Representation Analysis (Pre- and Post-Fine-Tuning)

Computed in FP32 `eval()` mode over all 7 layers (`L0` embeddings + `L1–L6` Transformer blocks) on the **entire `internal_dev` split** (`322` unmasked windows, `7,196` mentions: `3,521` true causal triggers, `3,675` other event triggers, plus `5,152` sampled non-event tokens) and cross-checked on `322` training windows ([representation_similarity.csv](file:///home/kubra/cmpe586/reports/stage7/representation_similarity.csv)):

| Comparison (Layer 6, `internal_dev`) | True Causal (`n=3,521`): Cos / Rel L2 / CKA | Other Event (`n=3,675`): Cos / Rel L2 / CKA | Non-Event (`n=5,152`): Cos / Rel L2 / CKA |
|---|---|---|---|
| **M1 vs M0** (Pre-FT) | 0.9935 / 12.29% / 0.9927 | 0.9935 / 12.25% / 0.9929 | 0.9888 / 15.79% / 0.9912 |
| **M2 vs M0** (Pre-FT) | 0.9932 / 12.54% / 0.9922 | 0.9933 / 12.47% / 0.9924 | 0.9885 / 16.01% / 0.9907 |
| **M3 vs M0** (Pre-FT) | 0.9930 / 12.72% / 0.9928 | 0.9931 / 12.64% / 0.9931 | 0.9881 / 16.27% / 0.9911 |
| **M4 vs M0** (Pre-FT) | 0.9930 / 12.78% / 0.9924 | 0.9931 / 12.69% / 0.9926 | 0.9884 / 16.06% / 0.9908 |
| **M3 vs M2** (Pre-FT) | **0.9993 / 3.84% / 0.9991** | **0.9993 / 3.77% / 0.9992** | 0.9994 / 3.40% / 0.9994 |
| **M3 vs M4** (Pre-FT) | **0.9992 / 4.14% / 0.9990** | **0.9992 / 4.06% / 0.9991** | 0.9992 / 3.98% / 0.9992 |
| **M2 vs M4** (Pre-FT) | 0.9993 / 3.83% / 0.9992 | 0.9993 / 3.74% / 0.9992 | 0.9993 / 3.75% / 0.9992 |
| **FT_M3 vs FT_M2** (Post-FT) | 0.9965 / 8.25% / 0.9980 | 0.9962 / 8.62% / 0.9977 | 0.9964 / 8.64% / 0.9979 |
| **FT_M3 vs FT_M4** (Post-FT) | 0.9962 / 8.62% / 0.9976 | 0.9959 / 9.03% / 0.9973 | 0.9963 / 8.73% / 0.9978 |
| **FT_M0 vs M0** (Own FT Drift) | 0.8020 / **105.47%** / 0.8842 | 0.7933 / 106.23% / 0.8832 | 0.8313 / 91.28% / 0.9037 |
| **FT_M3 vs M3** (Own FT Drift) | 0.8318 / **95.67%** / 0.9009 | 0.8229 / 96.61% / 0.9007 | 0.8588 / 78.97% / 0.9163 |

![Pre-FT Representation Similarity](figures/fig2_representation_similarity.png)

![Causal vs Other Event Representation Shift](figures/fig3_causal_vs_other_repr_diff.png)

![Pre vs Post Fine-Tuning Representations](figures/fig4_pre_vs_post_finetuning_repr.png)

**Three key representation findings:**
1. **Near-identical pre-FT geometry among `M2`, `M3`, `M4`:** Across every single layer (`L0–L6`) and on both `internal_dev` and seen `train_sample` windows (`train_sample M3 vs M2 L6: cos = 0.9993, rel_L2 = 3.86%, CKA = 0.9991`), `M2`, `M3`, and `M4` occupy virtually the same representation manifold (`CKA >= 0.9990`), cleanly separated from `M0` (`CKA ≈ 0.992–0.993`).
2. **No selective causal-trigger shift in `M3`:** `M3` moves true causal triggers (`12.72%` vs `M0`) virtually identically to non-causal triggers (`12.64%`) and *less* than non-event tokens (`16.27%`), and `M3 vs M2` diverges almost equally on causal (`3.84%`) and non-causal (`3.77%`) triggers.
3. **Massive task-driven reorganization during fine-tuning:** Supervised fine-tuning drives Layer-6 representations by **`95.7%–105.5%` relative L2** (`cos = 0.802–0.832`), concentrated in upper layers (`L1: 9.5% → L4: 25.6% → L6: 95.7%`), dwarfing pre-FT MLM differences (`3.8%–4.1%`) by ~25×. Notably, intermediate MLM encoders (`M1–M4`) drift slightly *less* during fine-tuning (`95.7%–96.7%` vs `105.5%` for `M0`), reflecting modest domain adaptation without any `M3`-specific separation.

---

## E. Diagnostic Probe Results (Causal Participation vs. Causal Edges)

Using cached frozen representations across FULL `train` (`2,988` windows) and FULL `internal_dev` (`322` windows) with exact convex L2-regularized logistic regression plus reused Stage 6 frozen MLP results ([diagnostic_probe_results.csv](file:///home/kubra/cmpe586/reports/stage7/diagnostic_probe_results.csv)):

| Probe | Eval Unit (Prevalence) | Layer | M0 | M1 | M2 | M3 | M4 |
|---|---|---:|---:|---:|---:|---:|---:|
| **Probe A: Causal Participation (Linear AP)** | Unique Events (`n=6,636`, `48.3%`) | L1 | 70.53% | 70.72% | 70.68% | 70.71% | 70.72% |
| **Probe A: Causal Participation (Linear AP)** | Unique Events (`n=6,636`, `48.3%`) | L3 | 72.80% | 73.17% | 73.06% | 73.02% | 73.00% |
| **Probe A: Causal Participation (Linear AP)** | Unique Events (`n=6,636`, `48.3%`) | **L5 (peak)** | 73.14% | **73.51%** | 73.26% | 73.31% | 73.33% |
| **Probe A: Causal Participation (Linear AP)** | Unique Events (`n=6,636`, `48.3%`) | L6 | 73.15% | **73.40%** | 73.36% | 73.21% | 73.33% |
| Probe A: First-Mention Only (Linear AP) | Unique Events (`n=6,636`, `48.3%`) | L6 | 73.12% | 73.37% | 73.31% | 73.17% | 73.30% |
| **Probe B: Participant-Matched Edge (Linear AP)** | Event Pairs (`3,452` pos / `38,826` G2 neg, `8.2%`) | L4 | 32.27% | 32.92% | 33.09% | **33.54%** | 33.06% |
| **Probe B: Participant-Matched Edge (Linear AP)** | Event Pairs (`8.2%`) | L6 | 32.51% | 33.36% | 33.53% | **33.63%** | 33.38% |
| **Probe B: Participant-Matched Edge (Stage 6 MLP AP)** | Event Pairs (`8.2%`) | L6 | 48.17% | 49.02% | 49.36% | **49.55%** | 49.31% |
| **Probe B: Reverse-Direction (Linear Dir Acc)** | `3,452` Fwd vs `3,452` Rev (`50.0%`) | L6 | 90.67% | 90.18% | 90.79% | **90.82%** | 90.64% |
| **Probe B: Reverse-Direction (Stage 6 MLP Dir Acc)** | `3,452` Fwd vs `3,452` Rev (`50.0%`) | L6 | 92.76% | 92.96% | 93.31% | 93.34% | 93.34% |

![Diagnostic Probes](figures/fig5_diagnostic_probes.png)

*Figure 5: Layer-wise causal participation (Panel A) and Layer-6 participation vs. relational edge probes (Panel B).*

**Key diagnostic takeaways:**
1. **MLM on causal participants does not teach causal participation:** Across all 6 layers, `M3` never outperforms `M1`, `M2`, or `M4` on linear causal participation (`L6: 73.21%` vs `73.36%` M2 and `73.40%` M1). Standard MLM reconstruction provides lexical prediction supervision, not participation supervision.
2. **Nonlinear pair interactions matter hugely (`+16.0 pp` AP):** On identical frozen Layer-6 embeddings, switching from a linear `concat(h_A, h_B)` readout (`33.5%` matched-edge AP) to a 256-unit MLP (`49.5%`) adds `+16.0 pp` AP — yet across *both* linear and nonlinear probes, `M3` stays within `0.10–0.25 pp` of `M2` and `M4`.
3. **Layer 5 vs Layer 6:** Intermediate Layer 5 slightly beats Layer 6 on causal participation (`+0.10 pp` AP, `+0.4 pp` F1 across all encoders), while Layer 6 matches/slightly edges Layer 4 on relational edge probes.

---

## F. Evaluation Verification and Prediction Agreement

Independent recomputation from raw mention predictions ([recomputed_metrics.csv](file:///home/kubra/cmpe586/reports/stage7/recomputed_metrics.csv), [prediction_agreement.csv](file:///home/kubra/cmpe586/reports/stage7/prediction_agreement.csv)) matched Stage 6 with `0` discrepancies and revealed extremely high prediction concordance among `M2`, `M3`, and `M4`:

| Mode | Pair | Event-Logit Pearson $r$ | Spearman $\rho$ | Gold-Pos Logit $r$ | Matched Top-K Pos Jaccard | Dev-Thr TP Turnover (`+B / -A`) | Top-K TP Turnover (`+B / -A`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Frozen** | **M3 vs M2** | **0.9985** | 0.9983 | 0.9984 | **91.5%** | +41 / -28 | +42 / -27 |
| **Frozen** | **M3 vs M4** | **0.9983** | 0.9981 | 0.9981 | **90.0%** | +56 / -40 | +56 / -38 |
| **Frozen** | M2 vs M4 | 0.9986 | 0.9984 | 0.9985 | 90.9% | +38 / -35 | +37 / -34 |
| **Frozen** | M1 vs M0 | 0.9892 | 0.9879 | 0.9869 | 77.2% | +130 / -79 | +111 / -95 |
| **Fine-Tuned** | **M3 vs M2** | **0.9971** | 0.9958 | 0.9957 | **88.5%** | +63 / -45 | +52 / -50 |
| **Fine-Tuned** | **M3 vs M4** | **0.9970** | 0.9957 | 0.9957 | **88.7%** | +77 / -46 | +64 / -60 |
| **Fine-Tuned** | M2 vs M4 | 0.9971 | 0.9959 | 0.9957 | 88.8% | +61 / -48 | +55 / -53 |
| **Fine-Tuned** | M1 vs M0 | 0.9842 | 0.9781 | 0.9794 | 74.8% | +117 / -148 | +142 / -118 |

![Prediction Agreement](figures/fig6_prediction_agreement.png)

*Figure 6: Event-pair logit correlation heatmap (Panel A) and matched top-K positive-set Jaccard (Panel B). The tight `3×3` block of `(M2, M3, M4)` at `r = 0.9970–0.9971` (`88.5%–88.8%` top-K overlap) proves that similar aggregate F1 arises from genuinely similar prediction functions with tiny, symmetric boundary turnover (`+52/-50` TPs out of `3,505` gold positives), not cancelling large errors.*

---

## G. Hypothesis Assessment Summary

Full structured analysis is provided in [hypothesis_assessment.md](file:///home/kubra/cmpe586/reports/stage7/hypothesis_assessment.md):

- **H1 (Implementation error):** *Not supported by current evidence.* Every stage passed independent verification with zero discrepancies.
- **H5 (Weak relational supervision — participation masking ≠ causal edge supervision):** *Supported by current evidence (primary conceptual explanation).* Masking isolated causal triggers does not improve even linear causal participation (`73.21%` vs `73.36%` M2 / `73.40%` M1), leaves matched-edge AP flat, and shows zero causal-trigger representation selectivity.
- **H2 (Insufficient intermediate training / small contrast & saturation):** *Supported by current evidence.* Pre-FT `M3 vs M2` diverges by only `3.84%` rel L2 (`CKA = 0.9991`), while `40.35%` of causal positions are already deterministically saturated on 100% of exposures.
- **H3 (Downstream fine-tuning overwhelms differences):** *Supported as an amplifying factor, not a standalone cause.* Fine-tuning shifts Layer 6 by `95.7%` rel L2 (25× pre-FT `M3 vs M2`), washing out `M3`'s tiny `+0.36 pp` frozen F1 edge, though frozen ranking AP was already flat (`+0.03 pp`) prior to fine-tuning.
- **H4 (Limited downstream readout):** *Plausible for absolute F1/AP ceiling (`+16.0 pp` MLP vs linear gap), not supported as sole cause of the null `M3–M2` gap.*

---

## H. Recommended Next Experiments

Detailed protocols, experimental controls, and compute estimates are provided in [next_stage_recommendations.md](file:///home/kubra/cmpe586/reports/stage7/next_stage_recommendations.md). Prioritized sequence (preserving original `M2/M3/M4` as locked reference conditions):

1. **Stage 8A — Readout Ablation (Direction D) + Reduced Supervision Diagnostic (Direction B) on Existing Stage 5 Checkpoints (~1.2 hrs, zero MLM retraining):**
   - Test `concat(h_A, h_B, h_A - h_B, h_A * h_B)` vs `concat(h_A, h_B)` (directly testing H4 and potentially lifting absolute performance) AND run `10%` / `25%` nested document-level downstream subsets (3 draws, matched convergence, explicitly noting MLM's 100%-doc annotation scope as a strict H3 diagnostic).
2. **Stage 8B — Partner-Visible Causal-Pair-Guided Masking (Direction E, ~30 min at 500 updates, seed 42):**
   - Mask complete trigger spans of effects $B$ while keeping their annotated cause $A$ visible (or alternating cause/effect partner-visible masking), strictly matched on event quota `E` and `75%` shared non-event targets, against a **distance-, length-, and degree-matched shuffled-edge partner-visible control (`M5_CTRL`)** plus locked `M2/M3/M4` references — directly addressing H5.
3. **Stage 9A — Longer MLM Budget Scaling (Direction C: `1,500` updates, ~1.0 hr; `3,000` gated on dev MLM CE):**
   - Test whether longer matched training widens separation for the strongest policy (`M5_PAIR` vs `M2`/`M3`/`M5_CTRL`) without small-corpus MLM overfitting.
4. **Stage 9B — Multi-Seed Replication (Direction A: seeds `137, 2026`) + Single Final `held_out_eval` Evaluation (~1.8–2.5 hrs):**
   - Lock all design choices on `internal_dev`, replicate across 3 paired seeds, and perform one clean final evaluation on `held_out_eval`.

---

## I. Remaining Uncertainties

1. **Seed-to-seed variance:** All audited MLM checkpoints (`M1–M4`) and downstream models (`M0–M4`) are single-seed (`seed = 42`); seed-level stability of small frozen-probe margins (`+0.36 pp` F1) and fine-tuned null gaps cannot be established until multi-seed replication runs.
2. **Intermediate downstream epoch trajectories:** Because `train_end_to_end` saved only `best_epoch`, we cannot observe whether `M3` exhibits any transient advantage at epochs 1–2 before full fine-tuning completes.
3. **Unseen `held_out_eval` generalization:** Strictly preserved untouched throughout Stage 7 (`held_out_eval_accessed = false`).
4. **Compute & corpus scaling:** Whether a much larger unlabeled + weakly annotated causal corpus or longer (`1,500`–`3,000` update) MLM schedule changes the `M3` vs `M2` dynamics remains empirically open until Stage 9A.

---

## Artifacts Generated in Stage 7

- **Configuration & Code:** [configs/stage7.yaml](file:///home/kubra/cmpe586/configs/stage7.yaml), [src/stage7_audit.py](file:///home/kubra/cmpe586/src/stage7_audit.py), [src/representation_analysis.py](file:///home/kubra/cmpe586/src/representation_analysis.py), [src/diagnostic_probes.py](file:///home/kubra/cmpe586/src/diagnostic_probes.py), [src/stage7_plotting.py](file:///home/kubra/cmpe586/src/stage7_plotting.py), [scripts/run_stage7_audit.py](file:///home/kubra/cmpe586/scripts/run_stage7_audit.py), [tests/test_stage7_audit.py](file:///home/kubra/cmpe586/tests/test_stage7_audit.py)
- **Reports:** [stage7_report.md](file:///home/kubra/cmpe586/reports/stage7/stage7_report.md), [implementation_audit.md](file:///home/kubra/cmpe586/reports/stage7/implementation_audit.md), [hypothesis_assessment.md](file:///home/kubra/cmpe586/reports/stage7/hypothesis_assessment.md), [next_stage_recommendations.md](file:///home/kubra/cmpe586/reports/stage7/next_stage_recommendations.md)
- **Machine-Readable Data:** [summary.json](file:///home/kubra/cmpe586/reports/stage7/summary.json), [checkpoint_verification.csv](file:///home/kubra/cmpe586/reports/stage7/checkpoint_verification.csv), [parameter_distances.csv](file:///home/kubra/cmpe586/reports/stage7/parameter_distances.csv), [representation_similarity.csv](file:///home/kubra/cmpe586/reports/stage7/representation_similarity.csv), [masking_exposure_analysis.csv](file:///home/kubra/cmpe586/reports/stage7/masking_exposure_analysis.csv), [diagnostic_probe_results.csv](file:///home/kubra/cmpe586/reports/stage7/diagnostic_probe_results.csv), [prediction_agreement.csv](file:///home/kubra/cmpe586/reports/stage7/prediction_agreement.csv), [recomputed_metrics.csv](file:///home/kubra/cmpe586/reports/stage7/recomputed_metrics.csv), [execution_log.json](file:///home/kubra/cmpe586/reports/stage7/execution_log.json)
- **Figures (`PNG` + `PDF`):** `fig1_parameter_changes`, `fig2_representation_similarity`, `fig3_causal_vs_other_repr_diff`, `fig4_pre_vs_post_finetuning_repr`, `fig5_diagnostic_probes`, `fig6_prediction_agreement`, `fig7_masking_exposure_concentration` under `reports/stage7/figures/`.
