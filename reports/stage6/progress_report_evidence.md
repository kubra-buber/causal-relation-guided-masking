# Course Progress Report Evidence Package (Stages 1–6)

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Source Workspace:** `/home/kubra/cmpe586`  
**Purpose:** Verified factual source document for drafting the maximum two-page course project progress report. Every numerical claim below is tied to its exact generated artifact on disk.

---

## 1. Central Research Question and Experimental Conditions

**Research Question:** Does causal-relation-guided masking (`M3`) improve downstream directional event causality identification on **MAVEN-ERE v1.0** beyond generic event-aware masking (`M2`) and a shuffled causal-participant control (`M4`) under the exact same training data and masking budget?

- **M0:** Original pretrained `distilroberta-base` (no intermediate MLM).
- **M1:** Standard random-token intermediate MLM (`15%` rate).
- **M2:** Generic event-trigger intermediate MLM (`15%` rate, `25%` shared event-target cap).
- **M3:** Causal-participant-guided intermediate MLM (`15%` rate, `25%` shared event-target cap, prioritizing true causal-participant triggers).
- **M4:** Shuffled causal-participant intermediate MLM (same algorithm & `25%` cap as `M3`, using document-level event-level shuffled causal labels preserving per-document causal counts & coreference).

Primary comparisons: **`M3 vs. M2`** (causal guidance vs. generic event awareness) and **`M3 vs. M4`** (true vs. shuffled causal participation). Secondary comparisons: **`M2 vs. M1`** and **`M1 vs. M0`**.

---

## 2. Concise Answers to the Instructor's Five Progress-Report Questions

### Q1. What did you complete or learn?
- Completed **Stages 1–6** end-to-end on the local RTX 3060 Laptop GPU (6 GB VRAM): (1) MAVEN-ERE v1.0 acquisition, leakage-safe splitting, subword alignment, and feasibility audit; (2) exact-DP controlled masking policies (`M1–M4`) and PyTorch collator; (3) leakage-safe directional event-causality dataset, event-level evaluation, and non-neural baselines; (4) GPU profiling, minimal neural classifier, and `M0` baselines; (5) four matched-budget 500-update intermediate MLM runs (`M1–M4`, `seed = 42`); and (6) controlled single-seed (`seed = 42`) downstream comparison of all five encoders (`M0–M4`) in both frozen-probe and end-to-end fine-tuning modes on `internal_dev`, keeping `held_out_eval` strictly locked.
- **Key empirical lesson:** Under the controlled 500-update intermediate MLM budget on `2,622` documents, `M3` shows a small F1 edge in frozen-encoder probing (`33.78%` vs. `33.42%` `M2` / `33.32%` `M4`, though with flat AP `26.25%–26.29%`), but **does not outperform `M2`, `M4`, or `M1` after end-to-end fine-tuning** (`M3 = 36.42%` F1 / `28.79%` AP vs. `M4 = 36.44%` / `28.99%`, `M1 = 36.46%` / `28.88%`, `M2 = 36.35%` / `28.65%`).

### Q2. What evidence do you have?
- **Verified code & tests:** `57 / 57` automated unit and real-data integration tests pass (`67.02 s`, `tests/test_*.py`), including cryptographic parity checks for masking budgets, data exposure order, initial MLP weights (`sha256 = 37212d0ecb876250`), and checkpoint transfer (`max |Δhidden| = 0.00e+00`).
- **Frozen dataset & imbalance audit (`reports/stage1/summary.json`, `reports/stage3/summary.json`):** `2,622` train / `291` `internal_dev` / `710` `held_out_eval` documents; `2,988` non-overlapping `L = 512` train windows (`861,601` eligible subwords, `98.31%` train / `98.49%` dev gold causal coverage); `1,916,910` ordered train mention pairs with `47,129` positives (`2.46%` prevalence, `39.67:1` neg:pos ratio).
- **Exact training-time masking parity (`reports/stage5/compute_parity.csv`, `reports/stage5/training_masking_audit.csv`):** All four 500-update runs (`M1–M4`) processed identically `15,980` window exposures (`5.35` passes), `4,653,174` non-pad tokens, and `694,507` MLM targets (`0` AMP skips, `0` violations). `M2–M4` shared exact `172,633` event targets (`24.86%`) and identical non-event target positions (`521,874`, `75.14%`), while true causal-target shares cleanly separated (`M1 = 4.16%`, `M2 = 12.29%`, `M3 = 20.24%`, `M4 = 12.21%`, with `M4` shuffled-designated `20.19%`).
- **Complete single-seed downstream comparison (`reports/stage6/baseline_comparison.csv`, `reports/stage6/bootstrap_intervals.csv`):** All five neural encoders beat the Stage 3 positional logistic regression baseline (`16.21%` F1, `8.07%` AP) by `+20 pp` F1 (`2.25×`) and `+20.6 pp` AP (`3.55×`), while fine-tuned `M1–M4` cluster tightly (`36.35%–36.46%` F1, `28.65%–28.99%` AP), with all fine-tuned F1 paired bootstrap CIs (`2,000` doc resamples) crossing zero (`M3 − M2 = +0.07 pp [-0.40, +0.53]`; `M3 − M4 = -0.02 pp [-0.47, +0.46]`).
- **Diagnostic error analysis (`reports/stage6/participant_group_fpr.csv`, `reports/stage6/directional_diagnostics.csv`, `reports/stage6/error_analysis.json`):** Normalizing FPs by eligible negative counts across disjoint causal-participant groups (`Group 0 = 52,530`, `Group 1 = 77,190`, `Group 2 = 38,826`) shows every model has a `2.1×–2.5×` higher FPR when both endpoints are causal participants (`M0: 1.13% → 2.62%`; `M3: 1.53% → 3.19%`), proves `M3` does **not** disproportionately inflate causal-hub FPR relative to `M2` (`3.15%`) or `M4` (`3.13%`), and shows participant-matched edge AP (`53.20%–53.41%`) and directional ranking (`94.38%–94.67%`) are virtually identical across fine-tuned `M0–M4`, while `68.6%–70.2%` of all FNs remain cross-sentence relations.

### Q3. What changed from the original plan, and why?
1. **Shared `25%` event-target cap replacing the original uncapped `50%` causal allocation (`reports/stage1/masking_feasibility.csv`, `reports/stage2/stage2_report.md`):** Stage 1 showed causal triggers cover only `4.19%` of subwords (`49.5%` of event triggers), making a `50%` causal cap infeasible on most windows and causing uncapped event filling to collapse `M2` and `M3` into nearly identical masks. Adding a shared `25%` event-target cap with exact-DP complete-span selection restored exact `24.86%` event parity across `M2–M4` while yielding an `+8 pp` true-causal contrast (`20.24%` vs `12.29%` / `12.21%`).
2. **Non-overlapping `512`-token windows (`reports/stage1/window_coverage.csv`):** Adopted `L = 512` over `L = 256` because `L = 512` raised gold causal-relation coverage from `85.50%` to `98.31%` (train) / `98.49%` (dev) and fit comfortably in 6 GB VRAM (`<= 4.17 GB` MLM, `<= 2.63 GB` downstream).
3. **Differential downstream head LR (`lr_head = 1e-3`, `lr_encoder = 2e-5`) and `pos_weight = 10.0` (`reports/stage4/stage4_report.md`):** Stage 4 diagnostics showed `lr_head = 1e-4` under-trained the fresh MLP head (`29.28%` F1 vs. `33.07%` frozen `M0`); raising `lr_head` to `1e-3` lifted Fine-Tuned `M0` to `36.13%` F1 (`+6.85 pp`), and `pos_weight = 10.0` outperformed `5.0` and `39.67` on `internal_dev`.
4. **Two methodological safeguards (`reports/stage5/stage5_report.md`, `reports/stage6/fairness_audit.json`):** Lowered shared FP16 `GradScaler(init_scale = 1024.0)` to eliminate 2–3 initial 50k-vocab MLM overflow skips (`0` skips across all runs), and preserved RNG state across `AutoModel.from_pretrained` so missing `pooler.dense` weights in MLM checkpoints could not shift `pair_head` initialization relative to `M0`.

### Q4. What will you do next?
- Execute **Stage 7 (Multi-Seed Verification & Final Held-Out Evaluation)** under the exact locked protocol: run seeds `137` and `2026` for intermediate MLM (`M1–M4`, `~32.8 min`) and downstream probing/fine-tuning (`M0–M4`, `~73 min`; total remaining compute `~1.8 hours` on the local laptop), compute 3-seed mean ± std on `internal_dev`, lock dev-selected checkpoints/thresholds, and perform **one final un-tuned evaluation on `held_out_eval`** (`710` docs).
- If the 3-seed study confirms the null end-to-end result (`M3 ≈ M2 ≈ M4`), optionally run a secondary post-confirmation diagnostic in a **low-data fine-tuning regime** (`10%–25%` labeled docs) or **paired-span relational masking** to isolate why token-level causal masking did not transfer past full supervised fine-tuning.

### Q5. What risk or blocker remains?
- **No engineering or compute blocker remains** (full remaining 3-seed campaign takes `~1.8 hours` on the local RTX 3060 with `>1.6 GB` VRAM margin).
- **Scientific & statistical risks:** (1) Current downstream results are single-seed (`seed = 42`) on `internal_dev` (where models and thresholds were selected), so seed variance and independent `held_out_eval` generalization remain unmeasured until Stage 7; (2) `500` MLM updates on `2,622` documents may provide too weak a contrastive signal to survive 8 epochs of supervised fine-tuning over `1.92M` mention pairs/epoch — meaning a rigorously controlled null result is a strong and scientifically valid final outcome.

---

## 3. Compact Report-Ready Summary Table (`internal_dev`, Seed 42)

| Condition | Training Event / True Causal Target Share | Common Dev MLM CE / Acc (`500` upd) | Frozen E2E F1 / AP (`thr=0.65`) | **Fine-Tuned E2E F1 / AP (`dev thr`)** | Group 2 (Both-Causal) FPR / Part.-Matched AP | Dir. Rank Rate |
|---|---:|---:|---:|---:|---:|---:|
| LogReg (Stage 3) | — | — | — | 16.21% / 8.07% (`0.75`) | — | — |
| **M0** (Pretrained) | — | 2.0466 / 57.77% | 33.07% / 25.70% | **36.13% / 28.68%** (`0.80`) | 2.62% / 53.02% | 94.38% |
| **M1** (Random MLM) | 8.41% / 4.16% | 1.5228 / 67.31% | 33.38% / 25.96% | **36.46% / 28.88%** (`0.80`) | 2.59% / 52.53% | 94.64% |
| **M2** (Event MLM) | 24.86% / 12.29% | 1.5466 / 66.88% | 33.42% / 26.25% | **36.35% / 28.65%** (`0.75`) | 3.15% / 53.20% | 94.67% |
| **M3** (Causal MLM) | 24.86% / 20.24% | 1.5495 / 66.93% | **33.78%** / **26.29%** | **36.42% / 28.79%** (`0.75`) | 3.19% / 53.25% | 94.61% |
| **M4** (Shuffled MLM) | 24.86% / 12.21% *(20.19% shuf)* | 1.5485 / 66.68% | 33.32% / 26.28% | **36.44% / 28.99%** (`0.75`) | 3.13% / **53.41%** | 94.47% |

*Paired fine-tuned effect sizes (`internal_dev`, `2,000` doc bootstrap resamples):* `M3 − M2 = +0.07 pp` F1 (`[-0.40, +0.53]`), `+0.14 pp` AP (`[-0.20, +0.49]`); `M3 − M4 = -0.02 pp` F1 (`[-0.47, +0.46]`), `-0.20 pp` AP (`[-0.54, +0.11]`).

---

## 4. Recommendations for the Maximum Two-Page Progress Report

- **One Primary Table:** Use the Compact Summary Table in Section 3 above (combines masking intervention parity, intrinsic MLM validation, frozen & fine-tuned downstream F1/AP, and participant-matched diagnostics in 6 rows).
- **Two Highest-Information Figures (choose 1 or 2 to stay within 2 pages):**
  1. [reports/stage6/figures/fig3_paired_effect_sizes.pdf](file:///home/kubra/cmpe586/reports/stage6/figures/fig3_paired_effect_sizes.pdf) — directly shows `M3 − M2`, `M3 − M4`, `M2 − M1`, `M1 − M0`, and `M4 − M2` in both Fine-Tuned and Frozen modes with 95% bootstrap intervals in a single visual.
  2. [reports/stage5/figures/fig5_training_masking_distributions.pdf](file:///home/kubra/cmpe586/reports/stage5/figures/fig5_training_masking_distributions.pdf) (proving the exact `24.86%` shared event quota and `20.24%` vs `12.29%/12.21%` causal separation during training) **OR** [reports/stage6/figures/fig7_participant_group_fpr.pdf](file:///home/kubra/cmpe586/reports/stage6/figures/fig7_participant_group_fpr.pdf) (proving the `2.1×–2.5×` participant-group FPR gradient and flat participant-matched edge AP).
- **Concise Algorithm Box (optional 4-line summary):** Exact-DP shared event quota `E <= round_half_up(0.25 * B)` over complete trigger spans (`M2`: uniform over all subsets of size `E`; `M3/M4`: maximize true/shuffled causal tokens subject to exact size `E`), followed by identical shared random non-event fill (`B - E`) and RoBERTa 80/10/10 corruption.
- **Essential Limitations to Disclose Explicitly:** Single seed (`seed = 42`), `internal_dev`-only selection/reporting (`held_out_eval` locked for Stage 7), exploratory (non-confirmatory) bootstrap intervals, modest intermediate corpus (`2,622` docs / `500` updates), and minimal `[h_A; h_B]` classifier architecture.

---

## 5. Exact Source Artifact Index for Every Numerical Claim

| Claim Group | Exact Source Artifact |
|---|---|
| Splits (`2,622 / 291 / 710`), subwords (`861,601`), coverage (`98.31%` vs `85.50%`), trigger density (`8.47%` / `4.19%`) | [reports/stage1/summary.json](file:///home/kubra/cmpe586/reports/stage1/summary.json), [reports/stage1/window_coverage.csv](file:///home/kubra/cmpe586/reports/stage1/window_coverage.csv) |
| Offline masking audit (`44,820` realizations, `0` violations, `25%` cap sensitivity) | [reports/stage2/summary.json](file:///home/kubra/cmpe586/reports/stage2/summary.json) |
| Downstream pair counts (`1,916,910` train / `199,734` dev; `2.46%` pos; `39.67:1`), `98.49%` dev ceiling, LogReg (`16.21%` F1 / `8.07%` AP) | [reports/stage3/summary.json](file:///home/kubra/cmpe586/reports/stage3/summary.json), [reports/stage3/baseline_results.csv](file:///home/kubra/cmpe586/reports/stage3/baseline_results.csv) |
| Stage 4 GPU profiling, `pos_weight = 10.0` screening, `lr_head = 1e-3` diagnostic, M0 baseline (`33.07%` / `36.13%` F1) | [reports/stage4/summary.json](file:///home/kubra/cmpe586/reports/stage4/summary.json), [reports/stage4/stage4_report.md](file:///home/kubra/cmpe586/reports/stage4/stage4_report.md) |
| Stage 5 MLM parity (`15,980` windows, `694,507` targets, `172,633` event targets, `0` skips/violations), common MLM validation (`CE 2.0466 → 1.5228–1.5495`), transfer `0.00e+00` | [reports/stage5/compute_parity.csv](file:///home/kubra/cmpe586/reports/stage5/compute_parity.csv), [reports/stage5/training_masking_audit.csv](file:///home/kubra/cmpe586/reports/stage5/training_masking_audit.csv), [reports/stage5/mlm_validation_results.csv](file:///home/kubra/cmpe586/reports/stage5/mlm_validation_results.csv), [reports/stage5/checkpoint_manifest.json](file:///home/kubra/cmpe586/reports/stage5/checkpoint_manifest.json) |
| Stage 6 M0–M4 frozen & fine-tuned F1/AP, paired differences, `2,000`-resample bootstrap CIs | [reports/stage6/baseline_comparison.csv](file:///home/kubra/cmpe586/reports/stage6/baseline_comparison.csv), [reports/stage6/paired_effect_sizes.csv](file:///home/kubra/cmpe586/reports/stage6/paired_effect_sizes.csv), [reports/stage6/bootstrap_intervals.csv](file:///home/kubra/cmpe586/reports/stage6/bootstrap_intervals.csv) |
| Stage 6 normalized participant-group FPR, participant-matched AP/AUROC, directional ranking (`94.38–94.67%`), overlapping FN shares (`68.6–70.2%`), qualitative examples, fairness audit | [reports/stage6/participant_group_fpr.csv](file:///home/kubra/cmpe586/reports/stage6/participant_group_fpr.csv), [reports/stage6/directional_diagnostics.csv](file:///home/kubra/cmpe586/reports/stage6/directional_diagnostics.csv), [reports/stage6/error_analysis.json](file:///home/kubra/cmpe586/reports/stage6/error_analysis.json), [reports/stage6/fairness_audit.json](file:///home/kubra/cmpe586/reports/stage6/fairness_audit.json) |
