# Stage 10 Experimental Protocol — Locked Held-Out Evaluation

**Status:** Pre-registered and frozen **before** any access to `held_out_eval`.  
**Source of truth:** `reports/stage9b/final_evaluation_protocol.md`, `reports/stage9b/checkpoint_manifest.json`, and `reports/stage9b/downstream_results.csv`.

---

## 1. Research Question

> Does causal-relation-guided masking improve downstream event causality identification beyond generic event-aware masking under matched training data and masking budgets?

---

## 2. Locked Evaluation Matrix

All seven intermediate pre-training conditions and all three training seeds are evaluated without filtering, pruning, or re-selection:

- **Conditions (7):**
  - `M0`: Original pretrained `distilroberta-base` encoder (no intermediate MLM)
  - `M1`: Random-token MLM (500 updates, 15% masking)
  - `M2`: Generic event-trigger masking (500 updates, 15% masking, 25% shared event budget)
  - `M3`: Causal-participant-guided masking (500 updates, 15% masking, 25% shared event budget)
  - `M4`: Shuffled causal-participant control (500 updates, 15% masking, 25% shared event budget)
  - `M5`: Actual causal-pair-guided independent-set masking (500 updates, 15% masking, 25% shared event budget)
  - `M6`: Matched shuffled-edge control (500 updates, 15% masking, 25% shared event budget)
- **Training seeds (3):** `42`, `137`, `2026`.
- **Downstream readout architectures (2):**
  - **Primary:** `relational_h128` — `concat(h_A, h_B, h_A - h_B, h_A * h_B)` $\to$ `Linear(3072, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1)`
  - **Historical reference:** `concat_h256` — `concat(h_A, h_B)` $\to$ `Linear(1536, 256) -> GELU -> Dropout(0.1) -> Linear(256, 1)`
- **Training modes (2):** `finetuned` (primary) and `frozen` (secondary robustness / probe readout).
- **Total locked downstream checkpoints:** $7 \times 3 \times 2 \times 2 = 84$.
- **Primary evaluation setting:** End-to-end fine-tuned `relational_h128`, evaluated by **end-to-end event-level positive-class F1** (primary endpoint) and **end-to-end Average Precision (AP)** (key complementary ranking metric).

---

## 3. Pre-Access Discrepancy Audit and Resolution

Two technical details were audited and resolved **prior** to accessing `held_out_eval`:

1. **Exact floating-point thresholds vs. 2-decimal display formatting:**  
   In `reports/stage9b/final_evaluation_protocol.md`, development-selected thresholds were formatted to two decimal places for table readability (e.g., `0.72` instead of `0.722233`). Verification across all 84 checkpoints confirms **0 mismatches** (exact float equality to `< 1e-9`) between `checkpoints/.../model_config.json["extra_metadata"]["best_threshold"]` and `reports/stage9b/downstream_results.csv["threshold"]`. Stage 10 applies the exact unrounded development threshold from `model_config.json` / `reports/stage9b/downstream_results.csv` for each checkpoint without any recalibration.
2. **In-memory encoder path remapping for Stage 9B remote-trained checkpoints:**  
   The 56 downstream checkpoints trained on the lab workstation (`seeds 137, 2026`) recorded `encoder_checkpoint` paths under `/dev/shm/cmpe586_kubra/checkpoints/stage9b/mlm/<cond>/seed<seed>` inside `model_config.json`. To preserve every saved checkpoint file and SHA-256 hash untouched on disk, Stage 10 remaps the `/dev/shm/cmpe586_kubra/` prefix in memory to `/home/kubra/cmpe586/` when loading `model_config.json`, and verifies that every reloaded MLM encoder's state SHA-256 matches `reports/stage9b/checkpoint_manifest.json` (`encoder_state_sha256`).

---

## 4. Candidate Construction, Aggregation, and Metrics

- **Split:** `held_out_eval` (`710` documents, `813` non-overlapping 512-token windows, `492,394` ordered mention pairs, `9,698` gold directed causal event pairs). Split disjointness against `train` (`2,622` docs) and `internal_dev` (`291` docs) and exact SHA-256 hashes against `data/processed/downstream/manifest.json` are verified prior to inference.
- **Event-level aggregation:** Arithmetic mean of mention-pair logits (`mean_logit`, sorted before `math.fsum` for order invariance) followed by sigmoid probability, evaluated over unique directed document-level event pairs `(doc_id, src_event_id, tgt_event_id)`.
- **Unreachable gold relations:** All gold directed causal event pairs whose mentions never co-occur in any 512-token window remain in the end-to-end denominator and are permanently counted as false negatives (both for end-to-end F1 and for end-to-end AP recall ceiling).
- **Candidate-restricted metrics:** Computed strictly on reachable ordered event pairs to separate classifier performance from window-coverage limits, always reported distinctly from end-to-end metrics.
- **Reported metrics:**
  - Primary: End-to-end positive-class F1.
  - Secondary: End-to-end precision, recall, AP, F1 at fixed threshold `0.50`; candidate-restricted F1 and AP; participant-matched edge AP/F1/AUROC; directional ranking accuracy and reverse-direction FPR.
- **Inference preservation:** All 84 checkpoints save complete event-level predictions (`doc_id`, `src_event_id`, `tgt_event_id`, `aggregated_logit`, `probability`, `num_mention_pairs`, `gold_label`, `pred_dev_thr`, `pred_thr05`) to `reports/stage10/predictions/` so all statistics and error analyses run without repeating model inference.

---

## 5. Planned Statistical Comparisons and Multiplicity Control

Using the exact existing paired document-level bootstrap (`2,000` resamples, `seed=42`, 95% percentile CI, two-sided bootstrap p-value, identical resampled document indices across all compared models and seeds):

- **Primary masking-specific comparison family (4 contrasts):**
  1. `M3 - M2` (causal-participant masking vs. generic event masking)
  2. `M3 - M4` (causal-participant masking vs. shuffled-participant control)
  3. `M5 - M2` (causal-pair independent-set masking vs. generic event masking)
  4. `M5 - M6` (causal-pair independent-set masking vs. matched shuffled-edge control)
- **Secondary comparisons (4 contrasts):**
  5. `M5 - M3` (causal-pair masking vs. causal-participant masking)
  6. `M1 - M0` (random intermediate MLM vs. unadapted base encoder)
  7. `M2 - M1` (generic event masking vs. random intermediate MLM)
  8. `M2 - M0` (generic event masking vs. unadapted base encoder)
- **Multiplicity adjustment:** Within each `(mode, readout_tag, seed_scope, metric)` family, **Holm-Bonferroni step-down adjusted p-values** (`p_holm`) are computed across the 4 primary masking-specific comparisons (`m = 4`), while retaining all unadjusted two-sided bootstrap p-values (`p_unadjusted`).
- **Uncertainty discipline:**
  - Document-sampling uncertainty (conditional on the trained models, estimated via paired document bootstrap) is reported separately from observed training-seed variability (sample SD across 3 seeds, `ddof=1`).
  - Statistically insignificant differences are never claimed as proof of statistical equivalence; small descriptive effect sizes are distinguished from formal equivalence claims.
  - Three seeds provide useful reproducibility evidence but do not support strong universal generalization claims across unseen training seeds or architectures.

---

## 6. Planned Exploratory Error Analysis (Strictly Non-Modifying)

Using saved held-out event-level predictions:
- `CAUSE` vs. `PRECONDITION` recall
- Intra-sentence vs. cross-sentence recall
- Trigger distance strata (`0-15`, `16-60`, `61+` document words)
- Normalized negative FPR by causal-participant group (`Group 0`, `Group 1`, `Group 2`)
- Participant-matched edge AP/F1/AUROC and reverse-direction ranking accuracy / reverse FPR
- Frequently shared false positives and false negatives across conditions
- Frozen vs. fine-tuned and `relational_h128` vs. `concat_h256` comparisons
- Representative real-data held-out examples illustrating common errors and model disagreements (`M2`, `M3`, `M4`, `M5`, `M6`)

---

## 7. Strict Prohibitions

1. No retraining of any MLM or downstream model.
2. No threshold tuning or recalibration on `held_out_eval`.
3. No checkpoint epoch re-selection or condition/seed pruning based on held-out scores.
4. No hyperparameter changes or auxiliary relational objectives.
5. Every read of `held_out_eval` files is logged in `reports/stage10/held_out_access_log.json`.
