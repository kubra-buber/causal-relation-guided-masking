# Stage 9B Pre-Registered Experimental Protocol

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Stage:** 9B — Multi-Seed Confirmation of Pure MLM Masking Policies (`M0–M6`, Seeds `42, 137, 2026`)  
**Configuration:** [configs/stage9b.yaml](file:///home/kubra/cmpe586/configs/stage9b.yaml)  
**Data Discipline:** `internal_train` (`2,622` docs, `2,988` windows) and `internal_dev` (`291` docs, `326` downstream / `322` MLM windows) only. **`held_out_eval` is strictly untouched (`held_out_eval_accessed = false`).**

---

## 1. Objective & Scope Guardrails

Stage 9B tests the reproducibility across training seeds (`42, 137, 2026`) of all seven experimental conditions (`M0–M6`) under the **exact locked Stage 5 / Stage 8B dedicated `500`-update intermediate MLM schedule** and **locked Stage 4 / Stage 6 / Stage 8A / Stage 8B downstream protocol**:

- No new masking policies are introduced.
- No auxiliary relational or contrastive objectives are added.
- No hyperparameter tuning or model-specific budget selection is performed.
- Stage 9A's `common_3000` trajectory update-500 checkpoints (which had `warmup = 300`, `LR(500) = 4.63e-5`) are **not** used.
- `held_out_eval` is **never** accessed or evaluated in Stage 9B.

---

## 2. Experimental Matrix & Seed-42 Reuse

### 2.1 Conditions (`7` total)

| Condition | Intermediate Pre-Training Policy | Role |
|---|---|---|
| **M0** | Original `distilroberta-base` (no intermediate MLM) | Base encoder anchor |
| **M1** | Random-token MLM (`15%`) | Pure domain-adaptation reference |
| **M2** | Generic event-trigger MLM (`15%`, `25%` shared event cap) | Generic event-aware baseline |
| **M3** | Causal-participant MLM (`15%`, `25%` shared event cap) | Original causal-guidance policy |
| **M4** | Shuffled causal-participant MLM (doc-level event permutation) | Annotation-specific control for `M3` |
| **M5** | Causal-pair-guided independent-set MLM (balanced bidirectional) | Actual causal-edge policy |
| **M6** | Matched shuffled-edge MLM (non-causal `G2` pseudo-edges) | Topology-/proximity-matched control for `M5` |

### 2.2 Experiment Matrix (`Seeds 42, 137, 2026`)

- **Intermediate MLM (`500` dedicated updates, `seed ∈ {42, 137, 2026}`):**
  - `seed = 42` (`M1–M4` in `checkpoints/stage5/`, `M5–M6` in `checkpoints/stage8b/mlm/`): **Reused** after SHA-256 and protocol-parity verification.
  - `seeds = 137, 2026` (`M1–M6` × `2` seeds = **`12` new MLM runs**): Trained from identical `distilroberta-base` initial weights with exact dedicated `500`-update schedule (`lr = 5e-5`, `warmup = 50`, linear decay to `0.0`, `microbatch_size = 8`, `grad_accum_steps = 4`, FP16 AMP `init_scale = 1024.0`).
- **Downstream Evaluation (`100%` train, `internal_dev` eval, `seed ∈ {42, 137, 2026}`):**
  - **Primary readout:** `relational_h128` (`[h_A; h_B; h_A - h_B; h_A * h_B]`, `Linear(3072, 128) → GELU → Dropout(0.1) → Linear(128, 1)`, `393,473` head params) in both **Frozen** and **Fine-Tuned** modes.
  - **Reference readout:** `concat_h256` (`[h_A; h_B]`, `Linear(1536, 256) → GELU → Dropout(0.1) → Linear(256, 1)`, `393,729` head params) in both **Frozen** and **Fine-Tuned** modes.
  - `seed = 42` (`28` runs across `M0–M6` × `2` readouts × `2` modes): **Reused** after verifying exact dataset hashes, `Stage 4` hyperparameters (`lr_head = 1e-3`, `lr_encoder = 2e-5`, `pos_weight = 10.0`, `epochs = 8`, `patience = 2`), and prediction/checkpoint integrity.
  - `seeds = 137, 2026` (`7` conditions × `2` seeds × `2` readouts × `2` modes = **`56` new downstream runs**; `84` total condition-seed-readout-mode cells).

---

## 3. How `seed` Controls Random Streams (Full Pipeline Replication)

Each training seed `s ∈ {42, 137, 2026}` defines a **complete end-to-end training replication** paired across `M0–M6`:

1. **MLM data ordering:** `derive_seed(s, "mlm_data_order")` drives `LengthGroupedBatchSampler` (`M1–M6` receive the exact same window sequence and microbatch padding per seed).
2. **MLM masking & corruption:** `CausalGuidedMLMCollator` (`M1–M4`) and `CausalPairMLMCollator` (`M5–M6`) derive deterministic per-`(s, method, exposure_id, window_id)` RNG streams for event/non-event selection and 80/10/10 corruption, while `share_non_event_samples=True` ensures `M2–M6` share identical non-event target positions via `(s, "shared_non_event", exposure_id, window_id)`.
3. **Control graph/label randomization:** `M4` uses `build_shuffled_map_from_parsed_docs(..., seed=s)`; `M6` uses `build_corpus_matched_shuffled_graphs(..., base_seed=s)`.
4. **MLM model dropout & AMP/PyTorch RNG:** `set_all_seeds(s)` initializes Python/NumPy/Torch/CUDA RNGs identically before training `M1–M6`.
5. **Downstream classifier init, dropout & batch order:** For each seed `s` and architecture, `set_all_seeds(s)` initializes `EventCausalityClassifier.pair_head` identically across `M0–M6` (preserving CPU/CUDA RNG state across `AutoModel.from_pretrained` so `pooler.dense` initialization never perturbs head parity), and `LengthGroupedBatchSampler(..., seed=s)` fixes downstream window order across `M0–M6`.

*Scope disclosure:* Varying `s` across replications measures combined multi-stage seed variability (MLM ordering, masking/control draws, dropout, downstream init, and downstream batch order) rather than isolating individual variance components.

---

## 4. Pre-Registered Primary Comparisons & Decision Outcomes

### 4.1 Paired Contrasts (Reported in F1 and AP pp, per seed & 3-seed summary)
- **Original participant-guided masking:** `M3 − M2`, `M3 − M4`
- **Actual causal-pair-guided masking:** `M5 − M6`, `M5 − M2`, `M5 − M3`
- **Controls & baselines:** `M1 − M0`, `M2 − M1`, `M6 − M3`

### 4.2 Uncertainty Decomposition
1. **Per-seed paired document bootstrap (`2,000` resamples, `291` dev docs):** Sampling uncertainty conditional on each seed's trained models.
2. **Seed-averaged paired document bootstrap (`2,000` resamples, identical document draws across models & seeds):** Conditional document-sampling uncertainty of the 3-seed mean paired difference.
3. **Observed 3-seed variability (`mean, SD, min, max, n_favoring / 3`):** Empirical variance across complete training replications (`n = 3` seeds — explicitly insufficient for universal equivalence claims without a pre-specified margin or strong parametric assumptions).

### 4.3 Pre-Registered Outcome Taxonomy (Section 12)
- **Outcome A:** Reproducible `M3` benefit over both `M2` and `M4` across seeds.
- **Outcome B:** Reproducible `M5` benefit over both `M6` and `M2` across seeds.
- **Outcome C:** General intermediate MLM (`M1−M0`) or generic event masking (`M2−M1`) benefit without reproducible causal-specific gain (`M3 > M4` or `M5 > M6`).
- **Outcome D:** No consistent benefit (differences small, inconsistent across seeds, or comparable to seed/bootstrap uncertainty).
- **Outcome E:** Consistent negative causal-guidance effect relative to controls.
- **Outcome F:** Readout-dependent effects (`relational_h128` vs `concat_h256`).

---

## 5. Planned Stage 10 Handoff (Prepared, Not Executed)

At the end of Stage 9B, `reports/stage9b/final_evaluation_protocol.md` will freeze all `7` conditions × `3` seeds (`21` model runs per readout/mode) with exact checkpoint paths, SHA-256 hashes, `internal_dev`-selected epochs, and `internal_dev`-selected thresholds for one-shot evaluation on `held_out_eval`.
