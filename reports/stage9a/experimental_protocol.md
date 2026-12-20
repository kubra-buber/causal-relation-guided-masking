# Stage 9A Pre-Registered Experimental Protocol

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Stage:** 9A — Longer Matched-Budget Intermediate MLM Training (`500 / 1,500 / 3,000` Updates)  
**Recorded:** Before executing any Stage 9A MLM training or downstream evaluation (`2026-12-07`)  
**Configuration:** [configs/stage9a.yaml](file:///home/kubra/cmpe586/configs/stage9a.yaml)  
**Data Discipline:** `internal_train` (`2,622` docs, `2,988` windows) and `internal_dev` (`291` docs, `326` downstream / `322` MLM windows) only. **`held_out_eval` is strictly untouched.**

---

## 1. Pre-Registered Condition Set

All **6 intermediate MLM conditions** are trained on a common `3,000`-update trajectory with `seed = 42`, alongside `M0` (unadapted `distilroberta-base`, `0` updates):

| Condition | Role in Stage 9A | Masking Policy (Preserved Unchanged from Stages 2/5/8B) |
|---|---|---|
| **M0** | No intermediate MLM anchor | None (reused verified Stage 4/8A downstream metrics) |
| **M1** | **Included** random MLM reference | Uniform random `15%` token masking (separates general domain-adaptation scaling from event masking) |
| **M2** | Mandatory generic event baseline | Exact common event quota `E ≤ 25% of B` sampled uniformly over complete triggers |
| **M3** | Mandatory participant-guided policy | Exact common event quota `E` maximizing true causal-participant triggers |
| **M4** | Mandatory shuffled-participant control | Exact `M3` algorithm on document-level shuffled causal-participant labels (required to attribute any `M3` longer-training gain to true causal labels) |
| **M5** | Mandatory actual causal-edge policy | Stage 8B balanced bidirectional independent-set masking on true in-window causal edges |
| **M6** | Mandatory matched shuffled-edge control | Stage 8B exact `M5` algorithm on topology-/proximity-matched non-causal G2 pseudo-edges |

*Decision on `M1` (recorded prior to execution):* `M1` is included because `3,000` MLM updates on DistilRoBERTa-base take only `~20 min` on the RTX 3060 Laptop GPU, and `M1` is essential to separate pure MAVEN-ERE domain adaptation (`M1 − M0`) from generic event masking (`M2 − M1`) and causal-specific masking (`M3 − M2/M4`, `M5 − M6/M2`).

---

## 2. Training Schedule, Milestones, and Historical Comparison

- **Common trajectory:** Every condition (`M1–M6`) initializes independently from the exact same pretrained `distilroberta-base` weights (`full_state_sha256 = 13df275227f5...`) and trains for `3,000` successful optimizer updates (`~32.09` passes over `2,988` training windows; `95,880` window exposures).
- **Saved principal milestones on the common trajectory:**
  - **Update `500`** (`~5.35` passes, `LR = 4.63e-5`) — primary baseline anchor for all budget-interaction calculations.
  - **Update `1,500`** (`~16.04` passes, `LR = 2.78e-5`).
  - **Update `3,000`** (`~32.09` passes, `LR = 0.00`).
- **Explicit historical distinction:** The historical Stage 5/8B `500`-update checkpoints (`dedicated_500`) trained under a `500`-update linear decay schedule (`warmup = 50`, `LR(500) = 0.0`). They are preserved untouched and reported alongside the new `traj_500` checkpoints (`warmup = 300`, `LR(500) = 4.63e-5`), never conflated. All Stage 9A training-budget interactions (`1,500 vs 500` and `3,000 vs 500`) use the **new common-trajectory `500`-update checkpoints**.
- **Optimizer & LR schedule justification:** Preserves Stage 5's validated AdamW (`lr = 5.0e-5`, `weight_decay = 0.01`, no decay on bias/LayerNorm), `10%` linear warmup (`300` updates) with linear decay to `0.0`, `max_grad_norm = 1.0`, FP16 AMP (`amp_init_scale = 1024.0`), `microbatch_size = 8`, `grad_accum_steps = 4` (effective batch `32` windows), and identical `LengthGroupedBatchSampler` stream (`derive_seed(42, "mlm_data_order")`). Dedicated separate `1,500`-update trajectories are omitted to avoid redundant GPU compute while keeping all 6 conditions strictly matched along one common LR trajectory.

---

## 3. Monitoring, Overfitting Audit, and Pre-Registered Stopping Rules

- **Fixed internal-dev MLM evaluation:** Every `250` updates (`0, 250, 500, ..., 3000`) on `data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl` (`322` windows, `13,830` targets), logging overall CE/accuracy/perplexity and stratified `true_causal_trigger`, `other_event_trigger`, and `non_event` metrics alongside training CE, LR, and gradient norms.
- **Common pre-registered stopping rule (NEVER applied selectively per condition):**
  - All 6 conditions run to `3,000` updates unless:
    1. Numerical instability occurs (`skipped_updates > 25` or non-finite parameters), OR
    2. Severe catastrophic degradation occurs across all conditions (`dev_CE > 2.05`, worse than unadapted `M0`, on two consecutive eval points).
  - Mild or moderate development-loss upticks after `1,500–2,000` updates are **explicitly allowed to complete to `3,000`** because measuring saturation and overfitting rates across policies (`M3` vs `M2`/`M5`/`M6`) is a core Stage 9A objective (Outcome D).
- **Resumability & atomic safety:** Every `500` updates, atomic temp-dir swap writes model weights + metadata + full `training_state.pt` (optimizer, scheduler, AMP scaler, `mb_cursor`, `torch`/`cuda` RNG states, histories, and cumulative audit counters) so any interruption resumes cleanly with zero lost progress.

---

## 4. Diagnostics & Downstream Evaluation Protocol

1. **Masking exposure diagnostics (at `500`, `1,500`, `3,000`):** Exact replay of the `95,880`-window training stream measuring cumulative causal exposures, unique trigger coverage, saturation (`100%` of passes), concentration by event degree and trigger lexical frequency, pre-/post-corruption partner visibility, co-masked true edges, and `M5`/`M6` fallback rates.
2. **Partner-visibility MLM diagnostic (at `500`, `1,500`, `3,000` + `M0`):** Reuses Stage 8B's fixed `1,123`-pair `internal_dev` set (`partner_sensitivity = CE_ctrl_vis - CE_true_vis`) with document-level bootstrap 95% CIs on `partner_sensitivity(M5) - partner_sensitivity(M6)`, **plus proximity-matched common-support strata** (identical within-sentence flag AND `|td_true - td_ctrl| ≤ 15` subwords) to isolate proximity confounding.
3. **Representation & linear probe diagnostics (at `500`, `1,500`, `3,000`):** Encoder parameter L2 distances + Layer-6 unmasked `internal_dev` cosine/rel-L2/CKA (causal vs other-event) + final-layer convex L2 linear probes (**Probe A** causal participation, **Probe B** participant-matched causal edge, **Probe C** reverse-direction discrimination).
4. **Downstream evaluation (`100%` data, seed `42`, Stage 4/6/8A/8B hyperparameters locked):**
   - **Primary readout (`relational_h128`, `393,473` params):** Both **Frozen Probe** and **End-to-End Fine-Tuning** across all `18` checkpoints (`M1–M6 × {500, 1500, 3000}`).
   - **Reference readout (`concat_h256`, `393,729` params):** Both **Frozen Probe** and **End-to-End Fine-Tuning** across all `18` checkpoints (`72` total downstream evaluations + reused `M0` & historical dedicated-500 anchors).
   - **Paired statistics:** `2,000`-resample document-level paired bootstraps (`291` dev docs), training-budget interactions (`1,500 vs 500` and `3,000 vs 500`), participant-matched edge AP, reverse-direction discrimination, subtype/distance-stratified recall, and prediction agreement.
