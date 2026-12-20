# Stage 9A Recommendations — Longer Matched-Budget Intermediate MLM Training Experiment

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Purpose:** Directly resolve **Hypothesis H2** (*insufficient intermediate training budget at 500 updates*) — the last major untested explanation for why `M2`, `M3`, `M4`, `M5`, and `M6` remain tightly clustered in Layer-6 representation space (`rel_L2 = 3.5%–3.8%`, `CKA = 0.9992`) and downstream ECI performance.

---

## 1. Why Stage 9A (Longer MLM Training) Is Now the Cleanest Next Step

Across Stages 5–8B, we have systematically tested and narrowed the competing hypotheses:
- **H1 (Implementation bug):** Ruled out (Stage 7 independent audit + 73/73 passing tests).
- **H3 (Downstream fine-tuning overwhelms gains):** Decisively weakened (Stage 8A `10%`/`25%` supervision curves + frozen probes across `M0–M6`).
- **H4 (Weak `concat` readout hides gains):** Refuted for masking contrasts (Stage 8A & 8B `relational_h128` boosts all encoders by `+1.2–1.9 pp` AP with zero `M3` or `M5` interaction).
- **H5 (Participant-only vs. actual causal-edge masking at 500 updates):** Tested cleanly in Stage 8B (`M5` vs `M6`): strong masking contrast (`92.9%` vs `66.9%` partner visibility, `3.9%` vs `23.6%` co-masked edges) improved causal-trigger MLM accuracy (`61.24%` vs `59.29%`) and partner-visibility MLM sensitivity (`+0.0188` vs `+0.0164`), **yet Layer-6 representations STILL moved only `3.47%` rel-L2 (`CKA = 0.99928`) between `M5` and `M6` at 500 updates**, and downstream ECI stayed flat!
- **H2 (Insufficient 500-update MLM budget):** **Still formally unresolved!** At step 500:
  - Fixed-dev MLM cross-entropy was still decreasing cleanly (`update 100: 1.637 → 200: 1.599 → 300: 1.569 → 400: 1.555 → 500: 1.547`) with zero overfitting yet.
  - Because `M5` and `M6` cut causal trigger saturation **5×** relative to `M3` (`7.58%` vs `38.84%` saturated across 6 passes), `M5` and `M6` are *far better suited* to longer training than `M3` was!

---

## 2. Recommended Stage 9A Experimental Design

### A. Focused Condition Set (Avoid Redundant Compute)
Train **4 carefully chosen conditions** under identical longer update budgets on `seed 42`:
1. **`M2` (Generic event-trigger masking):** Essential non-causal event-aware baseline (currently top-performing on `relational_h128` at 500 updates).
2. **`M3` (Causal-participant masking):** Original primary method (also directly tests whether `M3`'s `38.8%` trigger saturation causes faster overfitting at `1,500–3,000` updates!).
3. **`M5` (Actual causal-pair-guided masking):** Best edge-aware masking candidate (`92.9%` partner visibility, `7.6%` saturation).
4. **`M6` (Matched shuffled-edge control):** Essential matched control for `M5`.
*(Optional 5th condition if budget permits: `M1` random MLM to track pure domain-adaptation scaling vs. event-guided scaling.)*

### B. Update Budget & Milestone Schedule
- **Target max updates:** **`3,000` successful optimizer updates** (`~32` passes over `2,988` windows; ~24 minutes per condition on RTX 3060 Laptop GPU → ~96 minutes total for `M2, M3, M5, M6`).
- **Save & evaluate milestone checkpoints at:** **`500`** (verify exact Stage 5/8B match), **`1,500`**, and **`3,000`** updates (plus track fixed-dev MLM CE/accuracy every `250` updates to detect exact onset of dev MLM overfitting!).
- **Crucial learning-rate schedule detail:** Do **not** simply resume a decayed-to-zero `500`-update linear schedule! Train fresh from `distilroberta-base` with `max_updates = 3,000` (warmup `10%` = `300` updates, `lr = 5e-5`, linear or cosine decay) — AND optionally keep a separate `max_updates = 1,500` run for `M2/M5/M6` if milestone LR decay confounding matters (or use constant-with-warmup / cosine schedule and log exact LR at each milestone!). **Recommendation:** Run dedicated **`1,500`-update** and **`3,000`-update** matched schedules (or `1,500` first as a fast ~45-minute checkpoint gate, proceeding to `3,000` only if dev MLM CE has not yet overfit and Layer-6 `M5 vs M6` divergence is still growing cleanly!).

### C. Downstream & Diagnostic Protocol for Stage 9A
1. **Primary downstream evaluation (`100%` data, seed 42):**
   - **Primary readout:** Parameter-matched **`relational_h128`** (`393,473` params), both **Frozen Probe** and **End-to-End Fine-Tuning**.
   - **Reference readout:** Locked **`concat_h256`** (`393,729` params) for End-to-End Fine-Tuning (especially important to verify whether `M5`'s small `+0.42 pp` `concat_h256` AP edge at 500 updates grows or regresses at `1,500–3,000` updates!).
2. **Pre-FT mechanism diagnostics at every milestone (`500`, `1,500`, `3,000`):**
   - Fixed `internal_dev` MLM CE & stratified causal/other-event accuracy (watch closely for overfitting!).
   - Fixed paired **partner-visibility MLM diagnostic** (`ΔCE_partner`: does `M5`'s `+0.0188` edge over `M6`'s `+0.0164` widen at `1,500–3,000` updates?).
   - Pre-FT Layer-6 representation distances (`M5 vs M6`, `M5 vs M2`, `M3 vs M2` CKA & rel-L2, plus causal-vs-other trigger selectivity).
   - Stage 7 Layer-6 linear probes (`Probe A` participation AP, `Probe B` linear participant-matched edge AP).
3. **Keep `held_out_eval` strictly locked!** Only unseal `held_out_eval` once the final winning configuration (if any) or final multi-seed comparison protocol is completely frozen.

---

## 3. Clear Pre-Registered Decision Rules After Stage 9A

- **Case 1 (H2 Confirmed + Masking Guidance Works at Higher Budget):** Dev MLM does not overfit, Layer-6 `M5 vs M6` / `M5 vs M2` divergence grows substantially beyond `3.5%`, AND `M5` beats `M2`, `M3`, and `M6` consistently on **both** `relational_h128` and `concat_h256` (frozen + fine-tuned) → **Proceed to Stage 9B multi-seed (`3–5` seeds) confirmation + final `held_out_eval` test.**
- **Case 2 (Domain Adaptation Scales, Masking Policy Does Not):** Longer MLM training (`1,500–3,000` updates) improves `M2/M3/M5/M6` together over `500` updates (or hits overfitting on `2,988` windows), while `M5 ≈ M6 ≈ M2` remain flat → **Concludes cleanly that token-level MLM target-selection policy alone (whether participant-level `M3` or edge-guided `M5`) is insufficient to instill relational causality into DistilRoBERTa-base on MAVEN-ERE, regardless of training budget.** At that point, either:
  - Lock the multi-seed final benchmark (evaluating `M0`, `M2`, `M3`, `M5`, `M6` with `relational_h128` across 3 seeds and reporting the rigorous negative result on `held_out_eval`), OR
  - Pivot to an explicit **pairwise relational intermediate pre-training objective** (auxiliary edge/contrastive loss, outside pure MLM target selection).
