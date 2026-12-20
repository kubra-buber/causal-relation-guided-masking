# Stage 8B Experimental Design Recommendations — Actual Causal-Pair-Guided Masking

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Context:** Stages 1–8A established that (i) the pipeline is bug-free (H1 ruled out), (ii) binary causal-participant masking (`M3`) fails to beat generic event masking (`M2`) or shuffled-participant masking (`M4`) across `10%`, `25%`, and `100%` downstream supervision (H3 weakened) and across both `concat` and parameter-matched relational readouts (H4 ruled out for `M3−M2`), and (iii) replacing `concat(h_A, h_B)` with parameter-matched `concat(h_A, h_B, h_A - h_B, h_A * h_B)` (`H=128`, `393,473` params) delivers a robust `+1.2–1.9 pp` AP and `+0.5–1.1 pp` F1 gain across all encoders.

This document specifies concrete, disciplined recommendations for **Stage 8B** to directly test **H5** (whether *actual edge/pair-guided masking* outperforms *participant-only masking* and *matched shuffled-edge controls*).

---

## 1. Core Recommendation: Pivot Stage 8B to Actual Causal-Pair-Guided Masking

Rather than running more downstream ablations on the existing participant-only `M3` checkpoint (which is now thoroughly characterized as indistinguishable from `M2`/`M4`), Stage 8B should introduce **relational / edge-aware masking** during intermediate MLM while preserving exact comparability with Stages 2–8A.

### Recommended New Experimental Conditions (Matched Token & Event Budgets)

Keep the exact Stage 2/5 budget envelope (`15%` overall MLM target quota, `~24.9%` event-trigger share, `80/10/10` corruption, identical DistilRoBERTa-base init, identical window order and optimization hyperparameters) and compare:

1. **`M2` (Existing Anchor):** Generic event-trigger masking (random event triggers under the same event quota).
2. **`M3` (Existing Anchor):** Causal-participant masking (independent trigger selection among causal participants — Stage 5 reference).
3. **`M5` (Primary Stage 8B Intervention — Partner-Visible Causal-Pair Masking):**
   - Operate on **annotated directed causal edges `(cause e_c, effect e_e)`** where **both** `e_c` and `e_e` appear in the same `512`-token window (in MAVEN-ERE, `98.3%` of gold event pairs co-occur within the same `512`-token window!).
   - For each selected causal edge `(e_c, e_e)`:
     - **Mask the effect trigger `e_e`** (full span, 80/10/10 corruption) while **explicitly locking its annotated cause trigger `e_c` unmasked (visible)** in the same input window—or alternate deterministically (`50%` mask effect given visible cause, `50%` mask cause given visible effect; see variant comparison below).
     - Enforcing partner visibility guarantees that the MLM loss directly rewards predicting an event predicate conditioned on its true causal partner in context, rather than accidentally masking both endpoints of an edge simultaneously (which happens frequently in `M3` due to saturation!).
   - **Recommended variant choice:**
     - **Primary (`M5-alt`, bidirectional partner-visible causal-edge masking):** For each selected edge `(e_c, e_e)`, mask `e_e` while locking `e_c` visible (`50%`) or mask `e_c` while locking `e_e` visible (`50%`). This avoids saturating only high-in-degree effects and trains the encoder for both forward (`cause → effect`) and backward (`effect → cause`) causal inference.
     - **Optional directional diagnostic (`M5-eff`, effect-only given visible cause):** Tests whether asymmetric forward-prediction bias improves directional ranking (`dir_rank_acc` / reverse-direction FPR) relative to `M5-alt`.
   - **Optional complementary variant (`M5-dual` / causal-neighborhood masking — secondary only):** If `M5-alt` is tested first, keep `M5-alt` pure MLM without auxiliary contrastive heads so the causal effect of *masking policy alone* remains cleanly isolated.
4. **`M6` (Critical Stage 8B Control — Strongly Matched Shuffled-Edge Partner-Visible Masking):**
   - **This is the single most important control in Stage 8B.** A naive random-event-pair control would confound true causal relatedness with sentence proximity, trigger length, event frequency/degree, and visibility-lock constraints!
   - Therefore, construct `M6` inside every training window by sampling **non-causal event pairs `(u, v)`** (no annotated causal edge in either direction) matched to the true causal edges selected in `M5` on:
     1. **Same document and same `512`-token window** (identical context and window exposure).
     2. **Exact same event-token target budget** per window (identical `~24.9%` event share and `15%` overall MLM target quota).
     3. **Matched inter-event token/sentence distance** (binned within-sentence vs cross-sentence and token-distance quantiles, so `M5` does not gain an unfair advantage simply by locking a nearby anchor word visible!).
     4. **Matched trigger subword length** of both masked and locked-visible mentions.
     5. **Matched causal-participant status / degree where feasible (Tier-1 strongest control):** Prefer non-causal pairs `(u, v)` where **both `u` and `v` are causal participants** (`Group 2` non-causal pairs, matching Stage 7's participant-matched edge diagnostic!), falling back cleanly to distance-matched event pairs only when a window has insufficient `G2` negatives (logging exact `G2` match rate!).
     6. **Exact same partner-visibility lock rule** (`v` masked while `u` locked visible, or vice versa, matching `M5`'s directional split).
   - **Why `M6` is so strong:** Any `M5 > M6` gap cannot be explained by domain adaptation (`M1`), event-trigger focus (`M2`), lexical identity of causal participants (`M3`/`M4`), distance between masked and visible events, or visibility-lock regularization—it can ONLY arise from conditioning MLM on **true directed causal edges**.

---

## 2. Addressing H2 Alongside H5 (Training Budget Strategy)

Because **H2 (500-update budget)** remained unresolved after Stage 8A, Stage 8B should handle training budget cleanly without confounding H2 and H5:

1. **First compare at matched `500` updates (exact apples-to-apples with Stage 5 `M2/M3/M4`):**
   - Run `M5` and `M6` for `500` updates on seed 42 (`~10` minutes each on RTX 3060 Laptop GPU) so they are directly comparable to existing `M0–M4`.
   - Also run the exact Stage 7 representation diagnostics (Layer-6 `M5 vs M6` CKA/rel-L2, causal vs non-causal trigger selectivity, linear participant-matched edge probe, and exposure saturation audit—crucially checking that edge-level sampling reduces the `40.4%` single-trigger saturation observed in `M3`!).
2. **Checkpoint-snapshot budget sweep (`500` → `1,500` updates) if `M5` shows positive signal OR to close H2 cleanly:**
   - Save checkpoints at `500`, `1,000`, and `1,500` updates for `M2`, `M3`, `M5`, and `M6` (monitoring fixed-dev MLM cross-entropy to guard against overfitting on `2,988` windows). This simultaneously tests H2 and checks whether edge-guided masking requires more updates to reshape pairwise attention heads.
   - Wait to invest in multi-seed (`3–5` seeds) replication until a single-seed Stage 8B pilot demonstrates a clear, mechanism-consistent `M5 > M6` and `M5 > M2` signal (e.g., `≥ +0.5 pp` participant-matched AP or E2E AP/F1 with clean representation divergence).

---

## 3. Recommended Downstream Evaluation Protocol for Stage 8B

Stage 8A gives clear empirical guidance on how to evaluate Stage 8B checkpoints:

### Readout Choice: Adopt Parameter-Matched `relational_h128` Alongside Locked `concat_h256` Reference
- **Primary Stage 8B readout:** **Parameter-matched `relational_h128`** (`concat(h_A, h_B, h_A - h_B, h_A * h_B)`, `H = 128`, `393,473` params).
  - *Justification from Stage 8A:* Delivers `+1.21` to `+1.93 pp` fine-tuned E2E AP (`p ≤ 0.022` on all five encoders), `+1.48` to `+1.61 pp` frozen E2E AP (`p < 0.001`), `+0.54` to `+1.06 pp` fine-tuned F1, and `+1.9` to `+2.4 pp` participant-matched edge AP at **identical parameter count** (`-256` params vs `concat_h256`), with zero extra capacity overfitting (`relational_h256` gave zero fine-tuned benefit over `relational_h128`). Furthermore, explicit `h_A - h_B` and `h_A * h_B` features are naturally aligned with testing whether edge-guided MLM (`M5`) improves directional (`h_A - h_B`) and relational compatibility (`h_A * h_B`) geometry.
- **Locked reference readout:** Retain original **`concat_h256`** (`393,729` params) for direct longitudinal continuity with Stages 4, 6, 7, and 8A. Never silently swap baselines.

### Supervision Level Choice: `100%` Primary + Optional `25%` Sensitivity (Skip `10%` as Primary)
- **Primary supervision level:** **`100%` downstream training data** (`2,622` docs), evaluated in **both Frozen Probe (`relational_h128`) and End-to-End Fine-Tuning (`relational_h128` + `concat_h256`)** modes.
  - *Justification from Stage 8A:* `10%` supervision (`262` docs) exhibits substantial draw-to-draw variance (`SD = 0.73–1.39 pp` F1, `0.55–0.97 pp` AP) and update limitation at 8 epochs, whereas `100%` supervision provides the cleanest signal-to-noise ratio and highest absolute performance (`37.0%–37.4%` F1, `30.1%–30.7%` AP).
- **Secondary low-resource check (only if `100%` frozen/FT shows a promising `M5 > M6` trend):** Evaluate on the exact **saved Stage 8A `25%` nested draws** (`data/splits/stage8a/draw{0,1,2}_25pct_docs.json`), which have half the draw SD of `10%` (`0.42–0.71 pp` F1) while still exposing pre-training sensitivity.
- **Keep `held_out_eval` strictly locked** until the final model family, readout, and multi-seed protocol are finalized!

---

## 4. Pre-Registered Stage 8B Success & Stop Criteria

To maintain scientific rigor and prevent post-hoc rationalization:

- **Mechanism Check (Pre-FT, before downstream fine-tuning):**
  - `M5` must show a measurable representation shift from `M6` (higher Layer-6 `rel_L2` / lower CKA than Stage 7's `M3 vs M2` `3.84%` / `0.9991`, or selective divergence on causal edges) **and/or** improved frozen `relational_h128` participant-matched edge AP (`M5 > M6` and `M5 > M2`).
- **Downstream Signal Gate for Multi-Seed Replication:**
  - Proceed to 3–5 seed full replication (and eventual final `held_out_eval` test) only if `M5` beats **both** `M2` and `M6` on seed 42 by a consistent positive margin on AP and participant-matched edge AP (and F1 without threshold instability) across frozen and/or fine-tuned `relational_h128`.
- **Clean Scientific Outcome Even If `M5 ≈ M6`:**
  - If even distance- and visibility-matched causal-pair MLM (`M5`) fails to beat `M6`, that constitutes a strong, publishable negative result demonstrating that *input-side MLM target selection alone*—whether participant-level (`M3`) or edge-level (`M5`)—is insufficient to instill directed event causality into an encoder without explicit pairwise relational objectives (e.g., contrastive or edge-prediction auxiliary pre-training) and that downstream relational readout geometry (`h_A - h_B`, `h_A * h_B`) is far more impactful than masking policy.
