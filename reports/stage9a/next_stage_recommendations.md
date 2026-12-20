# Stage 9A — Next-Stage Recommendations

Stage 9A closes the final major untested hypothesis within the **pure masked-language-modeling (MLM) intermediate pre-training** framework: extending matched-budget MLM training `6×` from `500` to `3,000` updates (`32.09` passes) did **not** uncover a delayed downstream ECI advantage for either causal-participant masking (`M3`) or causal-pair independent-set masking (`M5`) over generic event masking (`M2`) or matched shuffled controls (`M4`, `M6`).

With **H1** (implementation), **H2** (training budget), **H3** (supervision/readout), and **H5** (co-masking of causal endpoints) now systematically tested and bounded on `internal_dev`, the project has a clear two-track roadmap:

---

## 1. Track A (Recommended Immediate Next Stage — Stage 9B): Multi-Seed Confirmation & Locked One-Shot `held_out_eval` Closure

**Objective:** Establish publication-grade statistical closure for the central research question (*"Does causal-relation-guided masking improve downstream event causality identification beyond generic event-aware masking under the same training data and masking budget?"*) without drifting into a different objective.

### Concrete Design for Stage 9B
1. **Select a clean, well-motivated operating point (no cherry-picking):**
   - Use the **dedicated `500`-update** (or `1,500`-update) matched-budget schedule where `internal_dev` fine-tuned `relational_h128` peaked without `M3` saturation (`500` dedicated updates gave the highest overall fine-tuned `relational_h128` AP `30.52–30.69%`, while Stage 9A proved `3,000` updates adds no causal-masking gain and harms `M3` frozen). Running **3 seeds** (`42, 43, 44`) at the locked `500`-update dedicated schedule (reusing verified seed `42` checkpoints for `M0–M6` and adding seeds `43` and `44`) costs only ~4–5 hours total on the RTX 3060 Laptop GPU!
2. **Core Conditions for 3-Seed Confirmation:**
   - `M0` (pretrained baseline), `M1` (random MLM), `M2` (generic event-trigger MLM), `M3` (causal-participant MLM), `M5` (causal-pair independent-set MLM), `M6` (topology-matched shuffled-edge control) — optionally `M4` as well to keep the full 7-condition matrix intact across all 3 seeds.
   - Evaluate with the locked primary readout (`relational_h128`, fine-tuned + frozen) and optionally reference `concat_h256` fine-tuned.
3. **Single, Locked, One-Shot `held_out_eval` Evaluation:**
   - Freeze all model checkpoints, hyperparameters, and `internal_dev`-selected decision thresholds (`dev_best_threshold` per model/seed, NEVER re-tuned on `held_out_eval`).
   - Run **one** final inference pass over `held_out_eval` (strictly untouched through Stages 1–9A) to report unbiased final test F1, PR-AUC/AP, participant-matched edge AP, directional rank accuracy, and paired document-level bootstrap CIs across all 3 seeds.
   - **Scientific payoff:** Turns a single-seed `internal_dev` null result into a rigorous, multi-seed, leakage-free **definitive negative finding** backed by full mechanistic diagnostics (masking contrast, proximity-controlled partner visibility, representation geometry, linear probes, and budget scaling).

---

## 2. Track B (Explicitly Separate Follow-Up Direction): Auxiliary Relational / Contrastive Intermediate Pre-Training (Testing H4)

> [!IMPORTANT]
> **Scope & Research-Question Boundary:** Moving from pure MLM masking policies to explicit relational, pairwise, or contrastive intermediate pre-training **changes the central research question** from *"Does causal-relation-guided MLM target selection help?"* to *"Do explicit relational/contrastive intermediate objectives align representations with downstream ECI where pure token-level MLM fails?"* This should be framed as a **separate follow-up stage or extension (Stage 10 / Future Work)** after closing the pure-MLM question on `held_out_eval`, NOT conflated with pure MLM masking.

### Motivation from Stage 9A
Stage 9A isolated **Hypothesis H4 (objective mismatch)** as the primary surviving explanation for the null result:
- Even when `M5` guarantees `92.8%` post-corruption partner visibility across `402,072` coordinated pairs over `3,000` updates, the MLM gradient still only rewards predicting a single masked token from local lexical context.
- Proximity-matched partner visibility (`M5 − M6 = +0.00009` CE, `p = 0.971`) and Layer-6 linear probes (`Probe B` edge AP `33.53%` for `M5` vs `33.75%` for `M6` and `33.68%` for `M2`; `Probe C` directionality `89.92%` vs `90.67%` for `M0`) confirm that MLM alone does not build stronger pairwise causal or directional geometry.

### Candidate Designs if Pursued as a Follow-Up
1. **Joint MLM + Pairwise Causal/Directional Contrastive Objective:** Combine standard MLM (`M2`) with an auxiliary InfoNCE or binary edge loss over in-window event pairs `(h_src, h_tgt)` using hard participant-matched negatives (`Group 2` non-causal pairs) and reversed-direction pairs `(h_tgt, h_src)` to directly target the two failure modes revealed by Probes B and C.
2. **Causal-Order / Role-Aware Span Objective:** Predict directed causal role or pairwise relation type directly alongside masked-trigger reconstruction, holding compute and document exposure strictly matched against `M2` and `M5`.
3. **Cross-Dataset / Domain-Shift Transfer Check:** Evaluate whether an explicit relational intermediate objective transfers better under low-resource (`10%–25%` downstream labels) or out-of-domain ECI benchmarks (e.g., EventStoryLine / Causal-TimeBank) than pure MLM.

---

## 3. Summary Decision Matrix

| Next Step | Answers Original Research Question? | Compute on RTX 3060 | Recommended Order |
|---|---|---|---|
| **Stage 9B: 3-Seed Confirmation (`seed 42/43/44`) + One-Shot `held_out_eval`** | **Yes** (definitive closure of pure-MLM hypothesis) | ~4–5 hours | **1st (Immediate)** |
| **Stage 10 (Optional Extension): Auxiliary Relational / Contrastive Intermediate Pre-Training** | **No** (explicitly new research question testing H4) | ~3–4 hours | **2nd (After Stage 9B closure)** |
