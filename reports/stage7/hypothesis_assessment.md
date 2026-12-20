# Stage 7 Hypothesis Assessment — Evaluating Competing Explanations (H1–H5)

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Basis:** Measured seed-42 audit, parameter-space distances, layer-wise pre-/post-FT representation analyses, diagnostic linear/MLP probes, exposure concentration, and prediction agreement on `internal_dev` (`held_out_eval` untouched).

---

## Summary Verdict Matrix

| Hypothesis | Qualitative Assessment | Key Quantitative Anchor |
|---|---|---|
| **H1: Implementation error** | **Not supported by current evidence** | 0 data/masking/recomputation violations; SHA-256 exact Stage 5 match; bit-exact `0.0` transfer; 63/63 tests pass |
| **H2: Insufficient intermediate training / small contrast** | **Supported by current evidence** | Pre-FT `M3 vs M2` Layer-6 `cos = 0.9993`, `CKA = 0.9991`, `rel_L2 = 3.84%` (vs `12.7%` vs `M0`); `40.4%` causal positions saturated every pass |
| **H3: Downstream fine-tuning reduces / overwhelms differences** | **Supported (with nuance: overwhelms rather than collapses to zero)** | FT shifts Layer-6 representations `95.7%` rel L2 (`cos = 0.832`, 25× larger than pre-FT `M3 vs M2` `3.84%`); post-FT `r_logit = 0.9971` |
| **H4: Limited downstream readout** | **Plausible for absolute performance; not supported as sole cause of null M3–M2 gap** | MLP beats linear `concat` by `+16.0 pp` matched-edge AP (`49.5%` vs `33.5%`), yet `M3 vs M2` stays flat (`+0.19 pp` MLP, `+0.10 pp` linear) across L2/L4/L6 |
| **H5: Weak relational supervision (participation ≠ relation)** | **Supported by current evidence (primary conceptual explanation)** | Even pre-FT, `M3` fails to beat `M1/M2/M4` on linear causal participation (`73.21%` vs `73.36%` M2, `73.40%` M1) OR matched-edge AP (`33.63%` vs `33.53%` M2) |

---

## Detailed Independent Assessment

### H1: Implementation Error
*Claim: An unnoticed bug in data processing, masking, MLM optimization, checkpoint transfer, downstream training, or evaluation explains the lack of M3 improvement.*

- **Evidence supporting H1:** None found across the entire codebase. One minor harmless artifact (`pooler.dense` missing in Stage 5 MLM checkpoints and freshly initialized with `grad = None` in `AutoModel`) was audited and confirmed to have zero effect on forward loss, gradients, or RNG.
- **Evidence against H1:**
  - `0` parser errors across `2,622` train and `291` dev docs; `0` label mismatches across `199,734` dev mention pairs; verbatim MAVEN-ERE `[src, tgt]` direction verified on traced real relations.
  - `0` masking invariant violations; deterministic 15,980-exposure reconstruction matched Stage 5's logged SHA-256 hashes and counts 100%.
  - Saved `training_state.pt` confirms `500 / 500` successful AdamW steps on all `106 / 106` parameters (`0` AMP skips); read-only gradient test confirms finite loss and nonzero gradients in every encoder layer.
  - All 15 checkpoints have verified distinctness/provenance and bit-exact (`0.0` tensor diff) MLM-to-downstream transfer.
  - Independent Stage 6 recomputation matches all saved metrics, confusion matrices, AP coverage identities, and bootstrap CIs with `0` discrepancies; `63 / 63` automated tests pass.
- **Important missing evidence:** None critical for seed-42 verification. (Only multi-seed execution has not yet run, which tests variance rather than implementation correctness.)
- **Current confidence:** **Not supported by current evidence.**
- **Simplest controlled experiment:** No bug-fix re-run is warranted; future stages can proceed directly to scientific experiments with high confidence in the existing infrastructure.

---

### H2: Insufficient Intermediate Training (Small Corpus / 500-Update Budget / Exposure Saturation)
*Claim: The 2,622-document corpus or 500-update budget is insufficient to induce a meaningful causal-specific representation shift.*

- **Evidence supporting H2:**
  - At 500 updates, intermediate MLM moves encoder parameters by only `1.04%–1.06%` relative L2 from `M0`, and `M3` differs from `M2` by only `0.485%` relative L2 (`0.502%` vs `M4`).
  - In contextual representation space (Layer 6, `internal_dev`), `M3` and `M2` are nearly indistinguishable (`cos = 0.9993`, `CKA = 0.9991`, `rel_L2 = 3.84%`; nearly identical on seen training windows: `cos = 0.9993`, `rel_L2 = 3.86%`).
  - Furthermore, `M2`, `M3`, and `M4` share `75.14%` identical non-event targets and `24.86%` complete event-trigger targets, so `M3` differs from `M2` on only `~8%` of all masked tokens (`~55k` token instances over 500 updates).
  - Crucially, Stage 5 fixed-dev MLM validation loss was still decreasing monotonically at step 500 (`2.047 → 1.547–1.550` CE), showing MLM optimization had not yet converged.
- **Evidence against H2:**
  - Even within 500 updates, MLM produced a substantial domain-adaptation shift from `M0` (`CE -0.50`, `acc +9.2 pp`, Layer-6 `rel_L2 = 12.5%–12.8%`, frozen MLP AP `+0.55–0.58 pp`, frozen logit correlation `M1 vs M0 = 0.9892` vs `M3 vs M2 = 0.9985`).
  - In `M3`, **`98.05%` of all unique corpus causal trigger positions were already selected** and **`40.35%` were selected on 100% of exposures** (`48.77%` of causal windows saturated on every pass). Simply running more passes over the same `2,988` windows risks repeatedly memorizing the exact same saturated causal triggers rather than learning generalizable causal structure.
  - Neither `M3 vs M0` (`12.72%` causal vs `12.64%` other event) nor `M3 vs M2` (`3.84%` causal vs `3.77%` other event) shows *directional selectivity* toward causal triggers even at 500 updates.
- **Important missing evidence:** Direct measurement of representation divergence, MLM dev overfitting, and downstream performance at `1,500` and `3,000` updates (matched across `M2`, `M3`, `M4`).
- **Current confidence:** **Supported by current evidence** (as a contributing factor explaining the tiny pre-FT divergence, though training longer alone may hit corpus-size / saturation overfitting).
- **Simplest controlled experiment:** Compare `500` vs `1,500` (and `3,000` if dev MLM CE does not overfit) matched MLM updates for `M2`, `M3`, and `M4` on seed 42, tracking fixed-dev MLM CE, Layer-6 `M3 vs M2` CKA/rel-L2, and frozen/fine-tuned downstream AP.

---

### H3: Downstream Fine-Tuning Reduces / Overwhelms Representation Differences
*Claim: Intermediate MLM produces useful representation differences, but full supervised fine-tuning reduces or overwrites their downstream effect.*

- **Evidence supporting H3:**
  - Supervised fine-tuning (`1,496` updates over `1.92M` mention pairs/epoch × 8 epochs) reorganizes Layer-6 representations dramatically: `FT_M3 vs M3` shifts by **`95.67%` relative L2 (`cos = 0.8318`, `CKA = 0.9009`)**, which is **~7.5× larger** than intermediate MLM's shift from `M0` (`12.72%`) and **~25× larger** than the pre-FT difference between `M3` and `M2` (`3.84%`).
  - The tiny frozen-probe F1 edge for `M3` (`+0.36 pp` vs `M2`, `+0.47 pp` vs `M4`) disappears completely after end-to-end fine-tuning (`+0.07 pp` vs `M2`, `-0.02 pp` vs `M4`).
- **Evidence against H3 (as a standalone explanation):**
  - Inter-model representation distance between `M3` and `M2`/`M4` actually *increases* modestly after fine-tuning (`rel_L2` `3.84% → 8.25%` for `M3 vs M2`, `cos` `0.9993 → 0.9965`, `CKA` `0.9991 → 0.9980`) due to diverging fine-tuning trajectories, rather than literally collapsing to identical representations.
  - Most importantly, **before fine-tuning even starts**, frozen `M3` already shows **no meaningful ranking separation** over `M2` or `M4`: frozen E2E AP is `26.29%` (M3) vs `26.25%` (M2) vs `26.28%` (M4); linear participation probe AP is `73.21%` (M3) vs `73.36%` (M2) vs `73.40%` (M1); linear participant-matched edge AP is `33.63%` (M3) vs `33.53%` (M2). Fine-tuning cannot erase a strong causal-relation advantage that was not present in the frozen representations to begin with.
- **Important missing evidence:** Low-resource downstream fine-tuning curves (`10%`, `25%`, `100%` labeled documents) and epoch-by-epoch representation checkpoints (`ep 1..8`) to test whether `M3` confers any transient advantage under weak downstream supervision.
- **Current confidence:** **Supported as an amplifying factor (fine-tuning massively overwhelms small MLM initialization differences), but NOT supported as the primary explanation** because pre-FT representations themselves show virtually zero `M3` advantage.
- **Simplest controlled experiment:** Reduced downstream supervision (`10%` and `25%` labeled documents, matched update/epoch controls) comparing frozen and fine-tuned `M0–M4` using the existing Stage 5 checkpoints (zero new MLM cost!).

---

### H4: Limited Downstream Readout
*Claim: Trigger mean pooling, final-layer-only features, or simple ordered concatenation `concat(h_A, h_B)` fails to extract causal relational information present in the encoders.*

- **Evidence supporting H4:**
  - On identical frozen Layer-6 representations, replacing a linear probe on `concat(h_A, h_B)` (`33.5%` participant-matched AP) with the nonlinear 256-unit MLP (`49.5%` participant-matched AP) yields a massive **`+16.0 pp` AP jump**, demonstrating that causal edge discrimination depends strongly on nonlinear interactions between `h_A` and `h_B` that pure concatenation does not expose linearly.
  - Layer-wise probing (Probe C) shows Layer 5 slightly outperforms Layer 6 on causal participation across every encoder (`73.31%–73.51%` vs `73.21%–73.40%` AP, AUROC `+0.004–0.006`), indicating final-layer MLM specialization slightly compresses semantic event properties.
- **Evidence against H4 (as an explanation of the null M3–M2 gap):**
  - Across **every** tested readout — linear participation (Layers 1–6), linear participant-matched edge (Layers 2, 4, 6), linear reverse-direction (Layers 2, 4, 6), nonlinear frozen MLP (Layer 6), and end-to-end fine-tuned MLP — `M3` never meaningfully separates from `M2` or `M4` (all within `0.1–0.3 pp`).
  - Because `M3`, `M2`, and `M4` have `CKA = 0.9990–0.9992` across all layers `L0–L6`, there is almost no unique subspace in `M3` for a richer readout to extract.
- **Important missing evidence:** Direct test of explicit pair-interaction readout `concat(h_A, h_B, h_A - h_B, h_A * h_B)` (and/or Layer 5+6 pooling) across `M0–M4` in both frozen and fine-tuned modes.
- **Current confidence:** **Plausible as an absolute performance bottleneck; not supported as the primary cause of the null M3–M2 contrast.**
- **Simplest controlled experiment:** Ablate `concat(h_A, h_B)` vs `concat(h_A, h_B, h_A - h_B, h_A * h_B)` on existing Stage 5 `M0–M4` checkpoints (frozen first: ~10 min total; fine-tuned if informative: ~25 min).

---

### H5: Weak Relational Supervision in Causal-Participant Masking
*Claim: Masking individual causal-participant triggers independently does not provide a strong enough learning signal about which pairs of events are causally related (or even about causal participation itself).*

- **Evidence supporting H5:**
  - **Conceptual mismatch:** Standard MLM predicts a single masked trigger token from surrounding context. Masking `died` or `cyclone` more frequently teaches distributional prediction of event words in MAVEN-ERE, **without** any supervision indicating whether a token is a causal participant or *which specific other event* causes or enables it.
  - **Direct Probe A falsification:** Even on the exact property `M3` uses to select targets (binary causal participation), `M3` fails to outperform `M1`, `M2`, or `M4` at any layer (`L6` event-level AP: `M1 = 73.40%`, `M2 = 73.36%`, `M4 = 73.33%`, **`M3 = 73.21%`**; `L5`: `M1 = 73.51%`, `M4 = 73.33%`, `M3 = 73.31%`).
  - **Direct Probe B falsification:** On the participant-matched edge subset (where both endpoints are causal participants, isolating true relational reasoning from participant lexical priors), `M3` is statistically flat against controls in both linear (`33.63%` vs `33.53%` M2) and frozen MLP (`49.55%` vs `49.36%` M2, `49.31%` M4) and fine-tuned (`53.25%` vs `53.20%` M2, `53.41%` M4) evaluations.
  - **No causal-trigger representation selectivity:** `M3` moves true causal triggers (`12.72%` rel L2 vs `M0`) virtually identically to non-causal event triggers (`12.64%`), and `M3 vs M2` differs almost identically on causal triggers (`3.84%`) and non-causal triggers (`3.77%`).
  - **Structural base-rate dilution:** Nearly half (`48.63%`) of all MAVEN-ERE training events are causal participants (largely driven by broad `PRECONDITION` links at `81.1%` of edges), and `M2` already allocates `12.29%` of MLM targets to true causal triggers while `M3` raises this to `20.24%` (`+7.95 pp` of total targets) under a shared `24.86%` event cap. Shifting `8%` of token-prediction targets among semantically similar event predicates without relational conditioning is simply too weak a structural bias to induce relational causality representations.
- **Evidence against H5:**
  - Under a single seed (`42`) and `500` updates, frozen `M3` did show a very small F1 bump (`+0.36 pp` vs `M2`, `+0.47 pp` vs `M4`) and `+0.19 pp` frozen participant-matched AP; without multi-seed replication or longer/low-resource tests, we cannot rule out a tiny (`< 0.3 pp`) frozen effect.
- **Important missing evidence:** Direct comparison against **relation-aware / causal-pair-guided masking** (Direction E) under matched event-token budgets, testing whether conditioning masking explicitly on annotated causal edges `(cause, effect)` induces representation changes that binary participant masking cannot.
- **Current confidence:** **Supported by current evidence (strongest primary explanation alongside H2/H3).**
- **Simplest controlled experiment:** Design and compare an **edge-aware causal-pair masking policy** (e.g., masking the effect while keeping its annotated cause visible, or vice versa, against a matched random-event-pair / shuffled-edge control and the existing `M2`/`M3` references) under identical token and update budgets.
