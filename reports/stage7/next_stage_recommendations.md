# Stage 7 Next-Stage Recommendations — Critical Evaluation & Prioritized Roadmap

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Hardware Context:** Local NVIDIA GeForce RTX 3060 Laptop GPU (`5.8 GB` usable VRAM; `~4.1 min` per 500-update MLM run, `~2.2 min` per frozen probe, `~5.1 min` per 8-epoch end-to-end fine-tuning run).  
**Key Audit Premise:** Because Stage 7 ruled out implementation bugs (H1) and demonstrated that `M3`, `M2`, and `M4` produce near-identical pre-FT representations (`CKA = 0.9991`, `cos = 0.9993`), fail to separate on participation or matched-edge probes, and undergo a `95.7%` relative-L2 Layer-6 shift during full fine-tuning, the next experiments must be prioritized by their **ability to distinguish H2, H3, H4, and H5** per unit of compute.

---

## 1. Critical Assessment of Proposed Research Directions (A–E)

### Direction A — Multi-Seed Replication (`seeds = 137, 2026`)
- **Scientific Value:** Establishes seed-to-seed variance and makes the null finding for original participant-guided masking (`M0–M4`) publication-grade and statistically defensible before any `held_out_eval` unlock.
- **Diagnostic Power (H2–H5):** **Low** for diagnosing *why* `M3 ≈ M2 ≈ M4`, because repeating a 500-update participant-masking protocol that already showed `CKA = 0.9991` pre-FT and `r_logit = 0.9971` post-FT will most likely confirm the same null result with tighter confidence intervals.
- **Compute Cost:** Moderate-high (`8` MLM runs ≈ `33 min` + `10` frozen ≈ `22 min` + `10` fine-tuned ≈ `51 min` ≈ **~1.8 hours** total).
- **Verdict:** **Essential before final paper reporting / held-out evaluation**, but **do not run first** if we plan to test whether a stronger methodological intervention (e.g., causal-pair masking or interaction readout) works — otherwise we risk spending ~1.8 hours confirming a null before exploring the core scientific fixes. (Alternatively, run multi-seed strictly on the final selected comparison set!)

### Direction B — Reduced Downstream Supervision (`10%`, `25%`, `100%` Labeled Docs)
- **Scientific Value:** Directly tests **H3** (whether `1.92M` mention pairs/epoch of full downstream supervision is masking a real low-resource benefit of intermediate MLM or of `M3` over `M2`/`M4`) at **zero new MLM pre-training cost** (reuses existing Stage 5 seed-42 checkpoints!).
- **Critical Experimental Controls Required:**
  1. **Fixed nested document-level subsets:** Sample `10%` (`262` docs) ⊂ `25%` (`655` docs) ⊂ `100%` (`2,622` docs) stratified by causal-edge density, shared identically across `M0–M4`. Run at least **3 subset draws** at `10%` and `25%` (because `262`-doc subsets have high sampling variance!).
  2. **Training duration & update-count control:** On `10%` of docs, 8 epochs yields only `~150` optimizer updates (vs `1,496` at `100%`), which may underfit the newly initialized `393k`-param MLP head. Therefore, match either **sufficient early-stopped convergence** (e.g., `max_epochs = 25` at `10%`, `15` at `25%`, `patience = 4`, fixed warmup steps) or a **matched optimizer-step budget** across `M0–M4` within each data regime, while evaluating on the exact same full `internal_dev` (`291` docs).
  3. **Explicit Supervision-Leakage Caveat (Crucial for Scientific Honesty!):** Intermediate MLM (`M2/M3/M4`) used event/causal annotations from **`100%` of the training documents**. Therefore, in the `10%` and `25%` downstream regimes, `M3` has indirectly accessed causal-participation labels on the remaining `75%–90%` of training documents! This setup **cannot** be framed as a realistic "low-annotation" practical advantage over `M0`/`M1`; it is strictly a **controlled diagnostic of H3** (testing whether reduced downstream gradient overwrites allow pre-FT representation differences to surface). If `M3` still cannot beat `M2`/`M4` even at `10%` downstream labels *despite* seeing `100%` participation annotations during MLM, H3 is decisively falsified as the main barrier!
- **Compute Cost:** **Very Low** (`10%` fine-tuning takes ~`0.5–1.0 min/run`; `25%` takes ~`1.5 min/run`; 5 models × 3 subset draws × 2 regimes ≈ **~35–45 min** total, zero MLM runs!).
- **Verdict:** **High priority (fast, decisive test of H3 with zero MLM retraining).**

### Direction C — Longer Intermediate MLM Training (`500`, `1,500`, `3,000` Updates)
- **Scientific Value:** Directly tests **H2** (whether 500 updates simply moved weights too little: `1.05%` vs `M0`, `0.48%` `M3 vs M2`).
- **Overfitting & Saturation Risks (Directly Informed by Stage 7 Audit!):**
  - `500` updates already equal `5.35` passes over `2,988` windows, saturating **`40.35%` of all causal trigger positions on 100% of exposures** in `M3`.
  - At `1,500` updates (`16.0` passes) and `3,000` updates (`32.1` passes), `M3` will predict those exact same causal trigger spans **16 to 32 times each** on `2,622` documents!
  - Because `M3` exposes `40%` of causal tokens deterministically on every pass (only the 80/10/10 corruption varies), longer training risks **memorizing training-set causal trigger co-occurrences** and degrading `internal_dev` MLM loss and generalization.
- **Required Controls:** Match exact learning-rate schedule shape (`10%` warmup, linear decay over `max_updates`), identical `microbatch_size × grad_accum`, and matched `M2`, `M3`, `M4` controls (plus `M1` at `1,500` to anchor domain adaptation). Gate `3,000` updates on whether fixed `internal_dev` MLM validation CE has already plateaued or begun rising at `1,500` updates!
- **Compute Cost:** Moderate (`1,500` updates ≈ `12.3 min/run` × 3 models [`M2, M3, M4`] = `~37 min` MLM + `~22 min` frozen+FT = **~1.0 hour**; `3,000` updates would double MLM cost to `~75 min` and should be conditional on `1,500`).
- **Verdict:** **Medium priority** — run `1,500` updates (with `3,000` gated on dev MLM CE) ONLY after checking fast zero-MLM diagnostics (Directions B & D) or alongside Direction E.

### Direction D — Relational Classifier Ablation (`concat(h_A, h_B, h_A - h_B, h_A * h_B)`)
- **Scientific Value:** Directly tests **H4**. Stage 7's diagnostic probes uncovered a striking **`+16.0 pp` participant-matched AP jump** between linear `concat(h_A, h_B)` (`33.5%`) and nonlinear MLP (`49.5%`) on the exact same frozen representations, proving pair interactions are strongly nonlinear. Adding `[h_A - h_B; h_A * h_B]` (input dim `3072`, still minimal and architecture-clean) explicitly exposes asymmetric difference and element-wise similarity to the first layer.
- **Required Controls:** Keep `mlp_hidden_size = 256`, `dropout = 0.1`, `pos_weight = 10.0`, identical data order, RNG-isolated identical `pair_head` initialization across `M0–M4`, and evaluate BOTH frozen and fine-tuned modes on existing Stage 5 seed-42 checkpoints.
- **Compute Cost:** **Very Low** (zero MLM runs! Frozen probes for `M0–M4` ≈ `11 min`; fine-tuned `M0–M4` ≈ `26 min` → **~37 min total**).
- **Verdict:** **High priority (fast, cheap, directly resolves H4 AND potentially raises the absolute downstream baseline from `36.4%` F1 before investing in new MLM runs).**

### Direction E — Actual Causal-Pair-Guided Masking (Relation-Aware Intermediate MLM)
- **Scientific Value:** **Highest scientific potential** — directly addresses **H5**, the strongest conceptual explanation supported by Stage 7 (that isolated participant masking conveys neither causal participation nor which two events are linked).
- **Candidate Mechanism Designs:**
  1. **Asymmetric Partner-Visible Causal-Pair Masking (Recommended Primary Candidate — `M5_PAIR`):** For windows containing at least one reachable annotated directed causal pair $(A \to B)$, sample complete trigger spans of **effects $B$ while explicitly keeping their annotated cause $A$ unmasked** (or alternate 50/50 between masking $B$ with $A$ visible and masking $A$ with $B$ visible — *"alternating partner-visible causal masking"*). Intuitively, forcing the Transformer's self-attention to reconstruct an effect trigger conditioned on its unmasked cause (and vice versa) directly encourages cross-event causal attention pathways, unlike `M3` which frequently masks *both* $A$ and $B$ simultaneously when a window saturates!
  2. **Joint Pair Masking (`M5_JOINT`):** Mask both $A$ and $B$ together. *Caution:* Masking both endpoints removes the partner from the visible context, potentially *weakening* cross-event attention compared to partner-visible masking; worth treating as secondary ablation only.
- **Essential Controls (Critical for Rigor!):**
  - **Preserve original `M2` (Generic Event), `M3` (Participant-Guided), and `M4` (Shuffled Participant) as locked references.**
  - **Matched Event-Token Budget (`E`):** Enforce the exact same `15%` MLM rate, `25%` event-token quota `E`, complete-trigger span selection, and **exact identical `75%` non-event background positions** as `M2–M4`.
  - **Matched Non-Causal / Shuffled-Edge Control (`M5_CTRL`):** Construct a shuffled-edge control that samples the **same number of pairs per window**, preserves the **partner-visible exclusion constraint** (keeping the non-causal partner unmasked), and matches **inter-event token distance distribution, trigger subword lengths, and event graph degree** (or pairs of events within the same window that share no gold causal edge, ideally drawn from causal participants when available!). Without this distance- and degree-matched control, any gain from `M5_PAIR` could merely reflect avoiding simultaneous masking of nearby event triggers!
  - **Partner-Visibility Constraint Check:** Audit how often `M3` currently masks *both* endpoints of a gold causal edge simultaneously (likely high in the `48.77%` saturated windows!) vs `0%` in `M5_PAIR`.
- **Compute Cost:** Low-moderate for initial seed-42 proof-of-concept (`2` new MLM runs [`M5_PAIR`, `M5_CTRL`] ≈ `8.2 min` + `2` frozen + `2` fine-tuned ≈ `15 min` → **~25 min** at 500 updates!).
- **Verdict:** **Highest long-term research priority** once Directions D & B establish the cleanest readout and low-resource diagnostic baseline.

---

## 2. Prioritized Research Roadmap

| Priority | Stage | Experiment | Hypothesis Tested | Est. RTX 3060 Time | Go / No-Go Decision Gate |
|---:|---|---|---|---|---|
| **1** | **Stage 8A** | **Direction D (Readout Ablation)** + **Direction B (Reduced Supervision `10%`, `25%`)** on existing Stage 5 `M0–M4` checkpoints | **H4** & **H3** (zero new MLM runs!) | **~1.2 hrs** (`37 min` D + `40 min` B) | Adopts `[h_A; h_B; h_A-h_B; h_A*h_B]` if it improves dev AP/F1; decisively tests whether `M3` helps under weak downstream supervision. |
| **2** | **Stage 8B** | **Direction E (Partner-Visible Causal-Pair Masking `M5_PAIR` + Distance/Degree-Matched Shuffled-Edge Control `M5_CTRL`)** at 500 updates (seed 42), keeping `M2/M3/M4` as references | **H5** (core methodological innovation!) | **~30 min** (2 MLM + 2 frozen + 2 FT) | Tests whether edge-conditioned masking separates representations & downstream AP/F1 from both `M3` and `M5_CTRL`. |
| **3** | **Stage 9A** | **Direction C (Longer MLM: `1,500` updates)** for the winning/reference trio (`M2`, `M3`, and `M5_PAIR` if promising; gate `3,000` on dev MLM CE) | **H2** (training-budget / saturation limit) | **~1.0 hr** | Checks whether increased compute widens representation & downstream separation without small-corpus MLM overfitting. |
| **4** | **Stage 9B** | **Direction A (Multi-Seed Replication: seeds `137, 2026`)** + **Single Final Evaluation on `held_out_eval`** | Confirmatory statistical rigor across all final conditions | **~1.8–2.5 hrs** | Unlocks `held_out_eval` **exactly once** after all methodological design choices are locked on `internal_dev`. |

### Why This Ordering Maximizes Scientific Insight
1. **Stage 8A (Directions D + B) costs zero MLM retraining** and immediately resolves H4 and H3 using our already-verified Stage 5 checkpoints, while ensuring any subsequent MLM innovation is evaluated with the strongest controlled relational readout.
2. **Stage 8B (Direction E) directly attacks the root conceptual bottleneck identified by Stage 7 (H5)** — shifting from *node-level* participant masking (which failed even a linear participation probe and saturated `40.4%` of causal tokens) to *edge-level* partner-visible causal-pair masking — at only `~30 min` compute cost for a clean seed-42 test.
3. **Stage 9A (Direction C)** then tests compute scaling (`1,500` updates) on the highest-signal policy rather than blindly tripling compute on a saturated node-level policy.
4. **Stage 9B (Direction A + `held_out_eval`)** locks the final multi-seed statistical evaluation (`seeds 42, 137, 2026`) cleanly with zero evaluation leakage, preserving original `M3` alongside `M0, M1, M2, M4` (and `M5_PAIR`/`M5_CTRL` if adopted) so the entire negative-to-positive (or confirmed-negative) scientific arc is rigorously documented.
