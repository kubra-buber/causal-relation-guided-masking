# Stage 8A Hypothesis Assessment — Reassessing H1–H5 After Supervision and Readout Ablations

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Basis:** Complete Stage 8A controlled experiments (`73` Experiment A supervision rows across `10%`, `25%`, `100%` + `10%` Draw-0 matched-update sensitivity; `28` Experiment B relational readout rows across `concat_h256`, parameter-matched `relational_h128`, and capacity diagnostic `relational_h256`), integrated with Stages 5–7 findings. All evaluations were conducted on `internal_dev` (`held_out_eval` untouched).

---

## 1. Updated Summary Verdict Matrix (Stages 7 → 8A)

| Hypothesis | Stage 7 Verdict | Stage 8A Updated Verdict | Key Stage 8A Quantitative Anchor |
|---|---|---|---|
| **H1: Implementation error** | Not supported | **Not supported (unchanged; further verified)** | Exact SHA-256 encoder & dataset verification; identical pair-head init across `M0–M4` for all 3 heads; `0` non-finite AMP skips across `81` new runs; `69/69` automated tests pass |
| **H2: Insufficient intermediate training / small contrast** | Supported (contributing factor) | **Unresolved / Still plausible as a contributing factor (NOT tested in Stage 8A)** | Stage 8A intentionally reused fixed Stage 5 seed-42 `500`-update checkpoints; whether longer MLM (`1,500–3,000` updates) helps remains untested |
| **H3: Downstream fine-tuning overwhelms / hides M3 gains** | Supported as amplifying factor; weak standalone | **Substantially weakened / Not supported as explanation for null M3–M2** | At `10%` (`262` docs) & `25%` (`656` docs), frozen `M3−M2` is `+0.07±0.12` / `+0.02±0.06` pp F1 (`+0.13±0.02` / `+0.17±0.32` pp AP); FT `M3−M2` is `+0.04±0.19` / `-0.21±0.29` pp F1; `10%` 40-ep matched-update FT `M3−M2` is `+0.25` F1 / `+0.07` AP (`-0.23` pp matched-edge AP). Meanwhile generic MLM (`M1−M0` frozen `+1.01 pp` F1 at `10%`) and event masking (`M2−M1` FT `+0.46 pp` F1 / `+1.08 pp` AP at `10%`) *do* show low-resource gains |
| **H4: Limited downstream readout (`concat` hides M3 gains)** | Plausible for absolute performance; weak for M3–M2 | **Refuted as cause of null M3–M2; Confirmed as strong general classifier bottleneck** | Parameter-matched `relational_h128` (`393,473` vs `393,729` params) boosts **every** encoder by `+0.80–1.41 pp` frozen F1 (`+1.48–1.61 pp` AP, `p<0.001`) and `+0.54–1.06 pp` FT F1 (`+1.21–1.93 pp` AP, `p≤0.022`), **yet `M3`-specific interactions are negative vs `M2`** (`-0.61 pp` frozen F1, `-0.36 pp` FT F1, `-0.06 / -0.20 pp` AP) |
| **H5: Weak relational supervision in participant-only masking** | Supported (primary conceptual explanation) | **Strengthened as leading hypothesis (NOT yet directly proven)** | Eliminating H3 and H4 leaves the lack of pairwise relational signal in `M3` (alongside untested H2) as the strongest explanation; direct confirmation requires testing actual causal-pair-guided masking in Stage 8B |

---

## 2. Detailed Reassessment by Hypothesis

### H3: Downstream Fine-Tuning Overwhelms Causal-Participant Masking Gains
*Question tested in Stage 8A (RQ-A): If downstream labeled supervision is reduced to 10% (262 documents) or 25% (656 documents), does M3 separate from M2 and M4?*

- **What Stage 8A actually measured:**
  - **Frozen probes (zero encoder overwriting):** Across 3 nested document draws, `M3 − M2` is **`+0.07 ± 0.12 pp` F1 / `+0.13 ± 0.02 pp` AP** at `10%` and **`+0.02 ± 0.06 pp` F1 / `+0.17 ± 0.32 pp` AP** at `25%`. Against the shuffled control `M4`, `M3 − M4` is **`-0.05 ± 0.23 pp` F1 / `+0.07 ± 0.04 pp` AP** at `10%` and **`-0.02 ± 0.12 pp` F1 / `+0.13 ± 0.21 pp` AP** at `25%`. In fact, the tiny `100%` frozen F1 bump (`+0.36 pp` vs `M2`, `+0.47 pp` vs `M4`) **shrinks rather than grows** when downstream supervision is reduced.
  - **End-to-end fine-tuning:** Across 3 draws, `M3 − M2` is **`+0.04 ± 0.19 pp` F1 / `+0.01 ± 0.11 pp` AP** at `10%` and **`-0.21 ± 0.29 pp` F1 / `+0.36 ± 1.10 pp` AP** at `25%`. `M3 − M4` is **`-0.04 ± 0.36 pp` F1 / `+0.14 ± 0.15 pp` AP** at `10%` and **`-0.11 ± 0.18 pp` F1 / `-0.07 ± 0.13 pp` AP** at `25%`.
  - **Matched-update sensitivity (`10%` Draw 0, 40 epochs = 800 optimizer updates):** Removing the reduced-update bottleneck raises fine-tuned E2E F1 sharply (`~23.5% → ~27.6%`, AP `~15.3% → ~18.6%`), confirming that 8-epoch `10%` fine-tuning was partially update-limited—yet **`M3` still fails to separate from controls**: `M2 = 27.64% F1 / 18.57% AP`, `M3 = 27.89% F1 / 18.64% AP` (`+0.25 pp` F1 / `+0.07 pp` AP), `M4 = 27.34% F1 / 18.59% AP` (`+0.55 pp` F1 / `+0.05 pp` AP), while participant-matched edge AP is actually slightly lower for `M3` (`39.05%`) than `M2` (`39.28%`) and `M4` (`39.09%`).
  - **Positive control inside Experiment A (proving the low-resource regime IS sensitive to genuine MLM differences!):** Remarkably, reducing downstream supervision *did* reveal clean, consistent low-resource benefits for **domain-adaptive intermediate MLM (`M1 − M0` frozen: `+1.01 ± 0.12 pp` F1, `+0.82 ± 0.09 pp` AP, `+1.64 ± 0.10 pp` participant-matched AP at `10%`, tapering to `+0.49 pp` F1 at `25%` and `+0.31 pp` F1 at `100%`)** and for **generic event-trigger masking in low-resource fine-tuning (`M2 − M1` FT: `+0.46 ± 0.52 pp` F1, `+1.08 ± 0.69 pp` AP at `10%`; `+0.37 ± 0.32 pp` F1, `+0.58 ± 0.19 pp` AP at `25%`)**. This positive control is scientifically decisive: Experiment A had ample sensitivity to detect low-resource pre-training benefits, and yet causal-participant guidance (`M3` vs `M2`/`M4`) produced none.
- **Methodological caveat (preserved explicitly):** Because Stage 5 MLM checkpoints were trained on `100%` of the corpus (`2,622` documents), `10%` and `25%` downstream runs give `M3` *more* causal-participant annotation exposure during MLM than the downstream classifier sees in labeled pairs. That makes this a *generous* test of H3—not an annotation-efficiency benchmark—and `M3` still failed to separate from `M2` or `M4`.
- **Verdict on H3:** **Decisively weakened.** Even when downstream supervision is cut by 75%–90% (and even with frozen encoders), `M3` does not emerge ahead of `M2` or `M4`.

---

### H4: Limited Downstream Readout Architecture (`concat(h_A, h_B)`)
*Questions tested in Stage 8A (RQ-B & RQ-C): Does replacing `concat(h_A, h_B)` with parameter-matched `concat(h_A, h_B, h_A - h_B, h_A * h_B)` improve ECI overall, and does it unlock a differential advantage for M3?*

- **What Stage 8A actually measured:**
  - **Strong, unambiguous GENERAL readout gain (RQ-B = YES):** Under matched parameter counts (`393,473` vs `393,729` pair-head parameters, `-0.065%`), explicit relational features `[h_A; h_B; h_A - h_B; h_A * h_B]` produce large, statistically consistent improvements across **all five encoders (`M0–M4`)**:
    - **Frozen `relational_h128`:** `+0.80` to `+1.41 pp` E2E F1 (`p ≤ 0.043` for `M0, M1, M2, M4`; `p = 0.114` for `M3`), **`+1.48` to `+1.61 pp` E2E AP (`p < 0.001` for all five)**, and **`+2.24` to `+2.35 pp` participant-matched edge AP**.
    - **Fine-tuned `relational_h128`:** `+0.54` to `+1.06 pp` E2E F1 (`36.91%–37.41%` vs `36.13%–36.46%`; `p = 0.023` for `M2`), **`+1.21` to `+1.93 pp` E2E AP (`30.09%–30.69%` vs `28.65%–28.99%`; `p ≤ 0.022` for all five)**, and **`+1.88` to `+2.00 pp` participant-matched edge AP (`54.48%–55.41%`)**.
  - **Capacity diagnostic (`relational_h256`, `786,945` params) cleanly disentangles features from capacity:**
    - In **frozen** mode, doubling hidden width adds another `+0.55–1.01 pp` F1 (`34.96%–35.50%`) and `+0.65–1.07 pp` AP (`28.35%–28.78%`), because a frozen probe relies exclusively on head capacity to extract nonlinear relational boundaries.
    - In **fine-tuned** mode (`M2, M3, M4`), `relational_h256` provides **zero gain over `relational_h128`** (`M2: 37.42% vs 37.41% F1`, `M3: 37.00% vs 37.12% F1`, `M4: 37.05% vs 36.98% F1`; AP actually drops `-0.07` to `-0.94 pp` due to earlier overfitting, with `M4` early-stopping at epoch 4). Thus, in end-to-end fine-tuning, the **`+1.2–1.9 pp` AP and `+0.5–1.1 pp` F1 improvement comes strictly from the inductive bias of `h_A - h_B` and `h_A * h_B`**, not head parameter count.
  - **Zero `M3`-specific interaction (RQ-C = NO):**
    - **Frozen `relational_h128`:** `interaction_M2 = -0.61 pp` F1 / `-0.06 pp` AP; `interaction_M4 = -0.28 pp` F1 / `-0.07 pp` AP. Inside `relational_h128`, paired `M3 − M2` is `-0.25 pp` F1 (`95% CI [-0.70, +0.16]`, `p = 0.255`) and `-0.03 pp` AP (`95% CI [-0.25, +0.19]`, `p = 0.772`).
    - **Fine-tuned `relational_h128`:** `interaction_M2 = -0.36 pp` F1 / `-0.20 pp` AP; `interaction_M4 = +0.16 pp` F1 / `+0.03 pp` AP. Inside `relational_h128`, paired `M3 − M2` is `-0.29 pp` F1 (`95% CI [-0.95, +0.41]`, `p = 0.402`) and `-0.06 pp` AP (`95% CI [-0.56, +0.43]`, `p = 0.790`); `M3 − M4` is `+0.14 pp` F1 (`p = 0.609`) and `-0.17 pp` AP (`p = 0.340`).
    - **Prediction agreement remains near-identical:** Fine-tuned `relational_h128` logits still correlate at `r = 0.9932` (`M3 vs M2`) and `r = 0.9941` (`M3 vs M4`), with matched-top-K Jaccard `83.4%–86.2%`.
  - **Why `relational_h128` helps overall:** Stratified recall shows a striking architectural signature—in fine-tuned `relational_h128`, **within-sentence recall rises `+5.7` to `+8.3 pp`** (`M0: 50.2% → 58.5%`, `M2: 57.1% → 63.9%`, `M4: 56.4% → 64.1%`) and **backward-order recall rises `+6.5` to `+9.7 pp`** (`M0: 27.1% → 36.8%`, `M2: 34.1% → 41.2%`, `M4: 31.8% → 40.6%`), reflecting the explicit antisymmetric (`h_A - h_B`) and symmetric (`h_A * h_B`) interaction geometry. Yet `M3` gains *less* than `M2` (`+0.70 pp` vs `+1.06 pp` F1).
- **Verdict on H4:** **Confirmed as an important general downstream classifier bottleneck (`concat` leaves `~1.5–1.9 pp` AP and `~0.8–1.1 pp` F1 on the table), but cleanly refuted as an explanation for the null `M3 − M2` contrast.**

---

### H5: Weak Relational Supervision in Causal-Participant Masking (`participation ≠ relation`)
*Claim: Selecting individual causal-participant triggers independently under standard MLM does not encode pairwise directed causal relationships.*

- **Updated status after Stage 8A:**
  - Across Stages 6, 7, and 8A, we have now systematically evaluated `M3` against `M2` and `M4` under:
    1. Independent implementation and representation audit (eliminating **H1**),
    2. Three downstream supervision regimes (`10%`, `25%`, `100%`) plus `10%` 40-epoch matched-update sensitivity, in both frozen and fine-tuned modes (weakening **H3**),
    3. Three downstream readout architectures (`concat_h256`, parameter-matched `relational_h128`, capacity-expanded `relational_h256`) plus linear probes across Layers 1–6 (refuting **H4** as the cause of null `M3 − M2`).
  - Under every single combination, `M3` fails to outperform `M2` or `M4`, whereas **non-causal intermediate MLM (`M1−M0` frozen at `10%`, `M2−M1` fine-tuned at `10%/25%`) and explicit relational readout (`relational_h128` vs `concat_h256`)** produce clear, reproducible gains.
  - This substantially **strengthens H5** as the primary conceptual explanation: masking individual causal-participant triggers teaches single-token lexical predictability over a broad (~49%) subset of event words without telling the encoder *which event causes which*.
- **Important epistemic discipline (what Stage 8A does NOT prove):**
  - Eliminating H1, H3, and H4 **does not by itself prove H5**. Two caveats remain:
    1. **H2 (intermediate MLM training budget / 500 updates)** was **not tested** in Stage 8A (all runs reused Stage 5's 500-update seed-42 checkpoints). Although Stage 7 already revealed severe trigger saturation (`40.35%` of causal positions masked on `100%` of passes) and zero causal-vs-other selectivity at step 500, H2 remains formally unresolved until longer budgets or a different masking objective are tested.
    2. **H5 itself makes a positive falsifiable prediction:** if the core deficit is *participant-only* vs *pair/edge-guided* masking, then an explicit **causal-pair-guided masking intervention** (conditioning masking on annotated `(cause, effect)` edges while keeping the partner event visible, compared against a rigorously matched shuffled-edge control) should induce a genuine relational representation shift that `M3` could not. That direct test is the goal of **Stage 8B**.
