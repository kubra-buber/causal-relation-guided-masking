# Stage 8B Hypothesis Assessment — Reassessing H1–H5 After Actual Causal-Pair-Guided Masking (`M5` vs `M6`)

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Basis:** Complete Stage 8B campaign — preliminary feasibility audit (`2,988` train windows, `32,257` directed in-window edges), 9-realization multi-seed masking validation (`M2–M6`), matched-budget `500`-update seed-42 MLM pre-training for `M5` and `M6`, fixed-dev + paired partner-visibility MLM diagnostics (`M0–M6`), full `100%`-data downstream evaluation under both `relational_h128` (primary) and `concat_h256` (reference) in frozen & fine-tuned modes, Layer-6 representation distances, and Stage 7 linear diagnostic probes. All evaluations were conducted on `internal_dev` (`held_out_eval` strictly untouched).

---

## 1. Updated Summary Verdict Matrix (Stages 7 → 8A → 8B)

| Hypothesis | Stage 8A Verdict | Stage 8B Updated Verdict | Key Stage 8B Quantitative Anchor |
|---|---|---|---|
| **H1: Implementation error** | Not supported | **Not supported (further verified)** | `0` budget/partial/schema violations; exact Stage 5 starting weights, exposure order, event quota, and non-event hashes; `0` AMP skips; `0.0` transfer diff; `73/73` automated tests pass |
| **H2: Insufficient intermediate training (500 updates / small divergence)** | Unresolved / Plausible | **Elevated to Primary Unresolved Hypothesis (Direct Target of Stage 9A)** | Despite a massive masking contrast (`M5 vs M6` event Jaccard `0.394`, partner visibility `92.9%` vs `66.9%`, co-masked edges `3.9%` vs `23.6%`), at `500` updates pre-FT Layer-6 representations STILL barely diverge (`M5 vs M6`: `cos = 0.99941`, `rel_L2 = 3.47%`, `CKA = 0.99928`; `M5 vs M3`: `3.72%`; `M5 vs M0`: `12.39%`) — virtually identical to Stage 7's `M3 vs M2` (`3.81%`)! |
| **H3: Downstream fine-tuning overwhelms MLM differences** | Weakened | **Weakened (confirmed again in Stage 8B)** | Pre-FT frozen probes ALREADY show zero `M5` advantage (`rel_h128` frozen: `M5 = 34.24% F1 / 27.67% AP` vs `M6 = 34.48% / 27.66%`, `M2 = 34.83% / 27.79%`; linear participant-matched edge AP: `M5 = 33.57%` vs `M6 = 33.47%`, `M3 = 33.63%`, `M2 = 33.53%`). Fine-tuning shifts Layer-6 `55.7%` rel-L2, but there was no pre-FT edge advantage to erase |
| **H4: Limited downstream readout (`concat` hides gains)** | Refuted for `M3−M2`; Confirmed as general gain | **Refuted for `M5−M6` / `M5−M2` as well; Confirmed again as general gain** | Parameter-matched `relational_h128` again lifts `M5` (`+0.52 pp` F1 / `+1.27 pp` AP) and `M6` (`+0.96 pp` F1 / `+1.56 pp` AP) over `concat_h256`, **yet `M5`'s small `concat_h256` AP bump (`+0.42 pp` vs `M6`) vanishes under `relational_h128` (`+0.14 pp` AP, `-0.28 pp` F1, `p > 0.45`)** |
| **H5: Weak relational supervision in masking (participant-only vs edge-guided MLM)** | Strengthened (leading conceptual explanation) | **Refined & Nuanced: Edge-guided masking alone (`M5`) does NOT suffice at 500 updates; standard token-level MLM itself provides only a weak relational bias** | Replacing participant-only `M3` (`29.3%` partner visible, `55.1%` co-masked edges) with actual causal-edge `M5` (`91.5%` pre / `92.9%` post partner visible, `3.9%` co-masked edges) **improved causal-trigger MLM accuracy (`61.24%` vs `59.29%` `M6`, `60.00%` `M3`) and partner-visibility CE sensitivity (`+0.0188` vs `+0.0164` `M6`, `+0.0127` `M3`)**, **yet failed to produce a consistent downstream ECI improvement across `relational_h128` and `concat_h256` at 500 updates** |

---

## 2. Detailed Assessment of H5 (Weak Relational Supervision Hypothesis) After Stage 8B

### Was the Stage 8B Experimental Manipulation Strong Enough?
**Yes — decisively.** Unlike a failed or collapsed manipulation (Section 12), our Stage 8B audit proved that `M5` and `M6` delivered a clean, well-controlled, observable relational contrast:
- **Exact budget parity:** `124,024` MLM targets (`15.00%`) and `30,837` event tokens (`24.86%`) across `M2–M6` (`0` violations).
- **Tight marginal exposure and structural matching:** `M5` (`12.77%` true causal share) vs `M6` (`12.63%`, `Δ = 0.14 pp`); coordinated pairs `12,568` vs `12,356`; protected partner tokens `18,014` vs `18,017`; target subword length `1.187` vs `1.184`; graph degrees `1.82 / 4.41` vs `1.89 / 4.19`; 6-epoch saturation `7.58%` vs `7.80%` (down 5× from `M3`'s `38.84%`).
- **Massive causal-partner visibility contrast:** Post-80/10/10 any true causal partner visible jumped to **`92.89%`** in `M5` vs **`66.89%`** in `M6` (`+26.0 pp`) and **`38.91%`** in `M3` (`+54.0 pp`); ALL true causal partners visible jumped to **`90.55%`** in `M5` vs **`36.54%`** in `M6` (`+54.0 pp`) and **`15.15%`** in `M3` (`+75.4 pp`); co-masked true causal edges fell to **`3.87%`** in `M5` vs **`23.61%`** in `M6` (`6.1×` lower) and **`55.13%`** in `M3` (`14.2×` lower).
- **Genuine observable training sequence divergence:** Event-target Jaccard on edge windows was **`0.3941`** (`>60%` of masked event targets differed on the same window), with only **`6.28%`** identical corrupted input sequences.

Therefore, the lack of a consistent downstream gain for `M5` is **NOT** a failed experimental manipulation.

### What Happened During MLM vs. Downstream Evaluation?
1. **Small positive MLM reconstruction signal (necessary caveat: NOT downstream proof):**
   - On the fixed `internal_dev` MLM benchmark (step 500), `M5` achieved the **highest true-causal-trigger MLM accuracy of all 7 models (`61.24%`)**, outperforming `M6` (`59.29%`, `+1.95 pp`), `M2` (`59.65%`, `+1.59 pp`), `M4` (`59.65%`), and even `M3` (`60.00%`, `+1.24 pp`) despite masking 37% fewer causal tokens than `M3` (`12.79%` vs `20.24%`).
   - On the paired `internal_dev` partner-visibility diagnostic (`1,123` paired items), `M5` exhibited the **largest cross-entropy sensitivity to having the true causal partner visible (`ΔCE = +0.0188` vs `M6 = +0.0164`, `M2 = +0.0165`, `M4 = +0.0143`, `M3 = +0.0127`, `M1 = +0.0120`, `M0 = +0.0036`)**.
2. **Yet pre-FT contextual representations and downstream ECI remained flat:**
   - **Pre-FT representations barely moved apart:** At Layer 6 on unmasked `internal_dev`, `M5 vs M6` has `cos = 0.99941`, `rel_L2 = 3.47%`, `CKA = 0.99928` (`M5 vs M3`: `3.72%`, `CKA = 0.99921`; `M5 vs M2`: `3.62%`, `CKA = 0.99923`), with **zero causal-vs-other selectivity** (`3.50%` true causal vs `3.44%` other event).
   - **Pre-FT linear diagnostic probes were completely flat:** Layer-6 causal participation AP (`M5 = 73.46%` vs `M6 = 73.34%`, `M2 = 73.36%`, `M1 = 73.40%`), linear participant-matched edge AP (`M5 = 33.57%` vs `M6 = 33.47%`, `M3 = 33.63%`, `M2 = 33.53%`), and linear reverse-direction accuracy (`M5 = 90.73%` vs `M6 = 90.70%`, `M3 = 90.82%`, `M2 = 90.79%`).
   - **Primary downstream `relational_h128` showed NO `M5` advantage:**
     - Frozen `relational_h128`: `M5 = 34.24% F1 / 27.67% AP` vs `M6 = 34.48% / 27.66%` (`M5 − M6 = -0.24 pp F1 [p=0.643], +0.003 pp AP [p=0.914]`), `M3 = 34.58% / 27.77%`, `M2 = 34.83% / 27.79%` (`M5 − M2 = -0.59 pp F1 [p=0.004], -0.13 pp AP [p=0.364]`).
     - Fine-tuned `relational_h128`: `M5 = 37.04% F1 / 30.29% AP` (PM-AP `54.74%`) vs `M6 = 37.31% / 30.15%` (`M5 − M6 = -0.28 pp F1 [p=0.457], +0.14 pp AP [p=0.496]`), `M3 = 37.12% / 30.52%`, `M2 = 37.41% / 30.59%`, `M4 = 36.98% / 30.69%`.
   - **Reference `concat_h256` showed a small isolated fine-tuned AP bump that did NOT replicate in frozen probes or primary `relational_h128`:**
     - Fine-tuned `concat_h256`: `M5 = 36.52% F1 / 29.02% AP` (highest single-seed `concat_h256` score: `M5 − M6 = +0.42 pp AP [p<0.001], +0.17 pp F1 [p=0.435]`; `M5 − M2 = +0.37 pp AP [p=0.007], +0.16 pp F1 [p=0.490]`; `M5 − M3 = +0.23 pp AP [p=0.188]`).
     - However, frozen `concat_h256` showed **zero `M5` edge** (`M5 = 33.58% / 26.23%` vs `M6 = 33.66% / 26.23%`, `M3 = 33.78% / 26.29%`), and primary `relational_h128` showed the opposite sign (`M5` trailing `M2`/`M3`/`M4` by `-0.23` to `-0.29 pp` AP). Under Section 12's decision rules, a single-seed, readout-specific `+0.2–0.4 pp` AP bump that disappears under the stronger relational readout and under frozen probes does **not** constitute consistent evidence that `M5` improves downstream causal relation identification.

### Synthesis of H5 and H2
Stage 8B reveals a sharper two-part picture:
1. **Why H5 is even deeper than participant-vs-edge selection:** Even when masking is coordinated on *actual directed causal edges* (`M5`) so `92.9%` of masked causal triggers keep a true causal partner visible, standard single-token MLM still only asks the model to reconstruct a masked surface word from **the entire 512-token context** (dominated by `75.1%` identical non-event targets and immediate local syntax). Without changing the training budget or objective, shifting which `~12.8%` of tokens are event targets alters Layer-6 representations by only `3.5%` relative L2 (`CKA = 0.9993`) across `M2–M6`.
2. **Why H2 (500-update budget) MUST NOT be dismissed yet (Section 12):** Because `M5` and `M6` only trained for `500` updates (`~5.3` passes over `2,988` windows, fixed-dev MLM CE still steadily decreasing at step 500 from `2.047 → 1.547`, and `M5` *did* cut exposure saturation 5× relative to `M3`: `7.58%` vs `38.84%`), we **cannot** conclude from 500-update results alone that longer intermediate MLM training is unnecessary. Testing longer matched MLM budgets (`1,500–3,000` updates) cleanly resolves **H2** in **Stage 9A**.
