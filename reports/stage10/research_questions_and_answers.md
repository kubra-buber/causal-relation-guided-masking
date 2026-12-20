# Research Questions and Evidence-Based Answers (Stages 1–10)

All held-out metrics below come from the locked Stage 10 evaluation on `held_out_eval` (`710` documents, `419,552` directed event-pair candidates, `9,698` gold causal pairs, `84` locked checkpoints, `3` training seeds `42, 137, 2026`).

---

## Primary Research Question

**Q0. Does causal-relation-guided masking improve downstream event causality identification beyond generic event-aware masking under matched training data and masking budgets?**

**Answer: No.** On untouched `held_out_eval` under the primary fine-tuned `relational_h128` setting, neither causal-participant masking (`M3`: `36.49 ± 0.53%` E2E F1, `29.45 ± 0.37%` E2E AP) nor actual causal-pair independent-set masking (`M5`: `36.74 ± 0.18%` F1, `29.56 ± 0.16%` AP) outperforms generic event masking (`M2`: `36.78 ± 0.23%` F1, `29.56 ± 0.17%` AP) or matched shuffled controls (`M4`: `36.95 ± 0.17%` F1, `29.45 ± 0.27%` AP; `M6`: `36.89 ± 0.28%` F1, `29.63 ± 0.06%` AP). All four primary masking-specific paired contrasts have negative point estimates (`M3 - M2 = -0.29 pp` F1 / `-0.12 pp` AP; `M3 - M4 = -0.46 pp` F1 / `-0.01 pp` AP; `M5 - M2 = -0.04 pp` F1 / `-0.01 pp` AP; `M5 - M6 = -0.15 pp` F1 / `-0.07 pp` AP), with zero significant positive effects before or after Holm-Bonferroni correction.

---

## Detailed Sub-Questions

**Q1. Did the Stage 9B multi-seed development conclusions reproduce on `held_out_eval`?**  
**Yes.** The core Stage 9B conclusion—no reproducible downstream advantage for causal-guided masking (`M3` or `M5`)—reproduced across both fine-tuned and frozen modes and both readouts. Furthermore, Stage 9B's small, non-significant `M5 - M6` development AP lead (`+0.27 ± 0.26 pp`, `p = 0.165`) disappeared on held-out data (`-0.07 ± 0.17 pp`, `p = 0.506`, `p_Holm = 1.000`).

**Q2. Does causal-participant masking (`M3`) outperform generic event masking (`M2`) or its shuffled control (`M4`)?**  
**No.** In primary fine-tuned `relational_h128`, `M3` trails `M2` on `3/3` seeds in F1 (`-0.29 ± 0.30 pp`, `p_Holm = 0.207`) and on `2/3` seeds in AP (`-0.12 ± 0.34 pp`, `p_Holm = 1.000`), and trails `M4` in F1 (`-0.46 ± 0.43 pp`, `p = 0.018`, `p_Holm = 0.072`) with flat AP (`-0.01 ± 0.10 pp`, `p_Holm = 1.000`). In frozen `relational_h128`, `M3` also trails `M2` (`-0.08 pp`, `p_Holm = 0.348`) and `M4` (`-0.02 pp`, `p_Holm = 1.000`) in threshold-free AP.

**Q3. Does actual causal-pair-guided independent-set masking (`M5`) outperform `M2`, `M3`, or its matched shuffled-edge control (`M6`)?**  
**No.** Despite raising post-corruption causal partner visibility to `92.89%` (`vs 66.89%` in `M6` and `38.91%` in `M3`) and cutting co-masked true causal edges from `55.13%` (`M3`) to `3.87%`, `M5` yields no held-out downstream benefit over `M2` (`-0.04 pp` F1 / `-0.01 pp` AP, `p_Holm = 0.757 / 1.000`) or `M6` (`-0.15 pp` F1 / `-0.07 pp` AP, `p_Holm = 0.554 / 1.000`), and shows only a small, noisy edge over `M3` (`+0.25 ± 0.58 pp` F1, `p = 0.085`; `+0.11 ± 0.35 pp` AP, `p = 0.240`).

**Q4. Does intermediate MLM or generic event masking (`M2`) offer a reliable advantage over `M0` or random MLM (`M1`)?**  
**In frozen probes, yes; after end-to-end fine-tuning, no.**
- **Frozen `relational_h128`:** `M1 - M0 = +0.96 ± 0.12 pp` AP (`p < 0.001`), `M2 - M0 = +1.16 ± 0.09 pp` AP (`p < 0.001`), and `M2 - M1 = +0.21 ± 0.20 pp` AP (`3/3` seeds > 0, `p = 0.009`).
- **Frozen `concat_h256`:** `M1 - M0 = +1.06 ± 0.11 pp` AP (`p < 0.001`), `M2 - M0 = +1.21 ± 0.15 pp` AP (`p < 0.001`), and `M2 - M1 = +0.42 ± 0.06 pp` F1 (`p = 0.004`) / `+0.14 ± 0.04 pp` AP (`p = 0.031`, `3/3` seeds in both).
- **Fine-tuned `relational_h128`:** Full fine-tuning erases these gains (`M1 - M0 = -0.01 pp` F1 / `-0.14 pp` AP; `M2 - M1 = -0.08 pp` F1 / `+0.06 pp` AP; `M2 - M0 = -0.09 pp` F1 / `-0.08 pp` AP; all `p ≥ 0.400`).

**Q5. Does the parameter-matched relational readout (`relational_h128`) consistently improve held-out performance over `concat_h256`?**  
**Yes, strongly and uniformly across all 7 conditions.** Mean held-out gains of `relational_h128` over `concat_h256` are **`+1.19 pp` E2E F1** and **`+1.22 pp` E2E AP** in fine-tuning (`+0.55 pp` F1 / `+0.72 pp` AP in frozen probes), plus `+1.94 pp` in participant-matched edge AP.

**Q6. Do reproducible causal-trigger MLM reconstruction gains translate into held-out causal relation identification?**  
**No.** Across `M2–M6`, Stage 9B's reproducible causal-trigger MLM reconstruction improvements (`M5` highest at `61.0%` 3-seed mean causal accuracy vs `59.5%` for `M6`) do not correlate positively with held-out fine-tuned E2E F1 or frozen E2E AP (`Figure 7`), nor do they improve participant-matched edge AP (`M5 = 52.69%` vs `M6 = 53.17%`, `M2 = 53.19%`).

**Q7. How large are the observed masking-policy effects relative to training-seed variability?**  
**Comparable to or smaller than seed variability.** In primary fine-tuned `relational_h128`, the 3-seed paired SDs of the four primary contrasts (`0.30–0.44 pp` F1, `0.10–0.34 pp` AP) are as large as or larger than the mean differences (`-0.04` to `-0.46 pp` F1, `-0.01` to `-0.12 pp` AP).

**Q8. What dominates downstream errors on `held_out_eval`?**  
Errors are overwhelmingly **shared across all models**: `4,213 / 9,451` reachable gold causal pairs (`44.58%`) are missed by all `21/21` primary checkpoints (`7 conditions × 3 seeds`), and `3,366` negatives are predicted positive by all `21/21`. Recall is sharply lower for `PRECONDITION` (`~36%`) than `CAUSE` (`~63%`), for cross-sentence (`~32%`) than intra-sentence (`~56%`) pairs, for distant pairs (`61+ words: ~32%` vs `0–15 words: ~52%`), and for backward-order pairs (`~27%` vs forward `~42%`). Normalized negative FPR rises with endpoint causal participation (`Group 0 ~1.3% < Group 1 ~1.9% < Group 2 ~2.4%`) identically across masking policies.
