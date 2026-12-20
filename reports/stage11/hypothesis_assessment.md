# Stage 11 Hypothesis Assessment — Objective Mismatch vs. Same-Corpus Redundancy

**Evaluation Split:** `internal_dev` (`291` documents, exploratory follow-up; `held_out_eval` strictly untouched)  
**Pre-Registered Outcome Classification (Section 13):** **Outcome C** — *Explicit directional relational supervision consistently improves frozen encoder representations, independent Layer-6 directional linear probes, and reduced downstream supervision when trained on 100% of corpus relations, but yields **no improvement** under 100% end-to-end fine-tuning or strict annotation-budget-matched 25% fine-tuning.*

---

## 1. Point-by-Point Answers to Stage 11 Research Questions (RQ1–RQ5)

### RQ1 (Primary): Does adding an explicit directional causal-relation objective (`M7`) to intermediate generic event-masked MLM (`M2`) improve event causality identification?
- **Under 100% end-to-end fine-tuning (Primary endpoint): No.**  
  `M7` achieves `36.73 ± 0.03%` E2E F1 (`30.61 ± 0.58%` AP) versus `37.04 ± 0.15%` F1 (`30.87 ± 0.29%` AP) for `M2` (`M7 - M2 = -0.31 ± 0.17 pp` F1, `0/3` seeds positive, 95% doc-bootstrap CI `[-1.02, +0.36]`, `p_Holm = 0.358`; AP `-0.26 ± 0.82 pp`, `1/3`, `p_Holm = 0.690`).
- **Under frozen-encoder transfer (`100%` frozen `relational_h128`): Yes, strongly and reproducibly.**  
  `M7` achieves `36.04 ± 0.12%` F1 (`29.26 ± 0.03%` AP) versus `34.19 ± 0.45%` F1 (`27.47 ± 0.53%` AP) for `M2` (`M7 - M2 = +1.85 ± 0.33 pp` F1, `3/3` seeds positive, 95% CI `[+0.95, +2.74]`, `p_Holm < 0.001`; AP `+1.79 ± 0.52 pp`, `3/3`, `p_Holm < 0.001`).

### RQ2: Does the benefit depend on correct causal-relation labels (`M7`) rather than simply adding another pairwise auxiliary objective (`M8`)?
- **Crucial two-part decomposition on frozen encoders:**
  1. **Large non-causal structural/auxiliary-task component (`M8 - M2`):** Even with `0.00%` true causal edges (`0` true edges sampled across all 5 epochs), the constrained rewired control `M8` improves frozen performance over `M2` by **`+1.13 ± 0.23 pp` F1** (`3/3` seeds, `p < 0.001`) and **`+0.71 ± 0.08 pp` AP** (`3/3`, `p = 0.004`), accounting for **~61% of `M7`'s frozen F1 gain** and **~40% of its frozen AP gain** over `M2`. This shows that simply training the encoder to produce span-pooled pairwise representations sensitive to event-trigger proximity, participation, and discourse ordering (`M8` reaches `~67%` auxiliary balanced accuracy) already accounts for a substantial share of the frozen gain over pure token MLM.
  2. **Genuine, reproducible true-causal-label component (`M7 - M8`):** Beyond `M8`, true causal labels add a clean `3/3`-seed frozen increment of **`+0.71 ± 0.48 pp` F1** (95% CI `[+0.09, +1.32]`, `p_Holm = 0.029`), **`+1.08 ± 0.58 pp` AP** (95% CI `[+0.46, +1.64]`, `p_Holm < 0.001`), **`+1.49 pp` participant-matched AP** (`53.72%` vs `52.23%`), and **`+1.09 pp` frozen directional accuracy** (`94.15%` vs `93.06%`).
- **Under 100% fine-tuning:** Neither `M7` nor `M8` shows a statistically credible advantage over `M2` (`M8 - M2 = +0.13 ± 0.18 pp` F1, `p = 0.653`; `M7 - M8 = -0.44 ± 0.05 pp` F1, `0/3` seeds favoring `M7`, `p_Holm = 0.358`).

### RQ3: Does explicit relational supervision improve frozen encoder representations and participant-matched edge discrimination?
- **Yes — decisively across both frozen nonlinear readouts and newly initialized independent Layer-6 linear probes:**
  - **Frozen `relational_h128` participant-matched edge AP:** `M7 = 53.72%` vs `M8 = 52.23%` (`+1.49 pp`) vs `M2 = 50.98%` (`+2.74 pp`, `3/3` seeds).
  - **Independent Layer-6 Linear Probe B (participant-matched edge):** `M7` improves over `M2` (`34.88%` vs `33.56%` AP; `41.05%` vs `39.96%` F1; `84.95%` vs `84.07%` AUROC) and exceeds `M8` on F1 (`+0.63 pp`, `3/3`) and AUROC (`+0.61 pp`, `3/3`), though `M8` already captures most of the linear AP jump (`34.73%`).
  - **Independent Layer-6 Linear Probe C (reverse-direction discrimination):** `M7` achieves **`91.99 ± 0.03%`** directional ranking accuracy vs `90.93%` for `M8` (`+1.05 pp`, `3/3` seeds) and `90.85%` for `M2` (`+1.14 pp`, `3/3` seeds). Even `M7_25pct` achieves `91.32%` vs `90.67%` for `M8_25pct` (`+0.65 pp`, `3/3` seeds).
  - **Layer-6 representation shift (`representation_similarity.csv`):** `M7` alters Layer-6 causal-trigger representations dramatically (`Rel-L2 vs M0 = 59.19%`, `CKA = 0.935`), far more than `M8` (`30.26%`, `CKA = 0.975`) or pure MLM `M2` (`12.23%`, `CKA = 0.992`).

### RQ4: Is the auxiliary objective particularly useful when downstream supervision is limited?
- **Only when intermediate pre-training has access to *more* causal annotations than downstream training — NOT when the total annotation budget is held fixed.**
  - *Reduced downstream supervision after full (100%) relational pre-training:* At `10%` downstream data (`reduced_10pct_after_full`), `M7` beats `M2` by **`+2.41 pp` F1 / `+2.80 pp` AP** fine-tuned (`3/3` seeds, `p_Holm < 0.001`) and beats `M8` by **`+1.23 pp` F1 / `+1.56 pp` AP** (`p_Holm < 0.001`). At `25%` (`reduced_25pct_after_full`), fine-tuned `M7 - M2` narrows to `+0.64 pp` F1 (`p_Holm = 0.190`) / `+0.88 pp` AP (`p_Holm = 0.026`), while `M7` actually trails `M8` on AP (`-0.71 pp`, `p_Holm = 0.026`).
  - *Strict annotation-budget-matched `25%` regime (`budget_matched_25pct`, exact same `656` docs for aux and downstream):* Fine-tuned `M7_25pct` (`31.90%` F1 / `23.70%` AP) provides **zero advantage** over `M2` (`32.32%` / `23.76%`; diff `-0.42 pp` F1, `p_Holm = 0.412`) or `M8_25pct` (`32.34%` / `24.32%`; diff `-0.44 pp` F1, `0/3` seeds). Frozen `M7_25pct` shows positive mean gains (`+0.78 pp` F1 vs `M2`, `+0.41 pp` vs `M8_25pct`) on 2/3 seeds (`137, 2026`), offset by seed-42 instability (`-0.60 pp` vs `M2`, early-stopped at epoch 2).

### RQ5: Does relational supervision improve causal directionality and reduce false positives between causally participating but unrelated events (Group-2 FPR)?
- **Directionality: Yes in frozen encoders and linear probes; erased after fine-tuning.**  
  In frozen `relational_h128`, `M7` lifts directional ranking accuracy from `92.55%` (`M2`) and `93.06%` (`M8`) to **`94.15%`** and cuts reverse-direction FPR from `0.79%` (`M2`) to **`0.44%`**. Independent Probe C confirms `+1.05 pp` linear directional ranking accuracy over `M8` (`3/3` seeds). After 100% fine-tuning, however, `M7`'s directional accuracy (`94.02%`) and reverse FPR (`0.66%`) are slightly worse than both `M2` (`94.24%`, `0.43%`) and `M8` (`94.30%`, `0.31%`).
- **Group-2 negative FPR: No reduction in either mode.**  
  At dev-selected F1 thresholds, `M7`'s Group-2 FPR is `2.35%` frozen (vs `2.06%` `M2`, `2.35%` `M8`) and `2.95%` fine-tuned (vs `2.81%` `M2`, `2.30%` `M8`). Thus, `M7` improves frozen participant-matched **ranking** (PM-AP `+2.74 pp` vs `M2`, `+1.49 pp` vs `M8`), not precision/FPR at thresholded operating points—and after fine-tuning, `M8` achieves the lowest Group-2 FPR (`2.30%`) and highest PM-AP (`56.05%`).

---

## 2. Reassessing the Objective-Mismatch Explanation

Stage 11 produces a sharper, two-level revision of the objective-mismatch explanation left standing after Stage 10:

1. **Supported at the Pre-Trained Representation Level:** Pure token-level MLM (`M2`, `M3`, `M5`) barely alters Layer-6 relational geometry (`Rel-L2 vs M0 ≈ 12%`) and leaves frozen encoders at `34.1–34.2%` F1 and `~90.9%` Probe-C linear directional accuracy. Switching from token-masking guidance (`M3/M5`) to explicit directional pairwise supervision (`M7`) produces a `5×` larger Layer-6 representation shift (`59.2%` Rel-L2), lifts frozen F1 by **`+1.85 pp`** (`+0.71 pp` beyond the matched rewired control `M8`), and improves independent linear directional accuracy by **`+1.05 pp` beyond `M8`** across `3/3` seeds. This confirms that **token-level MLM was indeed a bottleneck for encoding directed relational structure in frozen representations.**
2. **Weakened as a Route to Better End-to-End Fine-Tuning on the Same Corpus (Supervision Redundancy + Representation Over-Specialization):** Once full fine-tuning is allowed to update the encoder directly with the **same** corpus's causal labels (`full_100pct` or `budget_matched_25pct`), `M2`, `M8`, and `M7` converge to the same fine-tuned ceiling—with `M7` actually trailing `M2` (`-0.31 pp`) and `M8` (`-0.44 pp`) on `0/3` seeds. Two mechanisms plausibly explain this:
   - **Same-corpus supervision redundancy:** End-to-end fine-tuning already applies the exact `relational_h128` directional causal objective directly to all `100%` of training edges (including the `~58%` of mentions excluded by `M7`'s visibility filter). Pre-training with a noisy, mask-filtered version of the same labels adds no new target-domain information when the annotation budget is matched.
   - **Mild pre-training over-specialization:** `M7` reaches `~83%` auxiliary train balanced accuracy and moves Layer-6 weights `59.2%` Rel-L2 away from `M0` (with higher MLM CE and earlier downstream fine-tuning stopping: epochs `6/5/4` vs `6/6/5` for `M2`), which may slightly narrow representation plasticity during subsequent end-to-end adaptation.
3. **Important Caveat on Same-Corpus Exposure:** Because `M7`'s frozen and `reduced_10pct_after_full` gains come from pre-exposing the encoder to MAVEN-ERE's own training causal annotations, Stage 11 **does not prove** that `M7` acquires general-purpose or cross-domain causal reasoning. Testing whether `M7`'s frozen/probe gains transfer to an unseen corpus requires an external benchmark (assessed in `next_stage_recommendations.md`).
