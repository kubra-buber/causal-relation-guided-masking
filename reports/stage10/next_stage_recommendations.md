# Recommendations for Potential Future Work (Post-Stage 10)

**Status:** Stage 10 concludes the planned project scope. **Do not automatically start Stage 11.** The recommendations below are strictly advisory for a separate future follow-up study.

---

## 1. What Not to Pursue Further

Based on ten stages of controlled evidence (`Stages 1–10`), further iteration on **pure token-level MLM masking schedules** within MAVEN-ERE and DistilRoBERTa-base has low expected scientific return:
- Changing unary causal prioritization (`M3`), adding edge-aware independent-set partner visibility (`M5`), tuning the event-target cap (`15%–50%`), scaling updates `6×` (`500 → 3,000`), reducing downstream supervision (`10%`, `25%`), and upgrading the pair readout (`relational_h128`) all yielded zero consistent causal-masking gain on `internal_dev` and `held_out_eval`.
- Continuing to tweak masking heuristics inside pure unary MLM risks overfitting to noise.

---

## 2. Is an Auxiliary Relational Intermediate-Training Objective Worth Pursuing?

**Recommendation: Conditionally YES — as a cleanly separated future study (not an extension of pure MLM masking), with tempered expectations and strict controls.**

### Why it is scientifically justified
1. **Direct alignment with the primary surviving bottleneck (Objective Mismatch):** Pure MLM predicts masked surface tokens $P(x_i \mid x_{\setminus M})$ and never optimizes pairwise discrimination between true causal edges and co-occurring non-causal causal participants (`Group 2` negatives) or cause-vs-effect directionality. An explicit relational intermediate objective—such as **contrastive/pairwise causal-edge scoring, directional link prediction (`A -> B` vs `B -> A` vs `Group 2` hard negatives), or joint MLM + auxiliary pairwise causal loss**—directly targets the representational structure required downstream.
2. **Clear empirical headroom in frozen and long-range representations:** Stage 10 showed that `44.58%` (`4,213 / 9,451`) of reachable held-out gold edges are missed by all 21 fine-tuned models, cross-sentence recall is only `~32%`, `PRECONDITION` recall is `~36%`, and participant-matched AP plateaus around `~53%`.

### Why expectations must remain cautious (and why it could still yield modest or null gains)
1. **Same-corpus supervision overlap:** If the auxiliary relational objective is trained on the exact same `2,622` MAVEN-ERE `train` gold edges already used during supervised fine-tuning, end-to-end fine-tuning already optimizes pairwise binary cross-entropy on those exact edges (`+4.28 pp` F1 / `+3.93 pp` AP over frozen probes). Any gain from same-corpus intermediate relational training would have to come from better regularization, multi-task representation sharing (MLM + relational loss), or hard-negative mining (`Group 2` & reverse-direction negatives), rather than new information.
2. **Where an auxiliary relational objective has the highest upside:**
   - **External / silver-labeled discourse corpora** (e.g., distantly supervised causal connectives, EventStoryLine/Causal-TimeBank transfer, or LLM-annotated event graphs on larger Wikipedia/news corpora) paired with **zero-shot / low-resource (`10%–25%`) downstream transfer** where supervised fine-tuning cannot easily overwrite the pre-trained relational geometry.
   - **Explicit directional and discourse-aware architecture changes** (e.g., cross-sentence graph/document encoders, entity/coreference-aware pooling, or larger pretrained backbones such as `DeBERTa-v3-base/large` or `RoBERTa-large`) paired with calibrated threshold/loss objectives (e.g., focal loss or Group-2 hard-negative weighting) to directly attack the `PRECONDITION` and long-range cross-sentence bottlenecks identified in Stage 10.

### Minimum Experimental Safeguards If Pursued Later
If a future study tests an auxiliary relational objective:
1. Keep `M0` (no intermediate training), `M2` (pure generic event MLM), and a matched **shuffled-edge auxiliary control** (preserving graph degree and negative-sampling ratios) as mandatory baselines.
2. Clearly distinguish **in-domain same-corpus multi-task pre-training** from **external-corpus relational pre-training** so information-budget parity is never conflated.
3. Report both **frozen/low-resource (`10%–25%`)** and **full-data (`100%`)** downstream performance across at least `3–5` seeds, using **threshold-free AP and participant-matched AP** alongside locked-threshold F1.
4. Use a **fresh unseen evaluation split or benchmark** (e.g., EventStoryLine / Causal-TimeBank) rather than repeatedly reusing MAVEN-ERE `held_out_eval` now that Stage 10 has evaluated it.
