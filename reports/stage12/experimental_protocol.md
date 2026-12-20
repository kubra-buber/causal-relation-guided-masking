# Stage 12 — Pre-Registered Experimental Protocol (Locked Prior to Comparative ESL Evaluation)

**Date Locked:** 2026-12-18  
**Target Benchmark:** EventStoryLine v0.9 (`tommasoc80/EventStoryLine`, archive SHA-256 `3b641362038d6378c222697f77b3376cda23a608c143479ca373b55e01998cbe`, CC BY 3.0)  
**Source Encoders:** Strictly frozen, unmodified checkpoints from Stages 9B & 11 (`27/27` SHA-256 verified, `0` `aux_head` keys)  
**MAVEN-ERE `held_out_eval` Access:** Strictly prohibited (`maven_held_out_eval_accessed: false`)

---

## 1. Objective & Research Questions

Stage 12 is the **final experimental stage** of the project. Its objective is to test whether the intermediate encoder representations learned on MAVEN-ERE—specifically Stage 11's explicit directional causal-relation auxiliary objective (`M7`) versus its matched MLM baseline (`M2-S11`) and constrained rewired control (`M8`), as well as Stages 5–10's pure causal masking policies (`M3`, `M5`) versus their matched controls (`M2-S9B`, `M4`, `M6`)—**transfer out-of-distribution** to an independent news event-causality benchmark (**EventStoryLine v0.9**), eliminating Stage 11's same-corpus annotation exposure confound.

- **RQ1:** Does explicit causal-relation auxiliary supervision (`M7`) improve cross-corpus frozen encoder transfer?
- **RQ2:** Does `M7` outperform both `M2-S11` and the rewired relational control `M8` on EventStoryLine?
- **RQ3:** Does any frozen encoder advantage persist after full end-to-end fine-tuning on ESL?
- **RQ4:** Do the original causal masking methods (`M3`, `M5`) provide any external transfer advantage over `M2-S9B`, `M4`, and `M6`?
- **RQ5:** Are any observed effects specific to intra-sentence relations, cross-sentence relations, participant-matched discrimination, rare/OOV triggers, or causal directionality?

---

## 2. Locked Dataset, Split, and Overlap Rules

- **Version:** EventStoryLine **v0.9** (`annotated_data/v0.9` + `evaluation_format/full_corpus/v0.9/event_mentions_extended`), chosen because it is the canonical ECI benchmark (Caselli & Vossen 2017; Gao et al. NAACL 2019; Phu & Nguyen NAACL 2021; Cao et al. ACL 2021) with `0` missing token anchors (`5,334` mentions, `5,625` extended causal pairs: `1,770` intra, `3,855` cross) vs. `82`/`106` broken anchors in v1.0/v1.5.
- **Topic-Disjoint 5-Fold CV + Fixed Dev (`reports/stage12/split_manifest.json`):**
  - **Fixed Development Topics:** `['37', '41']` (`25` docs, `556` gold causal pairs) — used exclusively for early stopping, checkpoint selection, and F1 threshold selection.
  - **5 Test Folds (20 CV topics sorted numerically, 4 unseen topics per fold):**
    - Fold 0: `['1', '3', '4', '5']` (`52` docs, `1,037` gold)
    - Fold 1: `['7', '8', '12', '13']` (`44` docs, `1,026` gold)
    - Fold 2: `['14', '16', '18', '19']` (`44` docs, `1,133` gold)
    - Fold 3: `['20', '22', '23', '24']` (`47` docs, `923` gold)
    - Fold 4: `['30', '32', '33', '35']` (`46` docs, `950` gold)
  - Test topics are strictly excluded from training, class-weight calculation, checkpoint selection, and threshold tuning.
- **Overlap Audit (`reports/stage12/overlap_audit.json`):** Against MAVEN-ERE `train` (`2,622` docs), ESL has `0` exact text matches and `0` near-duplicates (`max 8-gram Jaccard = 0.0045`), so `0` ESL documents are removed under the pre-registered duplicate rule (`Jaccard >= 0.20`).

---

## 3. Locked Experiment Matrix (Full 9-Condition Matrix: 270 Runs)

Based on the dev-only `M0` technical pilot and available `2 × RTX 4090` compute, we commit upfront to executing **BOTH** the Primary and Secondary matrices in full across all 3 seeds (`42, 137, 2026`), all 5 folds (`0..4`), and both regimes (`frozen` [primary], `finetuned` [secondary]):

1. **Primary Transfer Matrix (`4 × 3 × 5 × 2 = 120` runs):** `M0`, `M2-S11`, `M7`, `M8` (Stage 11 full-corpus 500-update encoders; `aux_head` verified absent).
2. **Secondary Original-Masking Matrix (`5 × 3 × 5 × 2 = 150` runs):** `M2-S9B`, `M3`, `M4`, `M5`, `M6` (Stage 9B dedicated 500-update encoders; strictly paired against `M2-S9B`, never interchanged with `M2-S11`).

---

## 4. Locked Model, Symmetric Scoring, and Optimization Settings

- **Architecture:** DistilRoBERTa-base encoder + exact per-mention `subword_indices` mean pooling (handling all `30` discontinuous spans explicitly) + freshly initialized `relational_h128` MLP (`z_AB = [h_A; h_B; h_A - h_B; h_A * h_B]`, `Linear(3072,128) -> GELU -> Dropout(0.1) -> Linear(128,1)`).
- **Primary Undirected Symmetric Score:** $s_{\text{undir}}(\{A, B\}) = \frac{1}{2}(f_\theta(h_A, h_B) + f_\theta(h_B, h_A))$ — strictly symmetric with zero extra parameters.
- **Paired Initialization Parity:** Deterministic seed `seed * 100 + fold` initializes identical `pair_head` weights and identical batch order across all 9 conditions within each `(mode, seed, fold)`.
- **Common Optimization Settings (Locked from Dev-Only `M0` Pilot):**
  - Training-fold-only positive class weight: `pos_weight = sqrt(N_neg_train_fold / N_pos_train_fold)` (`~3.28–3.40`, selected over `10.0` on `M0` dev Topics `37, 41` where it improved `M0` frozen dev F1 `36.14% -> 38.48%` and fine-tuned dev F1 `31.09% -> 33.28%`).
  - **Frozen (Primary):** `batch_size = 8`, `lr_head = 1e-3`, `weight_decay = 0.01`, linear warmup `10%`, `epochs = 15`, early stopping patience `4`.
  - **Fine-Tuned (Secondary):** `microbatch_size = 4`, `grad_accum_steps = 2`, `lr_encoder = 2e-5`, `lr_head = 5e-4` (selected on `M0` dev pilot where it lifted `M0` fine-tuned dev F1 from `33.28%` to `40.15%`, cleanly exceeding frozen `38.48%`), `weight_decay = 0.01`, linear warmup `10%`, `epochs = 12`, early stopping patience `3`, FP16 AMP.
  - **Threshold Selection:** Grid `[0.10, 0.94]` step `0.02` maximizing End-to-End F1 strictly on Dev Topics `37, 41`.

---

## 5. Locked Metrics, Statistical Comparisons, and Diagnostics

- **Primary Metric:** Pooled out-of-fold (micro) **End-to-End Positive-Class F1** across all `20` unseen CV test topics (`233` docs), counting all cross-window unreachable gold pairs as false negatives. Candidate-Restricted F1/AP and per-fold means are reported separately.
- **Primary Comparisons (Frozen Encoder Mode, Holm–Bonferroni Adjusted, $m = 2$):**
  - `M7 - M2-S11`
  - `M7 - M8`
- **Secondary & Masking Comparisons:** `M8 - M2-S11`, `M7 - M0`, `M2-S11 - M0` (frozen & fine-tuned); `M7 - M2-S11` & `M7 - M8` (fine-tuned); `M3 - M2-S9B`, `M3 - M4`, `M5 - M2-S9B`, `M5 - M6`, `M5 - M3` (frozen & fine-tuned).
- **Bootstrap Inference:** Exact paired **topic-level** cluster bootstrap (`2,000` resamples over the `20` unseen test topics using identical resampled topics across models and seeds), supplemented by paired **document-level** bootstrap (`233` docs) strictly as a sensitivity analysis.
- **Independent Directional & Mechanistic Diagnostics:** 5-fold OOF independent Layer-6 linear probes on ESL — Probe A (causal participation), Probe B (participant-matched undirected edge), and **Probe C (directional `cause -> effect` vs. `effect -> cause` discrimination on the `5,602` directed `PRECONDITION`/`FALLING_ACTION` pairs)**.
