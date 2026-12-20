# Stage 11 Experimental Protocol — Explicit Directional Relational Supervision

**Status:** Frozen after the 50-update training-side technical pilot, **before** main 3-seed training and downstream evaluation.  
**Evaluation Split:** Strictly `internal_dev` (`291` documents, `3,505` gold directed causal event pairs). **`held_out_eval` is strictly untouched and not even staged on the training workstation.**  
**Exploratory Disclosure:** Earlier project stages (`Stages 1–9B`) also informed design choices using `internal_dev`; therefore, Stage 11 is an exploratory follow-up study investigating the objective-mismatch hypothesis, **not** an independent confirmatory test.

---

## 1. Research Questions

- **RQ1 (Primary):** Does adding an explicit directional causal-relation auxiliary objective to intermediate MLM training (`M7`) improve event causality identification beyond generic event-aware MLM (`M2`)?
- **RQ2 (Control Specificity):** Does any benefit depend on true causal-relation labels (`M7`) rather than adding an auxiliary pairwise objective (`M8`, constrained shuffled-relation control)?
- **RQ3 (Frozen Geometry & Probing):** Does explicit relational supervision improve frozen encoder representations, independent Layer-6 linear probes (`A/B/C`), and participant-matched edge discrimination?
- **RQ4 (Supervision Regimes):** How does `M7` behave under (a) reduced downstream supervision (`10%`, `25%`) after full relational intermediate training, and (b) a strictly separated **annotation-budget-matched `25%` regime** (`M7_25pct`, `M8_25pct`) where intermediate auxiliary supervision uses **only** the same `656` training documents used in downstream training?
- **RQ5 (Directionality & Hard Negatives):** Does explicit relational supervision improve directional ranking accuracy and reduce Group-2 (both causal-participant) negative false positive rates?

---

## 2. Experimental Conditions (Locked 500-Update Schedule, Seeds `42, 137, 2026`)

All Stage 11 conditions share identical `distilroberta-base` initial weights, training documents (`2,622` docs, `2,988` windows, `L=512, O=0%`), data exposure order, exact `M2` generic event-trigger masking (`15%` MLM budget, `25%` shared event cap, `80/10/10` corruption), optimizer (`AdamW`), LR schedule (`lr_backbone = 5e-5`, `lr_aux_head = 2e-4`, `10%` linear warmup to `500` updates), effective batch size (`32` windows/update = `8 × 4`), and FP16 AMP (`init_scale=1024`).

1. **`M2` (Stage 11 Matched Reference, $\lambda = 0.0$):** Fresh MLM-only encoder trained in the exact Stage 11 pipeline/hardware environment (`neonmind`, RTX 4090), preserving historical Stage 5/9B `M2` untouched.
2. **`M7` (True Directional Relational Auxiliary, $\lambda = 1.0$):** Identical `M2` masking + directional auxiliary head trained on visible (non-MLM-target) complete trigger pairs using true MAVEN-ERE `train` causal annotations (`CAUSE` ∪ `PRECONDITION` = positive).
3. **`M8` (Controlled Shuffled-Relation Control, $\lambda = 1.0$):** Identical `M2` masking + identical auxiliary head architecture, initialization, $\lambda$, and supervision volume, using document-level constrained directed graph rewiring (preserving edge count, causal-participant overlap, directed degrees, forward bias, and sentence/word proximity while eliminating true-edge overlap).
4. **`M7_25pct` & `M8_25pct` (Annotation-Budget-Matched `25%` Regime, $\lambda = 1.0$):** Identical `100%` text for `M2` MLM, with auxiliary relational supervision strictly restricted to Stage 8A's stratified `draw0_25pct` (`656` documents, `seed=101`; `0` causal annotations from the remaining `75%` of documents).
5. **Contextual References (Historical Stage 9B `internal_dev`):** `M0`, `M3`, and `M5` included strictly as historical context, not substitutes for matched Stage 11 `M2`/`M8`.

---

## 3. Joint Architecture, Loss Normalization, and Pilot-Frozen $\lambda$

- **Shared Forward Pass:** One forward pass through `DistilRoBERTa-base` produces token hidden states $H \in \mathbb{R}^{B \times L \times 768}$.
- **MLM Loss:** $\mathcal{L}_{\text{MLM}} = \frac{1}{|T_{\text{MLM}}|} \sum_{t \in T_{\text{MLM}}} \text{CE}(\text{lm\_head}(H_t), y_t)$, exact across all 4 gradient-accumulation microbatches.
- **Auxiliary Directional Pair Head (`RelationalAuxHead`):** Mean-pools visible complete trigger spans to obtain $h_A, h_B \in \mathbb{R}^{768}$, forms $z_{AB} = [h_A; h_B; h_A - h_B; h_A \odot h_B] \in \mathbb{R}^{3072}$, and applies `Linear(3072, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1)`.
- **Normalized Weighted BCE:**
  $$\mathcal{L}_{\text{relation}} = \frac{\sum_{i=1}^{P} w_i \, \text{BCE}(s_i, y_i)}{\sum_{i=1}^{P} w_i}, \qquad w_i = \begin{cases} 4.0 & y_i = 1 \\ 1.0 & y_i = 0 \end{cases}$$
  strictly invariant to sampled pair count $P$ (`= ln 2` at zero logits).
- **Structured Visible Pair Sampling (`target_neg_per_pos = 4`, `max_pos = 24`, `max_pairs = 128`/window):** Per visible positive edge `(A -> B)`: `1` reversed-positive hard negative `(B -> A)` (strictly excluded if `(B -> A)` is also an annotated positive), up to `2` distance/sentence-scope-matched Group-2 causal-participant hard negatives, and `1` ordinary negative (with backfill to `4`).
- **Technical Pilot Result & Frozen $\lambda$ (`reports/stage11/pilot_diagnostics.json`):**
  - 50-update pilot on `M7` (`seed=42`) verified `0` non-finite AMP skips, smooth auxiliary convergence (`aux_bal_acc: 50.0% -> 73.0%`, `L_rel: 0.779 -> 0.543`), exact $\lambda = 0$ equivalence (`||∇_enc(0 · L_rel)|| = 0.0`), and `+25.98%` wall-time overhead (`6.52s` vs `5.17s` for 50 updates).
  - At provisional $\lambda = 0.5$, the mean encoder gradient norm ratio $\|\nabla_{\text{enc}}(\lambda \mathcal{L}_{\text{rel}})\| / \|\nabla_{\text{enc}}(\mathcal{L}_{\text{MLM}})\|$ was only `0.062` (`0.095` by step 50), below the `[0.15, 2.0]` balance band. Based strictly on training-side gradient diagnostics (zero `internal_dev` access), $\lambda$ was frozen to **`1.0`** (`projected step-50 ratio ≈ 0.19`) for all main Stage 11 runs (`M7`, `M8`, `M7_25pct`, `M8_25pct`).
- **Strict Head Discard:** The auxiliary head is discarded upon saving each intermediate checkpoint (`mlm_checkpoint_meta.json["aux_head_discarded"] = true`); every downstream classifier (`relational_h128`) and diagnostic linear probe (`A/B/C`) is independently and freshly initialized.

---

## 4. Downstream Evaluation and Statistical Analysis Plan

- **Readout:** Parameter-matched `relational_h128` (`frozen` and `finetuned` modes) under locked Stage 4/8A/9B hyperparameters.
- **Four Explicitly Separated Regimes:**
  1. `full_100pct` (`2,622` docs): `M2, M7, M8` (primary comparison).
  2. `reduced_25pct_after_full` (`656` docs, `draw0_25pct`): `M2, M7, M8` (explicitly labeled *reduced downstream supervision after full relational intermediate training*).
  3. `reduced_10pct_after_full` (`262` docs, `draw0_10pct`): `M2, M7, M8` (explicitly labeled *reduced downstream supervision after full relational intermediate training*).
  4. `budget_matched_25pct` (`656` docs, `draw0_25pct`): `M7_25pct, M8_25pct` vs `M2` at `25%` (genuinely annotation-budget-matched `25%` causal supervision).
- **Primary Contrasts (Holm-Bonferroni adjusted, $m=2$ per regime/mode/metric):** `M7 − M2` and `M7 − M8` (and `M7_25pct − M2`, `M7_25pct − M8_25pct` in the budget-matched regime), retaining unadjusted 2,000-resample paired document-bootstrap p-values and 95% CIs alongside 3-seed paired SDs.
- **Crucial Scope Caveat:** Because `M7` receives training causal annotations from the same MAVEN-ERE corpus used for downstream fine-tuning, any improvement may reflect prior supervised task exposure rather than general-purpose causal language understanding.
