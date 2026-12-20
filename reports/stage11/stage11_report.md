# Stage 11 Report — Explicit Directional Relational Supervision as an Auxiliary Intermediate Pre-training Objective

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training (Follow-up Study)  
**Evaluation Split:** `internal_dev` (`291` documents, `3,505` gold directed causal event pairs, `172,051` candidate event pairs)  
**Held-Out Access Status:** `held_out_eval` **strictly untouched** (`held_out_eval_accessed: false`)  
**Scope Notice:** Because earlier project stages (Stages 1–9B) also evaluated and informed design decisions on `internal_dev`, Stage 11 is an **exploratory follow-up mechanistic study**, not an independent confirmatory test. All Stage 1–10 checkpoints, metrics, and locked held-out conclusions remain strictly preserved and unmodified.

---

## 1. Executive Summary

Stages 1–10 established on both three-seed development and locked held-out (`710` documents) evaluations that pure token-level causal masking (`M3`, `M5`) yields no consistent downstream event causality identification (ECI) advantage over generic event-trigger masking (`M2`) or matched shuffled controls (`M4`, `M6`). The leading surviving explanation was **objective mismatch**: predicting masked trigger tokens does not directly supervise directed pairwise causal-edge discrimination or causal directionality.

Stage 11 tests this explanation directly by augmenting generic event-masked intermediate MLM (`M2`) with an explicit directional event-pair binary classification auxiliary loss (`M7`, true training causal edges) and a structurally constrained rewired-graph control (`M8`, `0.00%` true causal edges), keeping the DistilRoBERTa-base backbone, MLM masking streams, data order, optimizer, and 500-update schedule **byte-for-byte identical** across all conditions within each seed (`42, 137, 2026`). After intermediate pre-training, the auxiliary head is **strictly discarded**, and freshly initialized downstream `relational_h128` classifiers (`concat(h_A, h_B, h_A - h_B, h_A * h_B) -> Linear(3072,128) -> GELU -> Dropout(0.1) -> Linear(128,1)`) and independent Layer-6 linear probes (`A/B/C`) are evaluated across four strictly separated downstream supervision regimes:

1. **Primary 100% full supervision** (`full_100pct`, `M2 / M7 / M8`, frozen & fine-tuned).
2. **Reduced downstream supervision after full-corpus relational intermediate pre-training** (`reduced_25pct_after_full`, `reduced_10pct_after_full`, `M2 / M7 / M8`, frozen & fine-tuned).
3. **Annotation-budget-matched 25% supervision** (`budget_matched_25pct`, `M7_25pct / M8_25pct` vs `M2 @ 25%`, where intermediate relational supervision is strictly isolated to the exact same `25%` (`656`) training documents used downstream).

### Headline Findings (Outcome C — Representation Gain Erased by Matched Fine-Tuning)

1. **All fairness invariants passed (`fairness_audit.json`):** `15/15` intermediate training runs and `66/66` downstream evaluations completed with `0` skipped AMP updates, byte-identical MLM masks/inputs/labels across all 5 conditions per seed, identical `aux_head` initialization across `M7/M8`, verified `aux_head` discard on encoder export, and identical independent downstream `pair_head` initialization within every `(regime, mode, seed)` group.
2. **Primary 100% Fine-Tuned (`full_100pct`, `finetuned`):** Explicit relational pre-training provides **no advantage** over `M2` or `M8` once the encoder is fine-tuned end-to-end on 100% of the same training corpus:
   - `M2`: **37.04 ± 0.15% F1**, **30.87 ± 0.29% AP**
   - `M7` (True Aux): **36.73 ± 0.03% F1**, **30.61 ± 0.58% AP**
   - `M8` (Rewired Aux): **37.17 ± 0.03% F1**, **30.88 ± 0.41% AP**
   - Paired contrasts (2,000 seed-averaged document resamples): `M7 - M2 = -0.31 ± 0.17 pp F1` (`0/3` seeds positive, 95% CI `[-1.02, +0.36]`, `p_Holm = 0.358`); `M7 - M8 = -0.44 ± 0.05 pp F1` (`0/3` seeds positive, 95% CI `[-1.08, +0.19]`, `p_Holm = 0.358`).
3. **Frozen Encoder & Independent Linear Probes (`full_100pct`, `frozen` + Layer-6 Probes):** `M7` delivers a **large, consistent `3/3`-seed representation improvement** over both `M2` and `M8`, and the `M8` control cleanly decomposes it into two distinct mechanisms:
   - `M7` frozen: **36.04 ± 0.12% F1**, **29.26 ± 0.03% AP**, **53.72% PM-AP**, **94.15% DirAcc**
   - `M8` frozen: **35.33 ± 0.59% F1**, **28.18 ± 0.59% AP**, **52.23% PM-AP**, **93.06% DirAcc**
   - `M2` frozen: **34.19 ± 0.45% F1**, **27.47 ± 0.53% AP**, **50.98% PM-AP**, **92.55% DirAcc**
   - **Decomposition:** `M8 - M2 = +1.13 ± 0.23 pp F1` (`3/3`, `p < 0.001`) and `+0.71 ± 0.08 pp AP` (`3/3`, `p = 0.004`) — meaning roughly **61% of M7's frozen F1 gain (`+1.13 / +1.85 pp`)** comes from generic pairwise span-level auxiliary training alone (even with `0%` true causal edges). The remaining **true-label causal increment `M7 - M8`** is still robust and reproducible across all 3 seeds: **+0.71 ± 0.48 pp F1** (`p_Holm = 0.029`, 3/3 seeds), **+1.08 ± 0.58 pp AP** (`p_Holm < 0.001`, 3/3 seeds), **+1.49 pp PM-AP**, **+1.09 pp frozen DirAcc**, and **+1.05 pp** on independent linear **Probe C** directionality (`91.99%` vs `90.93%`, `3/3` seeds).
4. **Critical Separation of Supervision Regimes (`reduced_10pct_after_full` vs `budget_matched_25pct`):**
   - When `M7` receives **100%** of training causal labels during intermediate training and downstream fine-tuning sees only **10%** (`reduced_10pct_after_full`), `M7` beats `M2` by **+2.41 ± 2.03 pp F1** (`3/3`, `p_Holm < 0.001`) and `M8` by **+1.23 ± 1.78 pp F1** (`2/3`, `p_Holm < 0.001`; AP `+1.56 pp`, `3/3`, `p_Holm < 0.001`).
   - However, when intermediate relational supervision is strictly restricted to the **exact same 25% training documents** used downstream (`budget_matched_25pct`), fine-tuned `M7_25pct` shows **no advantage** over `M2` (**−0.42 ± 0.58 pp F1**, `1/3`, `p_Holm = 0.412`) or `M8_25pct` (**−0.44 ± 0.69 pp F1**, `0/3`, `p_Holm = 0.412`), and frozen `M7_25pct` shows high seed variance (`+0.78 ± 1.23 pp` F1 vs `M2`, `2/3`, `p_Holm = 0.150`).
   - **Scientific conclusion:** Explicit relational supervision **does** directly fix token-MLM's inability to encode directed causal structure in frozen encoder representations (partially supporting the objective-mismatch hypothesis at the representation level), **but** when downstream fine-tuning has direct access to the exact same annotated corpus, intermediate relational pre-training is redundant—and slightly over-specializes Layer-6 representations (`Rel-L2 vs M0 = 59.2%` vs `12.2%` for `M2`).

---

## 2. Joint Architecture, Loss Definition, and Frozen $\lambda$ Pilot

### 2.1 Architecture and Information Flow

![Stage 11 Joint Architecture](figures/fig1_joint_architecture_flow.png)

*Figure 1: Joint intermediate training architecture (`fig1_joint_architecture_flow`). Both objectives share a single DistilRoBERTa-base forward pass over M2-masked 512-token windows. Only the encoder is exported for downstream evaluation; the auxiliary relational head is strictly discarded.*

- **Backbone:** `distilroberta-base` (`6` Transformer layers, `hidden_size = 768`).
- **Shared Forward Pass:** Each window undergoes exact `M2` generic event-trigger masking (`15%` total MLM budget, shared `25%` event budget cap, complete trigger spans, 80/10/10 corruption). Hidden states $H \in \mathbb{R}^{B \times L \times 768}$ feed two branches simultaneously:
  1. **MLM Branch (`lm_head`):** Exact token-normalized cross-entropy $\mathcal{L}_{\text{MLM}} = \frac{1}{T_{\text{accum}}} \sum_{t \in \mathcal{M}} \text{CE}(\text{logits}_t, y_t)$ summed across all 4 gradient-accumulation microbatches (`effective batch = 16` windows).
  2. **Auxiliary Directional Relational Branch (`RelationalAuxHead`):** Mean-pools $H$ over complete **visible** (non-MLM-selected) trigger spans to form $h_A, h_B \in \mathbb{R}^{768}$, constructs the directional pair feature $z_{AB} = [h_A; h_B; h_A - h_B; h_A \odot h_B] \in \mathbb{R}^{3072}$, and scores it via `Linear(3072, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1)` (`393,473` parameters, initialized identically for `M7`/`M8` per seed and discarded prior to downstream evaluation).
- **Normalized Weighted Relational Loss:** To ensure $\mathcal{L}_{\text{relation}}$ is strictly invariant to the number of sampled pairs per microbatch and per accumulation step, we compute exact weight-normalized binary cross-entropy across the entire accumulation group:

$$\mathcal{L}_{\text{relation}} = \frac{\sum_{i=1}^{P_{\text{accum}}} w_i \, \text{BCE}_{\text{logits}}(s_i, y_i)}{\sum_{i=1}^{P_{\text{accum}}} w_i}, \qquad w_i = \begin{cases} w_{\text{pos}} = 4.0 & \text{if } y_i = 1, \\ 1.0 & \text{if } y_i = 0, \end{cases}$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{MLM}} + \lambda \, \mathcal{L}_{\text{relation}}.$$

- **Locked 500-Update Schedule:** Exact Stage 5/8B/9B schedule (`AdamW`, `lr = 5e-5` backbone / `1e-4` aux head, `weight_decay = 0.01`, linear warmup `10%`, `max_grad_norm = 1.0`, FP16 AMP, `500` successful optimizer updates). Unit tests verify exact $\lambda = 0$ equivalence to pure MLM and nonzero auxiliary gradients into all encoder layers.

### 2.2 Technical Pilot and Pre-Experiment Freeze of $\lambda = 1.0$

Before any full training run, we ran a 50-update technical pilot on seed 42 (`reports/stage11/pilot_diagnostics.json`) using provisional $\lambda = 0.5$:

| Pilot Diagnostic | Value (Seed 42, 50 Updates) |
|---|---|
| $\lambda = 0$ check (`enc_grad_norm_rel_scaled`) | `0.000000` (exact MLM recovery verified) |
| Initial $\lambda$-scan ratio ($\lambda = 0.25 / 0.5 / 1.0$) | `0.0102` / `0.0204` / `0.0408` |
| Provisional $\lambda = 0.5$ mean grad ratio (updates 1–50) | `0.0620` (update 50: `0.0947`) |
| Provisional $\lambda = 0.5$ grad cosine (MLM vs Rel) | `-0.0785` to `+0.0781` (near-orthogonal) |
| Aux head train balanced accuracy (step 1 → 25 → 50) | `50.0%` → `66.6%` → `73.0%` |
| AMP non-finite skips | `0` |
| Pilot runtime (`M7` vs `M2`) | `6.52s` vs `5.17s` (`+25.98%` wall overhead) |
| Peak GPU VRAM (`M7` vs `M2`) | `2,930 MB` vs `2,939 MB` (identical footprint) |
| **Frozen $\lambda$ for all main runs** | **`1.0`** (selected strictly on training gradient balance; projected step-50 ratio `~0.19`) |

---

## 3. Pair-Sampling Audit, Visibility Filter, and M8 Constrained Rewiring

![Pair Composition and M8 Rewiring Audit](figures/fig2_pair_composition_and_control.png)

*Figure 2: Sampled relational pair pools (`A`), M7 vs M8 structural matching (`B`), and impact of the visible-trigger filter (`C`) (`fig2_pair_composition_and_control`).*

### 3.1 Visibility Filter and Sampled Pair Composition (`reports/stage11/pair_sampling_audit.json`)

To share a single forward pass without modifying `M2`'s MLM masks, auxiliary supervision uses only complete mentions whose tokens are **not** selected as MLM targets in that exposure:

- **Visibility filter effect (seed 42, exposure 0):** Out of `66,740` complete in-window mentions (`6` truncated), `29,919` (`44.83%`) are MLM-selected and excluded from auxiliary pooling on exposure 0. Across `47,129` all-mention in-window positive pairs, `16,291` (`34.57%`) have both endpoints visible; after per-window capping (`max 32` positives/window, `4:1` neg:pos hard-negative mix: `1×` non-reciprocal reversed positive + `2×` Group-2 participant-matched hard negatives + `1×` ordinary negatives), `13,576` positives are retained (`41.54%` of the `32,683` all-mention cap).
- **Distributional shift from visibility filtering:** Within-sentence share shifts modestly from `31.79%` → `28.62%`, `CAUSE` share from `22.40%` → `27.03%`, and mean token distance from `79.39` → `89.19` subwords. Because `M2` resamples event masks independently across epochs, **5-epoch unique eligible causal-edge coverage reaches `76.99%`–`77.58%`** (mean `2.72–2.74` exposures per supervised edge).
- **Sampled M7 pool balance (seed 42, exposure 0):** `13,576` positives (`3,669` `CAUSE` [27.0%] + `9,907` `PRECONDITION` [73.0%]), `13,576` reversed-positive hard negatives (`rev_neg`, strictly excluding any annotated reciprocal positive), `26,024` Group-2 participant-matched hard negatives (`g2_hard_neg`), and `14,288` ordinary negatives (`ord_neg`); exact ratio `3.969 : 1` neg:pos; matched positive vs negative mean token distance (`89.19` vs `89.35`) and sentence distance (`3.17` vs `3.27`).

### 3.2 Constrained M8 Rewiring Audit and Residual Structural Differences

`M8` rewires each document's directed causal graph using degree-and-proximity-constrained 2-edge swaps plus proximity-weighted reassignment (`src/stage11_relational.py`) while forbidding any accidental overlap with true causal edges:

| Structural Audit Metric (3-Seed Summary) | `M7` (True Causal) | `M8` (Rewired Control) | Assessment |
|---|---|---|---|
| Document-level directed edge count | `32,811` | `32,811` (all 3 seeds) | Exact match |
| Accidental true causal edge overlap (doc graph) | `100%` | **`0 / 32,811` (`0.00%`)** | Zero leakage across all 3 seeds |
| True causal edges sampled over 5 MLM epochs | `~72,921` | **`0`** (all 3 seeds) | Strictly zero true-edge supervision |
| Document within-sentence edge share | `37.62%` | **`38.19%–38.21%`** | Tightly matched (`+0.58 pp`) |
| Document word distance (mean / median / p90) | `62.8 / 27 / 171` | **`63.3 / 29 / 168–169`** | Tightly matched |
| Sampled Exposure-0 neg:pos ratio | `3.97–3.98` | `3.98–3.99` | Tightly matched |
| Sampled Exposure-0 within-sent pos / neg share | `27.9–28.6%` / `21.7–22.0%` | `29.2–30.5%` / `22.4–23.0%` | Tightly matched (`+1.5 pp`) |
| **Residual mismatch:** Causal-participant Jaccard | `1.000` | `0.872–0.873` | High participant overlap retained |
| **Residual mismatch:** Out-degree / In-degree TV dist | `0.000` / `0.000` | `0.359–0.362` / `0.124` | Documented structural residual |
| **Residual mismatch:** Sampled pos forward-order share | `81.6–82.3%` | `65.0–66.2%` | True causes precede effects more often |
| **Residual mismatch:** Accidental reverse-edge overlap | `0.0%` | `10.00–10.02%` | Expected under local proximity rewiring |

*Honest methodological note:* As required, we report all residual differences transparently. In particular, `M8`'s preserved participant overlap (`0.873` Jaccard), proximity matching (`38.2%` within-sentence), and `65%` forward-order bias give `M8`'s auxiliary head learnable non-causal structure (converging to `~67%` balanced train accuracy, Figure 3C), which directly explains why `M8` improves frozen representations over `M2` despite zero true causal edges.

### 3.3 Real-Data Examples from Stage 11 Auxiliary Pair Sampling (`pair_sampling_audit.json`)

1. **Positive Causal Edge (`M7`, `PRECONDITION`, cross-sentence, 34 subwords):**  
   *Triggers:* **`died`** $\rightarrow$ **`announced`** (`doc_id: 002383d0bd75...`)  
   *Excerpt:* *"On 5 December 2013, Nelson Mandela ... **died** at the age of 95 after suffering from a prolonged respiratory infection. ... His death was **announced** by then President Jacob Zuma."*
2. **Reversed-Positive Hard Negative (`M7`, `rev_neg`, label `0`):**  
   *Triggers:* **`announced`** $\rightarrow$ **`died`** (same document/excerpt; tests directional asymmetry directly) and intra-sentence **`pressure`** $\rightarrow$ **`moved`** (*"Skanderbeg ... **moved** against several Venetian held towns ... in order to **pressure** the Venetians..."*, `16` subwords; true edge is `moved -> pressure`).
3. **Participant-Matched Group-2 Hard Negative (`M7`, `g2_hard_neg`, label `0`, 29 subwords):**  
   *Triggers:* **`mourning`** $\rightarrow$ **`announced`** (`doc_id: 002383d0bd75...`)  
   *Excerpt:* *"His death was **announced** by then President Jacob Zuma. ... South Africa observed a national **mourning** period of 10 days."* (Both `mourning` and `announced` are causal participants in the document, but `mourning` does not cause `announced`.)
4. **Constrained Rewired Control Positive (`M8`, `SHUFFLED_POS`, label `1`, 74 subwords):**  
   *Triggers:* **`bombing`** $\rightarrow$ **`known`** (`doc_id: 004a92cfb619...`)  
   *Excerpt:* *"The 2008 Kandahar **bombing** ... was an attack targeting a crowd ... He was reported to be **known** in the area for the strong stand he took against Taliban forces."* (Preserves causal-participant status and cross-sentence locality while destroying true causal semantics.)

---

## 4. Intermediate Training Dynamics, MLM Quality, and Gradient Balance

![Training Loss Curves](figures/fig3_training_loss_curves.png)

*Figure 3: Shared MLM loss (`A`), normalized auxiliary relation loss (`B`), and auxiliary train balanced accuracy (`C`) averaged across 3 seeds over 500 optimizer updates (`fig3_training_loss_curves`).*

![Gradient Norms and Divergence](figures/fig4_gradient_norms_and_divergence.png)

*Figure 4: Objective-specific encoder gradient L2 norms (`A`), auxiliary-to-MLM gradient norm ratios (`B`), and seed-42 Layer-6 mention divergence from `M0` (`C`) (`fig4_gradient_norms_and_divergence`).*

### 4.1 Fixed-Dev MLM Validation, Compute Cost, and Gradient Diagnostics (3-Seed Mean)

| Condition | $\lambda$ | Mean Rel Pairs (500u) | Fixed-Dev MLM CE | Dev Acc (%) | Causal Trigger Acc (%) | Wall Time (s) | Aux Head FLOPs Est. | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M2`** (MLM-only) | `0.0` | `0` | `1.5446` | `66.84` | `60.24` | `55.5` | `0` | `3,246` |
| **`M7`** (100% True Aux) | `1.0` | `362,790` | `1.5503` | `66.78` | `59.65` | `67.2` (`+21.0%`) | `8.56e11` | `3,249` |
| **`M8`** (100% Rewired) | `1.0` | `336,463` | `1.5457` | `66.78` | `59.29` | `66.5` (`+19.6%`) | `7.94e11` | `3,249` |
| **`M7_25pct`** (25% True) | `1.0` | `88,944` | `1.5558` | `66.60` | `59.82` | `58.9` (`+6.1%`) | `2.10e11` | `3,248` |
| **`M8_25pct`** (25% Rew.) | `1.0` | `81,615` | `1.5487` | `66.77` | `59.88` | `58.7` (`+5.7%`) | `1.93e11` | `3,248` |

Key training-side observations:
- **MLM preservation:** Joint relational training causes virtually negligible MLM degradation (`+0.0056` CE / `−0.06 pp` accuracy for `M7` vs `M2`), confirming that MLM remains fully active alongside the auxiliary head.
- **Healthy gradient balance (`gradient_diagnostics.csv`):** Across updates `50–500` at $\lambda = 1.0$, `M7`'s auxiliary-to-MLM encoder gradient ratio averages `0.37` (range `0.16–0.94`), while `M8` averages `0.18` (`0.07–0.29`), with near-zero cosine similarity (`-0.09` to `+0.06`). Notably, in `M7_25pct` and `M8_25pct`, weight-normalized BCE occasionally produces larger gradient spikes (`ratio` up to `1.55` in `M7_25pct` and `1.22` in `M8_25pct`) on microbatches containing only `2–15` pairs from the 25% subset—explaining both `M7_25pct`'s slightly higher MLM CE (`1.5558`) and its elevated seed variance.
- **Massive representation reorganization (`representation_similarity.csv`):** Unlike pure causal masking in Stages 7–9B (where `M3`/`M5` stayed within `~3–5%` Rel-L2 of `M2`), explicit relational supervision **dramatically moves Layer-6 representations**: on `true_causal_trigger` spans, 3-seed mean Layer-6 Rel-L2 from `M0` is **`59.19%` for `M7`** (`CKA = 0.935`), **`30.26%` for `M8`** (`CKA = 0.975`), and only **`12.23%` for `M2`** (`CKA = 0.992`). Relative to `M2`, `M7` diverges by **`51.05%` Rel-L2** (`cos = 0.9665`, `CKA = 0.9527`), and `M7` diverges from `M8` by **`29.53%` Rel-L2** (`CKA = 0.9580`).

---

## 5. Multi-Seed Downstream Evaluation Results (`internal_dev`, `relational_h128`)

![Multi-Seed Downstream F1 and AP](figures/fig5_multiseed_downstream_f1_ap.png)

*Figure 5: 3-seed mean ± seed SD and individual seed markers for Stage 11 (`M2`, `M8`, `M7`) alongside Stage 9B historical references (`M0`, `M3`, `M5`, hatched) at 100% downstream supervision (`fig5_multiseed_downstream_f1_ap`).*

### 5.1 Primary 100% Supervision Results (`full_100pct`, 3 Seeds: `42, 137, 2026`)

| Mode | Condition | E2E F1 Mean ± SD (%) [Min, Max] | E2E AP Mean ± SD (%) [Min, Max] | Prec / Rec (%) | PM-Edge AP (%) | DirAcc (%) | Grp-2 FPR (%) | Epochs (42/137/2026) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Fine-Tuned** | `M0` *(Hist. 9B)* | `36.89 ± 0.28` `[36.60, 37.17]` | `30.29 ± 0.44` `[29.85, 30.73]` | `32.1 / 43.3` | `54.92` | `94.35` | — | `6 / 6 / 5` |
| **Fine-Tuned** | `M3` *(Hist. 9B)* | `36.96 ± 0.36` `[36.54, 37.20]` | `30.60 ± 0.59` `[30.05, 31.21]` | `33.0 / 42.3` | `55.10` | `94.22` | — | `7 / 6 / 5` |
| **Fine-Tuned** | `M5` *(Hist. 9B)* | `37.10 ± 0.18` `[36.96, 37.30]` | `30.74 ± 0.51` `[30.29, 31.29]` | `31.5 / 45.4` | `55.04` | `94.24` | — | `6 / 6 / 5` |
| **Fine-Tuned** | **`M2`** *(Stage 11)* | **`37.04 ± 0.15`** `[36.87, 37.16]` | **`30.87 ± 0.29`** `[30.55, 31.12]` | `31.2 / 45.8` | `55.24` | `94.24` | `2.81` | `6 / 6 / 5` |
| **Fine-Tuned** | **`M8`** *(Rewired)* | **`37.17 ± 0.03`** `[37.13, 37.19]` | **`30.88 ± 0.41`** `[30.64, 31.35]` | `33.3 / 42.3` | **`56.05`** | **`94.30`** | **`2.30`** | `7 / 5 / 5` |
| **Fine-Tuned** | **`M7`** *(True Aux)* | `36.73 ± 0.03` `[36.69, 36.76]` | `30.61 ± 0.58` `[30.04, 31.20]` | `30.2 / 46.8` | `55.36` | `94.02` | `2.95` | `6 / 5 / 4` |
| **Frozen** | `M0` *(Hist. 9B)* | `33.93 ± 0.09` `[33.83, 34.01]` | `26.85 ± 0.41` `[26.44, 27.26]` | `31.1 / 37.5` | `49.94` | `92.34` | — | `8 / 8 / 8` |
| **Frozen** | `M3` *(Hist. 9B)* | `34.15 ± 0.38` `[33.76, 34.51]` | `27.23 ± 0.48` `[26.68, 27.55]` | `32.1 / 36.6` | `50.79` | `92.71` | — | `8 / 7 / 7` |
| **Frozen** | `M5` *(Hist. 9B)* | `34.09 ± 0.24` `[33.92, 34.36]` | `27.24 ± 0.36` `[26.85, 27.56]` | `31.8 / 36.9` | `50.72` | `92.71` | — | `8 / 7 / 8` |
| **Frozen** | **`M2`** *(Stage 11)* | `34.19 ± 0.45` `[33.80, 34.68]` | `27.47 ± 0.53` `[27.08, 28.07]` | `32.7 / 35.9` | `50.98` | `92.55` | `2.06` | `8 / 7 / 7` |
| **Frozen** | **`M8`** *(Rewired)* | `35.33 ± 0.59` `[34.98, 36.01]` | `28.18 ± 0.59` `[27.70, 28.84]` | `32.3 / 39.3` | `52.23` | `93.06` | `2.35` | `8 / 7 / 8` |
| **Frozen** | **`M7`** *(True Aux)* | **`36.04 ± 0.12`** `[35.92, 36.17]` | **`29.26 ± 0.03`** `[29.23, 29.28]` | `32.6 / 40.3` | **`53.72`** | **`94.15`** | `2.35` | `8 / 7 / 8` |

*Individual seed scores (`42 / 137 / 2026`):*
- `full_100pct finetuned` E2E F1: `M2 = 37.08 / 37.16 / 36.87%`; `M7 = 36.69 / 36.74 / 36.76%`; `M8 = 37.19 / 37.13 / 37.19%`.
- `full_100pct frozen` E2E F1: `M2 = 34.68 / 34.10 / 33.80%`; `M7 = 36.17 / 36.03 / 35.92%`; `M8 = 36.01 / 34.98 / 35.00%`.

### 5.2 Paired Contrasts and 2,000-Resample Document Bootstrap Inference

![Paired Effects and Confidence Intervals](figures/fig6_paired_effects_ci.png)

*Figure 6: Seed-averaged paired E2E F1 and AP differences with 95% paired document-bootstrap CIs and individual seed markers across primary 100% and annotation-budget-matched 25% regimes (`fig6_paired_effects_ci`).*

| Regime | Mode | Contrast (Family) | $\Delta$F1 Mean ± Seed SD (pp) | Seeds >0 | 95% Doc-Boot CI (pp) | $p$ ($p_{\text{Holm}}$) | $\Delta$AP Mean ± Seed SD (pp) | Seeds >0 | 95% Doc-Boot CI (pp) | $p$ ($p_{\text{Holm}}$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full_100pct`** | **Fine-Tuned** | **`M7 - M2` (Prim)** | `-0.31 ± 0.17` | `0/3` | `[-1.02, +0.36]` | `0.340` (`0.358`) | `-0.26 ± 0.82` | `1/3` | `[-1.03, +0.50]` | `0.496` (`0.690`) |
| **`full_100pct`** | **Fine-Tuned** | **`M7 - M8` (Prim)** | `-0.44 ± 0.05` | `0/3` | `[-1.08, +0.19]` | `0.179` (`0.358`) | `-0.27 ± 0.72` | `1/3` | `[-0.80, +0.29]` | `0.345` (`0.690`) |
| `full_100pct` | Fine-Tuned | `M8 - M2` (Sec) | `+0.13 ± 0.18` | `2/3` | `[-0.43, +0.64]` | `0.653` (—) | `+0.01 ± 0.28` | `2/3` | `[-0.55, +0.53]` | `0.967` (—) |
| **`full_100pct`** | **Frozen** | **`M7 - M2` (Prim)** | **`+1.85 ± 0.33`** | **`3/3`** | **`[+0.95, +2.74]`** | **`<0.001` (`<0.001`)** | **`+1.79 ± 0.52`** | **`3/3`** | **`[+0.93, +2.60]`** | **`<0.001` (`<0.001`)** |
| **`full_100pct`** | **Frozen** | **`M7 - M8` (Prim)** | **`+0.71 ± 0.48`** | **`3/3`** | **`[+0.09, +1.32]`** | **`0.029` (`0.029`)** | **`+1.08 ± 0.58`** | **`3/3`** | **`[+0.46, +1.64]`** | **`<0.001` (`<0.001`)** |
| `full_100pct` | Frozen | `M8 - M2` (Sec) | **`+1.13 ± 0.23`** | **`3/3`** | **`[+0.56, +1.77]`** | **`<0.001`** (—) | **`+0.71 ± 0.08`** | **`3/3`** | **`[+0.24, +1.19]`** | **`0.004`** (—) |
| **`budget_matched_25pct`** | **Fine-Tuned** | **`M7_25 - M2` (Prim)** | `-0.42 ± 0.58` | `1/3` | `[-1.25, +0.42]` | `0.302` (`0.412`) | `-0.06 ± 1.00` | `2/3` | `[-0.96, +0.74]` | `0.892` (`0.892`) |
| **`budget_matched_25pct`** | **Fine-Tuned** | **`M7_25 - M8_25` (Prim)** | `-0.44 ± 0.69` | `0/3` | `[-1.12, +0.26]` | `0.206` (`0.412`) | `-0.62 ± 1.31` | `1/3` | `[-1.44, +0.04]` | `0.061` (`0.122`) |
| `budget_matched_25pct` | Fine-Tuned | `M8_25 - M2` (Sec) | `+0.02 ± 0.22` | `2/3` | `[-0.55, +0.60]` | `0.940` (—) | `+0.56 ± 0.42` | `3/3` | `[+0.08, +1.10]` | `0.021` (—) |
| **`budget_matched_25pct`** | **Frozen** | **`M7_25 - M2` (Prim)** | `+0.78 ± 1.23` | `2/3` | `[-0.07, +1.59]` | `0.075` (`0.150`) | `+0.64 ± 1.77` | `2/3` | `[-0.14, +1.44]` | `0.110` (`0.220`) |
| **`budget_matched_25pct`** | **Frozen** | **`M7_25 - M8_25` (Prim)** | `+0.41 ± 1.29` | `2/3` | `[-0.34, +1.13]` | `0.292` (`0.292`) | `+0.33 ± 2.50` | `2/3` | `[-0.46, +1.09]` | `0.396` (`0.396`) |
| `reduced_25pct_after_full` | Fine-Tuned | `M7 - M2` (Prim) | `+0.64 ± 0.29` | `3/3` | `[-0.10, +1.37]` | `0.095` (`0.190`) | **`+0.88 ± 0.28`** | `3/3` | `[+0.18, +1.57]` | `0.013` (`0.026`) |
| `reduced_25pct_after_full` | Fine-Tuned | `M7 - M8` (Prim) | `+0.24 ± 0.23` | `2/3` | `[-0.40, +0.85]` | `0.457` (`0.457`) | `-0.71 ± 0.89` | `1/3` | `[-1.33, -0.10]` | `0.021` (`0.026`) |
| `reduced_25pct_after_full` | Frozen | `M7 - M2` (Prim) | **`+1.41 ± 0.90`** | `3/3` | `[+0.62, +2.22]` | `0.001` (`0.002`) | **`+2.02 ± 1.17`** | `3/3` | `[+1.19, +2.91]` | `<0.001` (`<0.001`) |
| `reduced_25pct_after_full` | Frozen | `M7 - M8` (Prim) | `+0.47 ± 1.04` | `2/3` | `[-0.16, +1.15]` | `0.129` (`0.129`) | **`+0.89 ± 1.30`** | `2/3` | `[+0.15, +1.62]` | `0.016` (`0.016`) |
| `reduced_10pct_after_full` | Fine-Tuned | `M7 - M2` (Prim) | **`+2.41 ± 2.03`** | `3/3` | `[+1.63, +3.21]` | `<0.001` (`<0.001`) | **`+2.80 ± 1.16`** | `3/3` | `[+1.92, +3.75]` | `<0.001` (`<0.001`) |
| `reduced_10pct_after_full` | Fine-Tuned | `M7 - M8` (Prim) | **`+1.23 ± 1.78`** | `2/3` | `[+0.61, +1.84]` | `<0.001` (`<0.001`) | **`+1.56 ± 0.95`** | `3/3` | `[+0.76, +2.39]` | `<0.001` (`<0.001`) |
| `reduced_10pct_after_full` | Frozen | `M7 - M2` (Prim) | **`+2.67 ± 0.53`** | `3/3` | `[+1.62, +3.72]` | `<0.001` (`<0.001`) | **`+3.03 ± 0.77`** | `3/3` | `[+1.98, +4.15]` | `<0.001` (`<0.001`) |
| `reduced_10pct_after_full` | Frozen | `M7 - M8` (Prim) | **`+1.74 ± 0.21`** | `3/3` | `[+0.58, +2.88]` | `0.006` (`0.006`) | **`+1.51 ± 0.29`** | `3/3` | `[+0.51, +2.48]` | `0.005` (`0.005`) |

*Uncertainty interpretation:* Document-bootstrap 95% CIs quantify document sampling uncertainty conditional on the 3 trained models (`291` dev documents), while `Seed SD` quantifies observed variability across the 3 training seeds. Non-significant differences (e.g., `full_100pct` fine-tuned `M7 - M2`) do **not** constitute formal proof of statistical equivalence.

---

## 6. Supervision Scaling: Full-Corpus Aux vs. Annotation-Budget-Matched 25%

![Supervision Scaling](figures/fig7_supervision_scaling.png)

*Figure 7: End-to-end F1 and AP across reduced downstream supervision after full-corpus auxiliary pre-training (`10%`, `25%`, `100%`) versus the strictly isolated annotation-budget-matched `25%` regime (`fig7_supervision_scaling`).*

| Regime | Mode | `M2` F1 / AP (%) | `M7` (or `M7_25pct`) F1 / AP (%) | `M8` (or `M8_25pct`) F1 / AP (%) |
|---|---|---:|---:|---:|
| `reduced_10pct_after_full` *(100% aux → 10% DS)* | Fine-Tuned | `26.66 / 18.41` | **`29.06 / 21.22`** | `27.84 / 19.66` |
| `reduced_25pct_after_full` *(100% aux → 25% DS)* | Fine-Tuned | `32.32 / 23.76` | **`32.95` / `24.64`** | `32.71 / `**`25.35`** |
| `full_100pct` *(100% aux → 100% DS)* | Fine-Tuned | `37.04 / 30.87` | `36.73 / 30.61` | **`37.17 / 30.88`** |
| **`budget_matched_25pct`** *(25% aux → same 25% DS)* | Fine-Tuned | `32.32 / 23.76` | `31.90 / 23.70` | **`32.34 / 24.32`** |
| `reduced_10pct_after_full` *(100% aux → 10% DS)* | Frozen | `25.17 / 17.28` | **`27.84 / 20.32`** | `26.10 / 18.81` |
| `reduced_25pct_after_full` *(100% aux → 25% DS)* | Frozen | `29.18 / 21.12` | **`30.59 / 23.14`** | `30.12 / 22.25` |
| `full_100pct` *(100% aux → 100% DS)* | Frozen | `34.19 / 27.47` | **`36.04 / 29.26`** | `35.33 / 28.18` |
| **`budget_matched_25pct`** *(25% aux → same 25% DS)* | Frozen | `29.18 / 21.12` | **`29.96 / 21.76`** | `29.55 / 21.43` |

This side-by-side separation resolves a key confound:
- When `M7` receives **100%** of causal annotations during intermediate training (`reduced_10pct_after_full`), it delivers `+2.41 pp` fine-tuned F1 and `+2.67 pp` frozen F1 over `M2` — because the encoder has already absorbed causal supervision from the other `90%` (`2,360`) training documents!
- When total causal annotation access is strictly matched at `25%` (`budget_matched_25pct`, exact same `656` documents for intermediate aux and downstream), fine-tuned `M7_25pct` (`31.90% F1`) trails both `M2` (`32.32%`) and `M8_25pct` (`32.34%`). Even on frozen probes, `M7_25pct`'s mean advantage (`+0.78 pp` vs `M2`, `+0.41 pp` vs `M8_25pct`) is driven by seeds `137` and `2026` (`+1.75` and `+1.18 pp`), while seed `42` early-stopped at epoch 2 (`28.39%`, `-0.60 pp` vs `M2`), illustrating optimization fragility when normalizing BCE over sparser `25%` batches.

---

## 7. Independent Layer-6 Diagnostic Probes and Stratified Error Analysis

![Frozen Readouts and Independent Probes](figures/fig8_frozen_and_probes.png)

*Figure 8: Independent Layer-6 linear Probes A/B/C (`A`), frozen `relational_h128` participant-matched edge AP and directionality (`B`), and negative FPR by causal-participant group (`C`) (`fig8_frozen_and_probes`).*

### 7.1 Newly Initialized Independent Layer-6 Linear Probes (`diagnostic_probe_results.csv`)

All linear probes are newly initialized L2-regularized logistic regressions fit directly on frozen Layer-6 embeddings (`0%` weight transfer from `aux_head`):

| Condition (3-Seed Mean) | Probe A: Participation AP (%) | Probe B: PM-Edge AP / F1 / AUROC (%) | Probe C: Reverse-Dir Rank Acc / AUROC (%) |
|---|---:|---:|---:|
| `M0` (Base, 1 run) | `73.14` | `32.51 / 39.43 / 83.98` | `90.67 / 96.82` |
| `M2` (MLM-only) | `73.45` | `33.56 / 39.96 / 84.07` | `90.85 / 96.88` |
| `M8` (100% Rewired Aux) | `73.53` | `34.73 / 40.41 / 84.34` | `90.93 / 97.00` |
| **`M7` (100% True Aux)** | **`73.67`** | **`34.88 / 41.05 / 84.95`** | **`91.99 / 97.64`** |
| `M8_25pct` (25% Rewired) | `73.36` | `34.66 / 40.51 / 84.24` | `90.67 / 96.87` |
| **`M7_25pct` (25% True)** | **`73.75`** | **`34.72 / 41.06 / 84.70`** | **`91.32 / 97.30`** |

**Crucial mechanistic contrast between Probe B and Probe C:**
- On **Probe B** (participant-matched edge AP), `M8` (`34.73%`) captures almost the full AP jump over `M2` (`33.56%`), while `M7` adds clean F1 (`+0.63 pp`, `3/3` seeds) and AUROC (`+0.61 pp`, `3/3` seeds) over `M8`.
- On **Probe C** (pure causal directionality), `M8` (`90.93%`) barely moves over `M2` (`90.85%`, `+0.09 pp`), whereas **`M7` jumps to `91.99%` (`+1.14 pp` vs `M2`, `+1.05 pp` vs `M8`, `3/3` seeds, SD `0.03 pp`)**, and **`M7_25pct` jumps to `91.32%` (`+0.65 pp` vs `M8_25pct`, `3/3` seeds)**. This cleanly demonstrates that true directional causal labels specifically sharpen linear causal directionality inside Layer-6 embeddings even after the auxiliary head is discarded!

### 7.2 Stratified Recall, Directionality, and False Positive Rates (`full_100pct`, 3-Seed Mean)

| Metric (`internal_dev`, %) | Frozen `M2` | Frozen `M8` | Frozen `M7` | Fine-Tuned `M2` | Fine-Tuned `M8` | Fine-Tuned `M7` |
|---|---:|---:|---:|---:|---:|---:|
| `CAUSE` Recall | `63.56` | `68.00` | **`68.22`** | **`69.61`** | `65.44` | `68.28` |
| `PRECONDITION` Recall | `30.15` | `33.41` | **`34.52`** | `40.91` | `37.53` | **`42.41`** |
| Intra-Sentence Recall | `43.08` | `47.68` | **`50.40`** | `59.77` | `57.50` | **`63.02`** |
| Cross-Sentence Recall | `31.82` | `34.64` | `34.60` | **`37.97`** | `33.76` | `37.73` |
| Distance `0–15w` Recall | `41.68` | `45.97` | **`48.24`** | `55.90` | `53.48` | **`59.27`** |
| Distance `16–60w` Recall | `32.70` | `35.01` | **`36.15`** | `41.04` | `36.99` | **`42.75`** |
| Distance `61+w` Recall | `32.48` | **`36.14`** | `35.43` | **`39.22`** | `35.02` | `36.91` |
| Reverse-Direction FPR ↓ | `0.79` | `0.60` | **`0.44`** | `0.43` | **`0.31`** | `0.66` |
| Directional Rank Acc ↑ | `92.55` | `93.06` | **`94.15`** | `94.24` | **`94.30`** | `94.02` |
| Group 0 FPR (Neither) ↓ | **`0.83`** | `0.95` | `0.96` | `1.32` | **`1.15`** | `1.46` |
| Group 1 FPR (One) ↓ | **`1.76`** | `1.96` | `1.94` | `2.30` | **`1.93`** | `2.44` |
| Group 2 FPR (Both) ↓ | **`2.06`** | `2.35` | `2.35` | `2.81` | **`2.30`** | `2.95` |

*Notable diagnostic pattern (RQ5):* On frozen encoders, `M7` cuts reverse-direction FPR nearly in half (`0.79% → 0.44%`) and raises intra-sentence (`+7.32 pp`) and near-distance (`+6.56 pp`) recall strongly, while **not** reducing Group-2 negative FPR (`2.35%` vs `2.06%` for `M2`, reflecting higher overall recall at matched threshold `0.70`). After full fine-tuning, `M7` retains higher intra-sentence recall (`63.02%` vs `59.77%`) but suffers lower precision (`30.2%` vs `31.2%` for `M2` and `33.3%` for `M8`), higher reverse FPR (`0.66%` vs `0.43%` / `0.31%`), and higher Group-2 FPR (`2.95%` vs `2.81%` / `2.30%`), explaining its slight `−0.31 pp` F1 dip.

---

## 8. Limitations and Artifact Inventory

### Key Limitations
1. **Exploratory Evaluation Split:** All metrics were evaluated on `internal_dev`, which was used in earlier stages (Stages 1–9B). Stage 11 is not an independent confirmatory test; `held_out_eval` was never accessed.
2. **Same-Corpus Supervised Exposure:** `M7` receives gold causal-relation labels from the same MAVEN-ERE training corpus used for downstream classification. Any frozen or `reduced_*_after_full` gain therefore measures **in-corpus representation transfer / pre-exposure**, not necessarily general-purpose cross-domain causal reasoning.
3. **Residual M8 Structural Differences:** Although `M8` achieves `0.00%` true-edge overlap and tightly matches within-sentence rate (`38.2%` vs `37.6%`) and word distance (`63.3` vs `62.8`), residual mismatches in out-degree TV (`0.36`), participant Jaccard (`0.873`), forward-order share (`65%` vs `82%`), and reverse overlap (`10%`) remain and are reported transparently.
4. **Three Training Seeds and Single Backbone/Dataset:** Results cover `3` training seeds (`42, 137, 2026`), `distilroberta-base`, a single `500`-update budget at frozen $\lambda = 1.0$, and MAVEN-ERE v1.0.
5. **Compute Overhead:** Joint auxiliary training adds `+19.6%` to `+21.0%` wall time (`~0.80–0.86 TFLOPs` aux head FLOPs) per 500-update run relative to `M2`.

### Generated Stage 11 Artifacts (`reports/stage11/`)
- Protocol & Narrative Reports: `experimental_protocol.md`, `stage11_report.md`, `hypothesis_assessment.md`, `next_stage_recommendations.md`
- Audits & Logs: `fairness_audit.json`, `pair_sampling_audit.json`, `pilot_diagnostics.json`, `execution_log.json`, `summary.json`
- Tabular Results: `mlm_results.csv`, `training_history.csv`, `gradient_diagnostics.csv`, `downstream_results.csv`, `aggregate_results.csv`, `paired_seed_differences.csv`, `bootstrap_results.csv`, `supervision_comparison.csv`, `representation_similarity.csv`, `diagnostic_probe_results.csv`, `stratified_results.csv`
- Figures (`reports/stage11/figures/`, PNG + PDF): `fig1_joint_architecture_flow`, `fig2_pair_composition_and_control`, `fig3_training_loss_curves`, `fig4_gradient_norms_and_divergence`, `fig5_multiseed_downstream_f1_ap`, `fig6_paired_effects_ci`, `fig7_supervision_scaling`, `fig8_frozen_and_probes`
- Saved Model Checkpoints (`checkpoints/stage11/`): `15` intermediate HF encoders (`mlm/`) + `66` downstream `relational_h128` checkpoints (`downstream/`), all SHA-256 verified.
