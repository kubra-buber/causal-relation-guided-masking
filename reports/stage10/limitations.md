# Methodological Limitations and Scope Boundaries

To ensure disciplined scientific interpretation, the Stage 1–10 findings must be read strictly within the following methodological boundaries:

---

## 1. Number of Training Seeds (`n = 3`)
- All conditions (`M0–M6`) were replicated across three complete end-to-end training seeds (`42`, `137`, `2026`).
- While three full pipeline replications reveal real seed variability (`0.11–0.53 pp` single-condition SD; `0.10–0.58 pp` paired-contrast SD) that a single seed hides, `n = 3` is insufficient for high-power parametric inference about generalization to unseen random seeds.
- Accordingly, **document-bootstrap 95% confidence intervals** quantify document-sampling uncertainty across `709` active held-out documents *conditional on the three trained models*, whereas the **3-seed SD** describes observed replication spread. Non-significant differences must **not** be interpreted as formal statistical proof of exact equivalence.

## 2. Single Dataset and Single Encoder Family
- All experiments were conducted on **MAVEN-ERE v1.0** (English Wikipedia event-centric documents, where `PRECONDITION` accounts for `~81%` of causal relations and `CAUSE` for `~19%`) using **DistilRoBERTa-base** (`6` Transformer layers, `82M` parameters, `L = 512`).
- Findings do **not** automatically generalize to:
  - Other event causality benchmarks with different relation taxonomies or discourse genres (e.g., EventStoryLine, Causal-TimeBank, CTB, BECauSE, domain-specific biomedical/clinical corpora).
  - Larger or differently pretrained Transformer architectures (e.g., RoBERTa-large, DeBERTa-v3-large, ModernBERT, encoder-decoder or decoder-only LLMs).
  - Alternative masking granularities beyond event trigger spans (e.g., argument-aware masking, causal connective masking, or multi-sentence span infilling).

## 3. Hardware and Software Environment Differences Across Seeds
- Seed `42` checkpoints were trained locally on an **NVIDIA GeForce RTX 3060 Laptop GPU** (`6 GB` VRAM, Python `3.13.12`, PyTorch `2.15.0+cu132`, `transformers 5.26.0`), whereas seeds `137` and `2026` were trained on the lab workstation `neonmind` (**NVIDIA RTX 4090**, Python `3.12`, `transformers 4.57.6`) using identical code, configs, seeds, and verified SHA-256 checkpoint transfers.
- All `84` checkpoints in Stage 10 were evaluated on the **same** local RTX 3060 environment with identical FP16 inference code (`max_abs_logit_diff = 0.0` on repeat check).
- Because all seven conditions (`M0–M6`) within each seed were trained in the **same** hardware/software environment, **paired within-seed contrasts** (`M3-M2`, `M3-M4`, `M5-M2`, `M5-M6`, etc.) remain cleanly controlled; however, cross-seed variance estimates (`seed 42` vs `137, 2026`) partially confound random-seed variance with minor GPU/library numeric differences.

## 4. Known Structural Proximity Confounder in `M5` vs. `M6`
- Although `M6` tightly matches `M5` on event budget (`24.86%`), true causal share (`12.61–12.63%` vs `12.75–12.79%`), coordinated pair counts, protected partner tokens, and node degrees, true causal partners (`M5`) remain structurally closer in text than non-causal `G2` shuffled-edge partners (`M6`) — e.g., substantially more likely to appear within the same sentence.
- Stage 9A/9B controlled for this in the partner-visibility MLM diagnostic via a proximity-matched common-support subset (where `M5 - M6` partner sensitivity dropped to `~0.000` CE). Despite this proximity advantage in `M5`'s favor during training, `M5` still failed to beat `M6` downstream—meaning the confounder cannot explain away the null result, though it prevents treating `M6` as a geometrically exact clone of `M5`.

## 5. Limited Intermediate Pre-training Corpus Size
- Intermediate MLM pre-training used only the `2,622` MAVEN-ERE `train` documents (`2,988` windows, `~752k` words) to preserve strict zero-external-data fairness across `M1–M6`.
- Over `500` updates (`5.35` passes) — and especially over `3,000` updates (`32.09` passes in Stage 9A) — repeated exposures over a small corpus accelerate exposure saturation in high-priority policies like `M3`. Whether causal-guided masking on a much larger silver-labeled causal corpus (e.g., `10^5–10^6` documents) would avoid saturation and produce stronger representation divergence remains untested.

## 6. Development-Based Selection of the Final Protocol and Threshold Transfer Variance
- Several locked Stage 10 choices—the `25%` event-budget cap (Stage 1–2), `500`-update MLM budget (Stage 9A/9B), `relational_h128` primary readout (Stage 8A), per-checkpoint `best_epoch`, and per-checkpoint decision thresholds—were selected strictly on `internal_dev` before touching `held_out_eval`.
- Applying fixed `internal_dev` thresholds to `held_out_eval` cleanly prevents test-set leakage, but introduces discrete threshold-transfer variance in F1 across seeds and conditions (for example, `M3` carrying stricter `0.80` dev thresholds in `finetuned relational_h128`, or `M2` carrying stricter `0.69–0.70` dev thresholds in `frozen relational_h128`). Reporting threshold-free **End-to-End AP**, **Candidate-Restricted AP**, and **Participant-Matched AP** alongside locked-threshold F1 mitigates—but does not eliminate—this operating-point sensitivity.

## 7. Non-Equivalence and Non-Generalization Caution
- Small, statistically non-significant differences on `held_out_eval` indicate that any true effect of `M3` or `M5` in this setup is likely small relative to seed and document-sampling noise, **not** that the true effect is mathematically zero.
- Likewise, the failure of pure token-level causal masking here does **not** prove that an auxiliary relational pre-training objective will succeed without separate controlled validation.
