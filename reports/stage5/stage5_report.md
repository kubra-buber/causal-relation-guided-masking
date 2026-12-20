# Stage 5 Report — Matched-Budget Intermediate MLM Pre-training

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Repository:** `/home/kubra/cmpe586`  
**Date:** 2026-12-06  
**Status:** Completed (4 matched-budget seed-42 checkpoints saved & verified; **49/49** Stage 1–5 tests passing; `held_out_eval` untouched)

> [!IMPORTANT]
> **Scope & Leakage Discipline:** Stage 5 executes controlled intermediate masked language modeling (MLM) for `M1`, `M2`, `M3`, and `M4` (`seed = 42`, `500` optimizer updates each) strictly on the frozen training partition (`2,622` documents, `2,988` windows, `861,601` eligible subwords) and evaluates MLM optimization strictly on the frozen `internal_dev` fixed MLM masks (`322` windows, `13,830` targets). No downstream classifier fine-tuning of `M1–M4` was performed, and `held_out_eval` was never accessed. **No claim of downstream event-causality improvement is made here** — downstream comparative evidence will be established in Stage 6.

---

## A. Implementation

Stage 5 extends the existing repository with a reusable intermediate MLM training and verification pipeline directly reusing Stage 2's validated masking logic ([src/masking.py](file:///home/kubra/cmpe586/src/masking.py)) and dynamic collator ([src/collator.py](file:///home/kubra/cmpe586/src/collator.py)):

- **Common Pretrained Initialization ([src/mlm_trainer.py](file:///home/kubra/cmpe586/src/mlm_trainer.py)):** Every run initializes independently from Hugging Face `AutoModelForMaskedLM.from_pretrained("distilroberta-base")` (`RobertaForMaskedLM`, `82,170,201` total parameters = `81,527,808` encoder parameters in `roberta` + `642,393` untied `lm_head` parameters, with `lm_head.decoder.weight` runtime-tied to `roberta.embeddings.word_embeddings.weight` of shape `(50265, 768)`, `max_position_embeddings = 514` supporting full `L = 512`). Zero weights are missing or randomly initialized; only the unused `roberta.pooler.dense.{weight,bias}` from the base checkpoint is ignored (`add_pooling_layer=False`). All four runs were verified to start from identical weights (`full_state_sha256 = 13df275227f5...`, `encoder_state_sha256 = 970806834fc9...`).
- **Exact Target-Count-Aware MLM Objective & Gradient Accumulation:** Unselected tokens, special tokens, and padding carry label `-100`. Rather than casting the full `(B, L, 50265)` logit tensor to FP32, `compute_mlm_loss_sum` indexes only active target positions (`labels != -100`) and computes exact FP32 summed cross-entropy `F.cross_entropy(logits[active].float(), labels[active], reduction="sum")`. Across each 4-microbatch accumulation group (`effective batch ≈ 32 windows`), total active targets $T_{\text{total}}$ are counted beforehand and each microbatch loss is scaled by $1 / T_{\text{total}}$, matching an unaccumulated full effective batch exactly (verified in [tests/test_mlm_training.py](file:///home/kubra/cmpe586/tests/test_mlm_training.py) at `atol = 1e-4`).
- **Shared FP16 AMP Stability Adjustment (`amp_init_scale = 1024.0`):** Pre-training unit tests revealed that PyTorch's default `GradScaler(init_scale = 65536.0)` caused 2–3 initial overflow skips on the `50,265`-vocab MLM head (initial grad norm ~12–18), which could risk uneven AMP skips across conditions. Adopting a shared `amp_init_scale = 1024.0` across all conditions preserved dynamic FP16 loss scaling while achieving **`0` skipped updates across every profiling run and every full 500-update training run**.
- **Optimizer, Schedule, and Batching:** AdamW (`lr = 5.0e-5`, `weight_decay = 0.01`, no decay on bias/LayerNorm), linear learning-rate decay with `10%` warmup (`50` warmup steps, `500` total successful updates), gradient clipping `1.0`, deterministic `LengthGroupedBatchSampler` (`microbatch_size = 8`, `grad_accum_steps = 4`, `pool_multiplier = 32`), and isolated RNG streams for data order (`derive_seed(seed, "mlm_data_order")`), masking/corruption (`src/masking.py` BLAKE2b per-window/exposure seeds), M4 document-level shuffling (`build_shuffled_map_from_parsed_docs`), and model dropout (`set_all_seeds(seed)` reset right before each run).
- **Checkpointing & Resumption:** Each final 500-update checkpoint is exported via `save_pretrained` (`checkpoints/stage5/{M1,M2,M3,M4}/seed42/`) alongside tokenizer files, `mlm_checkpoint_meta.json` (provenance, SHA-256 hashes, audit summary, validation results), and `training_state.pt` (optimizer, scheduler, scaler, `microbatch_cursor`, and RNG states for exact resumption).
- **Reusable Scripts & Configuration:** [configs/stage5.yaml](file:///home/kubra/cmpe586/configs/stage5.yaml), [scripts/profile_mlm_training.py](file:///home/kubra/cmpe586/scripts/profile_mlm_training.py), [scripts/train_mlm.py](file:///home/kubra/cmpe586/scripts/train_mlm.py), [scripts/evaluate_mlm.py](file:///home/kubra/cmpe586/scripts/evaluate_mlm.py), [scripts/run_stage5.py](file:///home/kubra/cmpe586/scripts/run_stage5.py), and [src/stage5_plotting.py](file:///home/kubra/cmpe586/src/stage5_plotting.py).

---

## B. Experimental Controls and Training-Time Fairness Audit

All 14 automated cross-condition parity and fairness checks passed (`True`) across `M1–M4` during actual 500-update training ([compute_parity.csv](file:///home/kubra/cmpe586/reports/stage5/compute_parity.csv), [training_masking_audit.csv](file:///home/kubra/cmpe586/reports/stage5/training_masking_audit.csv)):

### 1. Compute & Exposure Parity (`seed = 42`, `500` Updates)

| Metric | M1 (Random) | M2 (Event) | M3 (Causal) | M4 (Shuffled) | Parity Status |
|---|---:|---:|---:|---:|---|
| Starting full state SHA-256 | `13df275227f5` | `13df275227f5` | `13df275227f5` | `13df275227f5` | **Identical** |
| Attempted / Successful / Skipped updates | 500 / 500 / 0 | 500 / 500 / 0 | 500 / 500 / 0 | 500 / 500 / 0 | **Identical (0 skips)** |
| Microbatches / Window exposures | 2,000 / 15,980 | 2,000 / 15,980 | 2,000 / 15,980 | 2,000 / 15,980 | **Identical (`5.3481` passes)** |
| Exposure order SHA-256 | `d311000d97de` | `d311000d97de` | `d311000d97de` | `d311000d97de` | **Identical** |
| Total non-pad input tokens | 4,653,174 | 4,653,174 | 4,653,174 | 4,653,174 | **Identical (`2.37%` pad)** |
| Total eligible corpus subwords | 4,621,214 | 4,621,214 | 4,621,214 | 4,621,214 | **Identical** |
| Total MLM prediction targets | 694,507 | 694,507 | 694,507 | 694,507 | **Identical (`15.03%` rate)** |
| Total event targets (`M2–M4` parity) | 58,388 | **172,633** | **172,633** | **172,633** | **Exact `M2=M3=M4`** |
| Event quota SHA-256 (`M2–M4`) | `f95c259d4ea2` | `33e66870a0b9` | `33e66870a0b9` | `33e66870a0b9` | **Exact `M2=M3=M4`** |
| Non-event target positions SHA-256 | `7dadc28738ce` | `5dc9e6e5dd6d` | `5dc9e6e5dd6d` | `5dc9e6e5dd6d` | **Exact `M2=M3=M4`** |
| Final encoder SHA-256 (post-500) | `72bc33da94c7` | `d951b4e78f1c` | `40f1dd47f66b` | `f111dde99f6e` | **4 distinct encoders** |

### 2. Realized Training-Time Masking Distributions (Over 15,980 Window Exposures)

| Condition | Event Target Share | True Causal Share | Other Event Share | Non-Event Share | Shuffled-Desig. Share | Mask / Rand / Keep (%) | Dynamic Mask Changed (%) | Violations (All 6 Types) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **M1** | 8.41% (58,388) | 4.16% (28,863) | 4.25% (29,525) | 91.59% (636,114) | — | 80.06 / 9.94 / 9.99 | 99.91% (`J=0.083`) | **0** |
| **M2** | **24.86%** (172,633) | 12.29% (85,376) | 12.56% (87,257) | **75.14%** (521,874) | — | 79.96 / 10.02 / 10.02 | 99.89% (`J=0.126`) | **0** |
| **M3** | **24.86%** (172,633) | **20.24%** (140,563) | 4.62% (32,070) | **75.14%** (521,874) | — | 79.99 / 10.01 / 10.01 | 99.89% (`J=0.163`) | **0** |
| **M4** | **24.86%** (172,633) | 12.21% (84,829) | 12.64% (87,804) | **75.14%** (521,874) | **20.19%** (140,210) | 80.00 / 9.99 / 10.01 | 99.88% (`J=0.165`) | **0** |

![Training Masking Distributions](figures/fig5_training_masking_distributions.png)

Every batch dictionary passed to the Transformer was verified to contain strictly `{"input_ids", "attention_mask", "labels"}` (`0` schema-leakage violations, `0` special-token/padding/duplicate/budget/partial-trigger violations). Realized training-time masking matches Stage 2's offline audit to two decimal places while dynamically varying across all `5.35` corpus passes (`99.88%–99.91%` distinct consecutive window masks).

---

## C. GPU Feasibility and Campaign Runtime Analysis

Profiling and full training were executed on the local **NVIDIA GeForce RTX 3060 Laptop GPU** (`5,804.3 MB` usable VRAM, `70 W` power limit), Python `3.13.12`, PyTorch `2.15.0+cu132`, Transformers `5.26.0` ([gpu_profiling.csv](file:///home/kubra/cmpe586/reports/stage5/gpu_profiling.csv)).

### 1. Intermediate MLM GPU Profiling (`L = 512`, FP16 AMP, `init_scale = 1024`)

| Microbatch (`bs`) | Batching Mode | Peak Alloc (MB) | Peak Reserv (MB) | Fwd+Bwd (ms) | Opt Step (ms) | Win/s | Eligible Tok/s | Targets/s | Pad (%) | Temp (°C) | Power (W) | OOM / Skips |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | `dynamic_shuffle` | 1,593.2 | 1,720.0 | 38.42 | 31.79 | 28.49 | 7,575 | 1,138 | 20.29% | 58 | 55.7 | 0 / 0 |
| 2 | `length_grouped` | 1,590.0 | 1,732.0 | 32.78 | 32.04 | 30.85 | 7,719 | 1,160 | 1.10% | 59 | 54.5 | 0 / 0 |
| 4 | `dynamic_shuffle` | 1,821.4 | 1,964.0 | 64.00 | 31.81 | 41.75 | 10,045 | 1,507 | 32.82% | 60 | 69.3 | 0 / 0 |
| 4 | `length_grouped` | 1,849.9 | 2,280.0 | 57.68 | 31.76 | 44.72 | 13,892 | 2,086 | 1.78% | 60 | 65.8 | 0 / 0 |
| 8 | `dynamic_shuffle` | 2,531.9 | 2,742.0 | 140.56 | 31.39 | 46.52 | 11,869 | 1,783 | 41.30% | 61 | 69.0 | 0 / 0 |
| **8** | **`length_grouped` (selected)** | **2,580.1** | **2,810.0** | **121.24** | **31.26** | **52.46** | **18,977** | **2,854** | **2.77%** | **62** | **69.1** | **0 / 0** |
| 16 | `dynamic_shuffle` | 3,870.2 | 4,802.0 | 302.14 | 31.39 | 47.97 | 13,426 | 2,018 | 42.67% | 63 | 69.1 | 0 / 0 |
| 16 | `length_grouped` | 3,986.8 | 4,560.0 | 174.87 | 31.27 | 75.68 | 21,541 | 3,239 | 2.67% | 63 | 68.8 | 0 / 0 |
| 4 | `long_window_stress` (`L=512`) | 1,836.3 | 1,982.0 | 79.39 | 31.21 | 36.17 | 18,445 | 2,785 | 0.00% | 63 | 52.9 | 0 / 0 |
| 8 | `long_window_stress` (`L=512`) | 2,560.0 | 2,712.0 | 152.02 | 31.59 | 43.57 | 22,221 | 3,355 | 0.00% | 63 | 68.9 | 0 / 0 |
| 16 | `long_window_stress` (`L=512`) | 3,987.1 | 5,118.0 | 293.57 | 31.30 | 49.25 | 25,117 | 3,792 | 0.00% | 64 | 68.7 | 0 / 0 |

![MLM GPU Profiling](figures/fig1_mlm_gpu_profiling.png)

Even with the `50,265`-vocab MLM projection head active, standard `AutoModelForMaskedLM` fits comfortably without gradient checkpointing or sequence truncation: at `bs = 8, length_grouped`, padding drops `14.9×` (`41.30% → 2.77%`), throughput climbs `+60%` in tokens/s (`11,869 → 18,977`), and full 500-update training peaked identically across all four runs at **`3,227.7 MB` allocated / `4,166.0 MB` reserved** (`71.8%` of `5,804.3 MB`, leaving `1.64 GB` VRAM headroom) at `75–76°C` and `69.5–69.9 W` with zero throttling or OOMs.

### 2. Measured Runtimes vs. Full Campaign Cost Projections

![Runtime and Resources](figures/fig6_runtime_and_resources.png)

| Workload | Basis | Duration |
|---|---|---:|
| M1 (500 updates: `228.2 s` train + `12.7 s` val + `3.0 s` save; `459.0 ms/upd`) | **Measured** | **243.9 s (4.07 min)** |
| M2 (500 updates: `230.7 s` train + `12.8 s` val + `2.9 s` save; `465.3 ms/upd`) | **Measured** | **246.4 s (4.11 min)** |
| M3 (500 updates: `231.4 s` train + `12.8 s` val + `2.9 s` save; `466.7 ms/upd`) | **Measured** | **247.1 s (4.12 min)** |
| M4 (500 updates: `231.4 s` train + `12.8 s` val + `2.9 s` save; `466.7 ms/upd`) | **Measured** | **247.1 s (4.12 min)** |
| **4 MLM runs (seed 42 total; full Stage 5 script incl. M0 eval + transfer + figs: `17.20 min`)** | **Measured** | **16.41 min** (`4.10 min/run`) |
| 12 MLM runs (`M1–M4 × 3 seeds`) | *Projected* (`12 × 4.10 min`) | *~49.2 min* (`32.8 min` remaining for seeds 137 & 2026) |
| 15 Downstream end-to-end runs (`M0–M4 × 3 seeds`, Stage 4 measured `4.80 min/run`) | *Projected* (`15 × 4.80 min`) | *~72.0 min* (`67.2 min` remaining after M0 seed 42) |
| 15 Optional frozen probes (`M0–M4 × 3 seeds`, Stage 4 measured `1.56 min/run`) | *Projected* (`15 × 1.56 min`) | *~23.4 min* (`21.8 min` remaining) |
| **Complete remaining 3-seed campaign (8 MLM + 14 e2e downstream [+ 14 frozen])** | ***Projected*** | ***~100.0 min (~1.7 hrs)*** *(~121.9 min / ~2.0 hrs with frozen probes)* |

**Local Laptop Feasibility Verdict:** The entire remaining multi-seed research campaign (including optional frozen-encoder representation probes across all 5 conditions and 3 seeds) requires **~2.0 hours total** on the local RTX 3060 Laptop GPU — completely feasible with generous VRAM and thermal margins.

---

## D. Intermediate MLM Optimization and Common Validation Results

### 1. Training Loss Behavior (Not Directly Comparable Across Policies)

![MLM Training Loss](figures/fig2_mlm_training_loss.png)

All four conditions optimize smoothly over 500 updates with zero loss spikes. As expected, `M1` displays a lower per-target training cross-entropy (`~1.57` near step 500) than `M2–M4` (`~1.73–1.75`) solely because `M1` masks `91.59%` non-event tokens (which are inherently easier to predict than event triggers), whereas `M2–M4` allocate `24.86%` of targets to harder complete event-trigger spans. Training losses therefore confirm stable optimization within each condition and are **not** directly comparable across conditions.

### 2. Common Fixed Internal-Dev Validation (`322` Windows, `13,830` Targets)

Evaluated identically in `eval()` mode (dropout off; `~2.13 s` per pass) on `data/processed/internal_dev_fixed_mlm_masks_L512_O00.jsonl` ([mlm_validation_results.csv](file:///home/kubra/cmpe586/reports/stage5/mlm_validation_results.csv)):

| Condition | Update 0 (M0) CE / Acc | Update 100 CE / Acc | Update 200 CE / Acc | Update 300 CE / Acc | Update 400 CE / Acc | **Update 500 CE / Acc / Masked PPL** |
|---|---:|---:|---:|---:|---:|---:|
| **M0** (baseline) | 2.0466 / 57.77% | — | — | — | — | **2.0466 / 57.77% / 7.74** |
| **M1** (Random) | 2.0466 / 57.77% | 1.6176 / 65.87% | 1.5724 / 66.38% | 1.5517 / 66.83% | 1.5367 / 67.11% | **1.5228 / 67.31% / 4.59** |
| **M2** (Event) | 2.0466 / 57.77% | 1.6318 / 65.49% | 1.5970 / 66.09% | 1.5691 / 66.48% | 1.5557 / 66.80% | **1.5466 / 66.88% / 4.70** |
| **M3** (Causal) | 2.0466 / 57.77% | 1.6350 / 65.51% | 1.6021 / 65.89% | 1.5705 / 66.44% | 1.5591 / 66.76% | **1.5495 / 66.93% / 4.71** |
| **M4** (Shuffled) | 2.0466 / 57.77% | 1.6360 / 65.41% | 1.5988 / 65.89% | 1.5710 / 66.37% | 1.5585 / 66.59% | **1.5485 / 66.68% / 4.70** |

![Validation Loss](figures/fig3_mlm_validation_loss.png)

![Validation Accuracy](figures/fig4_mlm_validation_accuracy.png)

### 3. Stratified Fixed-Mask Validation at Update 500 (Post-Hoc Diagnostic)

Stratifying the exact same `13,830` fixed `internal_dev` targets post-hoc into `True Causal Triggers` (`n = 565`, `4.09%`), `Other Event Triggers` (`n = 634`, `4.58%`), and `Non-Event Tokens` (`n = 12,631`, `91.33%`):

| Model (Update 500) | True Causal (`n=565`) CE / Acc / PPL | Other Event (`n=634`) CE / Acc / PPL | Non-Event (`n=12,631`) CE / Acc / PPL |
|---|---:|---:|---:|
| **M0** (0 updates) | 2.1498 / 52.39% / 8.58 | 2.4430 / 50.00% / 11.51 | 2.0221 / 58.40% / 7.55 |
| **M1** (Random MLM) | 1.9079 / 56.81% / 6.74 | 2.0921 / 56.47% / 8.10 | **1.4770 / 68.32% / 4.38** |
| **M2** (Event MLM) | **1.7748** / 59.65% / **5.90** | **1.9420 / 59.31% / 6.97** | 1.5165 / 67.59% / 4.56 |
| **M3** (Causal MLM) | 1.7763 / **60.00%** / 5.91 | 2.0154 / 57.89% / 7.50 | 1.5160 / 67.69% / 4.55 |
| **M4** (Shuffled MLM) | 1.7829 / 59.65% / 5.95 | 1.9673 / 57.73% / 7.15 | 1.5170 / 67.45% / 4.56 |

![Stratified Validation](figures/fig7_stratified_mlm_validation.png)

**Diagnostic interpretation (strictly MLM-level, NOT downstream causality):**
- All four runs adapt strongly to the MAVEN-ERE domain without overfitting on `internal_dev` (monotonically improving from update 0 through 500: `-0.50` to `-0.52` CE, `+8.9` to `+9.5 pp` accuracy).
- `M1` achieves the lowest *overall* fixed-mask CE (`1.5228`) because its training target mix (`91.59%` non-event) matches the uniform random validation mask (`91.33%` non-event).
- On event triggers, `M2`, `M3`, and `M4` substantially outperform `M1` (`-0.13` CE and `+2.8` to `+3.2 pp` accuracy on true causal triggers; `M3` reaches `60.00%` accuracy). On `other_event_trigger`, `M2` leads (`1.9420` CE, `59.31%` acc) while `M3` trades off non-causal event mass (`2.0154` CE, `57.89%` acc) as expected given its lower `4.62%` other-event training share. On `non_event`, `M2`, `M3`, and `M4` (which trained on identical non-event positions) match to three decimals (`1.5160–1.5170` CE).
- *Sample-size caveat:* `true_causal_trigger` (`n = 565`) and `other_event_trigger` (`n = 634`) are ~20× smaller than `non_event` (`n = 12,631`), so fine differences between `M2`, `M3`, and `M4` on masked-token prediction (`±0.008` CE, `±0.35 pp` acc) are within sampling noise and do **not** determine downstream causal-relation performance.

---

## E. Verification and Reproducibility

- **Automated Test Suite:** `PYTHONPATH=. .venv/bin/pytest -v tests/` → **`49 passed in 49.80s`** (`0` failures, `0` skipped), combining all 41 Stage 1–4 tests with 8 new Stage 5 tests in [tests/test_mlm_training.py](file:///home/kubra/cmpe586/tests/test_mlm_training.py) (equal starting weights & tying, target-count-aware gradient accumulation equivalence, training-time parity & M4 shuffling, fixed validation determinism & stratification, checkpoint save/reload & encoder transfer into `EventCausalityClassifier`, exact checkpoint resumption, FP16 AMP small-subset overfit stability, and `held_out_eval` isolation).
- **Checkpoint Reload & Downstream Encoder-Transfer Verification ([checkpoint_manifest.json](file:///home/kubra/cmpe586/reports/stage5/checkpoint_manifest.json)):**
  - All four saved checkpoints (`checkpoints/stage5/{M1,M2,M3,M4}/seed42/`) reloaded with exact full-state and encoder-state SHA-256 matches, updated away from `M0`, and produced four distinct final encoder hashes.
  - Loading each checkpoint into Stage 4's `EventCausalityClassifier` cleanly discarded `lm_head`, freshly initialized the `393,729`-parameter pair MLP head, and reproduced `mlm.roberta(x).last_hidden_state` with **`max |Δhidden| = 0.00e+00`** across all four checkpoints.
  - Standalone CLI check: `.venv/bin/python scripts/evaluate_mlm.py --checkpoint checkpoints/stage5/M3/seed42` reproduced `CE = 1.5495`, `acc = 66.93%`, `ppl = 4.71` in `2.29 s`.
- **Dataset SHA-256 Provenance:** `train_windows_L512_O00.jsonl` (`218bc7af...`), `train_parsed.jsonl` (`933055a5...`), `internal_dev_parsed.jsonl` (`a54e4fbd...`), `internal_dev_fixed_mlm_masks_L512_O00.jsonl` (`1d17054c...`).
- **Exact Reproduction Commands:**
  ```bash
  .venv/bin/python scripts/profile_mlm_training.py --config configs/stage5.yaml
  .venv/bin/python scripts/run_stage5.py --config configs/stage5.yaml --seed 42
  .venv/bin/python scripts/evaluate_mlm.py --checkpoint checkpoints/stage5/M3/seed42
  PYTHONPATH=. .venv/bin/pytest -v tests/
  ```
- **Stage 5 Artifacts:** [configs/stage5.yaml](file:///home/kubra/cmpe586/configs/stage5.yaml), [reports/stage5/summary.json](file:///home/kubra/cmpe586/reports/stage5/summary.json), [reports/stage5/gpu_profiling.csv](file:///home/kubra/cmpe586/reports/stage5/gpu_profiling.csv), [reports/stage5/training_history.csv](file:///home/kubra/cmpe586/reports/stage5/training_history.csv), [reports/stage5/mlm_validation_results.csv](file:///home/kubra/cmpe586/reports/stage5/mlm_validation_results.csv), [reports/stage5/training_masking_audit.csv](file:///home/kubra/cmpe586/reports/stage5/training_masking_audit.csv), [reports/stage5/compute_parity.csv](file:///home/kubra/cmpe586/reports/stage5/compute_parity.csv), [reports/stage5/checkpoint_manifest.json](file:///home/kubra/cmpe586/reports/stage5/checkpoint_manifest.json), [reports/stage5/execution_log.json](file:///home/kubra/cmpe586/reports/stage5/execution_log.json), checkpoints under `checkpoints/stage5/{M1,M2,M3,M4}/seed42/`, and 7 PNG+PDF figures under `reports/stage5/figures/`.

---

## F. Risks and Limitations

1. **No downstream comparative evidence yet:** Stage 5 validates intermediate MLM optimization and target-level shifts only; lower or higher MLM cross-entropy does not establish whether `M3` improves directional event-causality F1 or PR-AUC over `M2` or `M4`.
2. **Modest corpus size (`2,988` windows / `861k` subwords):** `500` updates correspond to `5.35` passes over the training windows. While fixed `internal_dev` MLM validation improved monotonically through update 500 (showing no MLM overfitting), whether 500 updates cause any subtle representational drift or catastrophic forgetting on downstream fine-tuning will be directly tested by comparing `M1` vs. `M0` in Stage 6.
3. **Single intermediate seed (`seed = 42`) so far:** Multi-seed intermediate MLM runs (`seeds 137, 2026`, `~32.8 min` projected) are intentionally deferred until the first controlled `seed = 42` downstream comparison across `M0–M4` is inspected.
4. **Difference in MLM target difficulty:** Event triggers (`M2–M4`) have higher baseline entropy (`CE = 2.15–2.44`) than non-event tokens (`CE = 2.02`), meaning `M2–M4` experience slightly larger gradient norms (`~5.2–7.3`) than `M1` (`~4.6–6.8`) at the same learning rate — a structural property of event-aware masking that is exactly controlled across the primary `M3` vs. `M2` and `M3` vs. `M4` comparisons.

---

## G. Recommended Stage 6 Protocol and Audit of Stage 4 Error Analysis

### 1. Stage 6 Downstream Comparison Plan
Evaluate all five encoder conditions (`M0` = `distilroberta-base`; `M1–M4` = `checkpoints/stage5/{M1,M2,M3,M4}/seed42/`) using the **locked Stage 4 protocol** ([configs/stage4.yaml](file:///home/kubra/cmpe586/configs/stage4.yaml)) without condition-specific tuning:
- **Both evaluation modes:** (a) **Frozen-encoder MLP probe** (directly testing intermediate MLM representation geometry before encoder fine-tuning, `~1.6 min/run`), and (b) **End-to-End fine-tuning** (`bs = 8 × 2`, `lr_encoder = 2e-5`, `lr_head = 1e-3`, `pos_weight = 10.0`, `8` epochs, `~4.8 min/run`).
- **Primary comparisons:** `M3 vs. M2` (causal-guided vs. generic event MLM), `M3 vs. M4` (true vs. shuffled causal participants), `M2 vs. M1` (event-aware vs. random MLM), and `M1 vs. M0` (domain-adaptive MLM vs. raw pretrained encoder), with paired document-level bootstrap significance tests on `internal_dev` first; expand to paired seeds `{137, 2026}` before unlocking a single final evaluation on `held_out_eval`.

### 2. Required Diagnostic Extensions & Audit of Stage 4 Error Reporting
Auditing Stage 4's `compute_direction_stratified_recall_and_error_analysis` in [src/downstream_trainer.py](file:///home/kubra/cmpe586/src/downstream_trainer.py#L893-L955) (without modifying any prior Stage 4 artifacts) identified **two reporting issues** that Stage 6 diagnostics must correct:
1. **Mutually exclusive FN waterfall vs. overlapping diagnostic strata:** Stage 4 assigned FNs (`N = 2,005`) via an `if/elif` priority waterfall (`unreachable_cross_window` → `backward_order_fn` → `multi_mention_coref_fn` → `long_distance_cross_sentence_fn` → `short_cross_sentence_fn` → `within_sentence_fn`). Because backward-order and multi-mention FNs were peeled off *before* distance, the mutually exclusive buckets summed to `576 + 538 = 1,114` (`55.5%`), understating the true overlapping cross-sentence FN count from Stage 4's own `stratified_results.csv`: `2,243 - 867 = 1,376` cross-sentence FNs (`68.6%` of all FNs, incl. `49` unreachable) and `1,262 - 633 = 629` within-sentence FNs (`31.4%`), plus `220` total multi-mention FNs (vs. `198` in the mutually exclusive bucket). **Stage 6 must report overlapping diagnostic strata (cross-sentence, backward-order, CAUSE vs. PRECONDITION, multi-mention) separately from any mutually exclusive error partition.**
2. **FP conditional shares vs. group-specific False Positive Rates (FPRs):** Stage 4 reported that `81.7%` of FPs (`1,005` both-participants + `1,688` one-participant; actually `82.0%` including the `11` `reversed_direction_fp` which necessarily involve two causal participants) involved at least one causal participant. However, conditional shares over FPs alone **cannot** establish causal-hub over-prediction because they omit the denominator of eligible negative pairs in each group! **Stage 6 must compute group-specific FPRs** using all eligible negative candidate event pairs in each disjoint group (`N_neg_0`, `N_neg_1`, `N_neg_2`, plus `FPR_reversed = FP_rev / N_gold_reachable`) so we can rigorously test whether `M3` improves genuine causal-relation recognition or merely inflates FPR on pairs containing causal-participant hubs.

---

## H. Course Progress Report Summary (Instructor's 5 Questions)

1. **What did you complete or learn?**  
   We built, unit-tested, GPU-profiled, and executed the complete Stage 5 matched-budget intermediate MLM pre-training pipeline on `distilroberta-base`, producing four verified `seed = 42` checkpoints (`M1` random, `M2` event, `M3` causal-guided, `M4` shuffled control) after exactly `500` updates each. We also learned that default FP16 `GradScaler(init_scale = 65536)` causes uneven early overflow skips on the `50,265`-vocab MLM head, which we resolved cleanly across all conditions via `amp_init_scale = 1024.0`, and we audited Stage 4's error taxonomy to prepare normalized group-specific FPR diagnostics for Stage 6.
2. **What evidence do you have?**  
   All **49/49** Stage 1–5 automated tests pass (`49.80 s`). Cryptographic parity checks confirm identical starting parameters (`13df2752...`), identical exposure order (`15,980` windows = `5.35` passes, `4,653,174` input tokens, `694,507` MLM targets, `0` AMP skips, `0` masking/schema violations), exact `M2 = M3 = M4` event targets (`172,633`, `24.86%`) and shared non-event positions (`521,874`, `75.14%`), and clear true-causal enrichment in `M3` (`20.24%` vs. `12.29%` M2, `12.21%` M4, `4.16%` M1). On fixed `internal_dev` MLM masks (`13,830` targets), all four models monotonically improve over `M0` (`CE 2.0466 → 1.5228–1.5495`, `acc 57.77% → 66.68–67.31%`), with `M2–M4` cutting causal-trigger CE by `-0.13` nats over `M1`, and all four checkpoints transfer into Stage 4's classifier with `max |Δhidden| = 0.00e+00`.
3. **What changed from the original plan, and why?**  
   Only one minimal technical safeguard was added relative to the Stage 5 specification: lowering the shared FP16 `GradScaler` `init_scale` from `65536` to `1024.0` after unit testing caught 2–3 initial vocab-head overflow skips that would have risked unequal step counts across `M1–M4`. All core proposal choices (`distilroberta-base`, `L = 512`, `15%` MLM, `25%` event cap, `lr = 5e-5`, `bs = 8 × 4 ≈ 32`, `500` updates, `seed = 42`) were preserved unchanged.
4. **What will you do next?**  
   Execute Stage 6: evaluate all five encoders (`M0–M4`) under the locked Stage 4 downstream protocol (both frozen probes and end-to-end fine-tuning) on `internal_dev`, including group-specific FPRs (0/1/2 causal participants), overlapping cross-sentence/backward-order/CAUSE-vs-PRECONDITION recall, and paired bootstrap significance tests; then run seeds `137` and `2026` before unlocking a single final `held_out_eval` evaluation.
5. **What risk or blocker remains?**  
   No technical or compute blocker remains — all four seed-42 MLM runs finished in `16.41 min` (`4.10 min/run`, `4.07 GB` peak reserved VRAM), projecting `~1.7–2.0 hours` total on the local laptop for the entire remaining 3-seed campaign. The open scientific risk is whether 500 MLM updates on `2,988` windows yield a statistically separable downstream gain for `M3` over `M2/M4` without inflating causal-hub false positive rates — which Stage 6 is now directly positioned to answer.
