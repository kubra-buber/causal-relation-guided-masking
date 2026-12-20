# Stage 7 Implementation Audit — Independent End-to-End Code, Data, Optimization, Checkpoint, and Evaluation Verification

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Repository:** `/home/kubra/cmpe586`  
**Audit Date:** 2026-12-06  
**Scope:** Independent, read-only audit of Stages 1–6 source code, configs, datasets, 15 checkpoints (`M0–M4` × {pre-FT, frozen, fine-tuned}), training states, and saved predictions (`held_out_eval` never accessed).

---

## 1. Overall Implementation Verdict

**No implementation bug was found that compromises or explains the observed null downstream difference between M3, M2, and M4.** Every core stage — raw MAVEN-ERE parsing, tokenization/subword alignment, windowing, controlled masking (`M1–M4`), MLM optimization, checkpoint saving/transfer, downstream pooling/scoring/gradient flow, and event-level evaluation — executed faithfully as designed and passed independent recomputation with zero discrepancies.

We do document **four minor, non-bug structural/reporting nuances** discovered during line-by-line inspection (Section 8 below), none of which introduce errors or bias between `M3` and `M2`/`M4`.

---

## 2. Executed Code Path & Artifact Provenance Trace

Direct inspection of `scripts/` and `configs/stage1.yaml`–`configs/stage6.yaml` confirmed the exact executed pipeline:

| Stage | Executed Entrypoint | Config | Primary Modules Verified | Produced Artifacts Verified |
|---|---|---|---|---|
| Stage 1 | `scripts/prepare_data.py`, `scripts/run_coverage_audit.py` | [stage1.yaml](file:///home/kubra/cmpe586/configs/stage1.yaml) | [dataset.py](file:///home/kubra/cmpe586/src/dataset.py), [tokenization.py](file:///home/kubra/cmpe586/src/tokenization.py), [windowing.py](file:///home/kubra/cmpe586/src/windowing.py) | `data/processed/*_parsed.jsonl`, `train_windows_L512_O00.jsonl`, `data/splits/split_manifest.json` |
| Stage 2 | `scripts/run_masking_audit.py` | [stage2.yaml](file:///home/kubra/cmpe586/configs/stage2.yaml) | [masking.py](file:///home/kubra/cmpe586/src/masking.py), [collator.py](file:///home/kubra/cmpe586/src/collator.py) | `internal_dev_fixed_mlm_masks_L512_O00.jsonl`, `reports/stage2/*` |
| Stage 3 | `scripts/prepare_downstream_data.py`, `scripts/run_downstream_audit.py` | [stage3.yaml](file:///home/kubra/cmpe586/configs/stage3.yaml) | [downstream_dataset.py](file:///home/kubra/cmpe586/src/downstream_dataset.py), [downstream_collator.py](file:///home/kubra/cmpe586/src/downstream_collator.py), [evaluation.py](file:///home/kubra/cmpe586/src/evaluation.py) | `data/processed/downstream/*`, `reports/stage3/*` |
| Stage 4 | `scripts/train_downstream.py` | [stage4.yaml](file:///home/kubra/cmpe586/configs/stage4.yaml) | [downstream_model.py](file:///home/kubra/cmpe586/src/downstream_model.py), [downstream_trainer.py](file:///home/kubra/cmpe586/src/downstream_trainer.py) | `checkpoints/stage4/M0/{frozen,finetuned}_seed42`, `reports/stage4/predictions_m0_*` |
| Stage 5 | `scripts/run_stage5.py` | [stage5.yaml](file:///home/kubra/cmpe586/configs/stage5.yaml) | [mlm_trainer.py](file:///home/kubra/cmpe586/src/mlm_trainer.py), [masking.py](file:///home/kubra/cmpe586/src/masking.py), [collator.py](file:///home/kubra/cmpe586/src/collator.py) | `checkpoints/stage5/{M1..M4}/seed42`, `reports/stage5/checkpoint_manifest.json` |
| Stage 6 | `scripts/run_stage6.py`, `scripts/analyze_stage6.py` | [stage6.yaml](file:///home/kubra/cmpe586/configs/stage6.yaml) | [downstream_model.py](file:///home/kubra/cmpe586/src/downstream_model.py), [downstream_trainer.py](file:///home/kubra/cmpe586/src/downstream_trainer.py), [stage6_analysis.py](file:///home/kubra/cmpe586/src/stage6_analysis.py) | `checkpoints/stage6/{M1..M4}/*`, `reports/stage6/*` |

---

## 3. Data and Annotation Correctness Audit (Section 4)

Verified directly against raw `data/raw/maven_ere/MAVEN_ERE/train.jsonl` (source of `train` and `internal_dev`; `held_out_eval` data never opened):

1. **Split Disjointness:** Exact document-level disjointness confirmed from `data/splits/split_manifest.json` (`2,622` train, `291` internal_dev, `710` held_out_eval IDs; `0` pairwise overlaps; `train_parsed.jsonl` and `internal_dev_parsed.jsonl` match manifest IDs identically).
2. **Parser & Annotation Fidelity:** Independent re-parsing of 50 raw documents (25 train + 25 internal_dev) produced **`0` mismatches** in mentions, causal relations, or causal-participant propagation. Across all `2,622` train (`61,348` events, `66,743` mentions, `6,197` `CAUSE` + `26,614` `PRECONDITION`) and `291` internal_dev (`6,636` events, `7,196` mentions, `600` `CAUSE` + `2,905` `PRECONDITION`) documents:
   - `0` parser issues (zero out-of-bounds offsets, trigger text mismatches, or unresolved endpoints).
   - `0` self-loops, `0` dual `CAUSE+PRECONDITION` directed pairs, and `0` bidirectional gold pairs (`(A, B)` and `(B, A)` never both positive).
3. **MAVEN-ERE Direction Semantics & End-to-End Relation Tracing:** Tracing 6 diverse real relations verbatim from raw JSON through tokenization, windowing, masking, downstream pair labeling, and Stage 6 `M3` predictions confirmed `[src, tgt]` means `src` causes / is precondition of `tgt`:
   - *2008 Kandahar bombing* (`train`, `CAUSE`, multi-mention coref): `['bombing', 'attack'] → ['killed']` (`raw_verified=True`, `fwd_labels=all 1`, `rev_labels=all 0`).
   - *Death of Nelson Mandela* (`train`, `PRECONDITION`, cross-sentence): `['announced'] → ['gained']` (`raw_verified=True`, `fwd_labels=all 1`, `rev_labels=all 0`).
   - *2012 Rakhine State riots* (`dev`, within-sentence `CAUSE`): `['firing'] → ['killed']` (`M3 FT fwd=0.9357, rev=0.0076`).
   - *2012 Rakhine State riots* (`dev`, cross-sentence `PRECONDITION`): `['murder'] → ['protest']` (`M3 FT fwd=0.8899, rev=0.0001`).
   - *2012 Rakhine State riots* (`dev`, backward-order `PRECONDITION`): `['proposal'] → ['rejected']` (`M3 FT fwd=0.6737, rev=0.0707`).
   - *2012 Delhi gang rape* (`dev`, unreachable cross-window `PRECONDITION`): `['promulgated'] → ['improvement']` (`is_reachable=False`, `cross_window_split`, properly counted as FN in E2E evaluation).
4. **Downstream Labels & Schema Leakage Checks:**
   - Across all `199,734` `internal_dev` mention pairs: **`0` label mismatches** against document-level gold pairs, **`0` same-event pairs**, and all `4,745` positive mention pairs have negative reverse pairs (`0` gold reverses).
   - Model-facing `internal_dev_windows.jsonl` contains `0` forbidden annotation keys; `DownstreamCausalityCollator` yields strictly tensor-only keys `{"input_ids", "attention_mask", "mention_spans", "mention_mask", "pair_src_idx", "pair_tgt_idx", "pair_mask", "pair_labels"}` with `0` `<mask>` tokens; `CausalGuidedMLMCollator` yields strictly `{"input_ids", "attention_mask", "labels"}`.
5. **Intentional Task Design vs. Supervision-Weakening Factors:**
   - Merging `CAUSE` and `PRECONDITION` into a binary directed causality task is intentional (standard binary ECI setting). Notably, `PRECONDITION` accounts for **`81.1%` of train causal edges** (`26,614 / 32,811`) and **`82.9%` of dev edges** (`2,905 / 3,505`), which is much broader and more discourse-dependent than explicit `CAUSE`.
   - Coreference-chain propagation marks **`3,301` additional train mentions** (`10.0%` of causal mentions) across `1,292` multi-mention causal events as causal participants even when a distant coreferential mention sits far from the causal partner; this is faithful to MAVEN-ERE's event-level annotation semantics, though it slightly dilutes local trigger-level causal cues during MLM.
   - Excluding same-event (`m_src.event_id == m_tgt.event_id`) candidate pairs uses gold coreference clusters during candidate generation, matching standard MAVEN-ERE event-level ECI evaluation (not an input feature to the encoder or MLP).

---

## 4. Independent Masking Audit & Exposure Concentration (Section 5)

### 4.1 Invariant Verification
Spot-checking 200 training windows across `M1–M4` confirmed **`0` violations** across all 12 invariants:
- `M1` outputs identical selections when all event/causal annotations are stripped (`0` annotation dependence).
- `M2` outputs identical selections when all causal flags are inverted (`0` causal dependence).
- `M2`, `M3`, and `M4` achieve exact equal event token counts `E` and identical non-event positions on 100% of windows (`0` mismatches).
- `M3` selects $\ge$ `M2` true causal tokens on 100% of windows (`0` suboptimal cases).
- `M4` preserves exact document-level causal event counts across all `2,622` train documents (`mean natural overlap with true causal events = 48.92%`, matching the `48.63%` base rate) and preserves event-level coreference consistency.
- Zero partial-trigger violations (`M2–M4`), exact original token IDs at selected label positions, exact `-100` at all unselected positions, and unmodified input tokens at all unselected positions.

### 4.2 Exact Stage 5 Exposure Concentration Reconstruction ([masking_exposure_analysis.csv](file:///home/kubra/cmpe586/reports/stage7/masking_exposure_analysis.csv))
Because Stage 5 did not persist per-position selection histories, we deterministically reconstructed all `500` updates (`2,000` microbatches, `15,980` window exposures, ~`5.35` corpus passes) from `configs/stage5.yaml` and verified **exact 100% match** against Stage 5's directly logged `reports/stage5/training_masking_audit.csv` on every count (`694,507` total targets, `172,633` event targets, true causal counts) AND all three cryptographic SHA-256 hashes (`exposure_order_sha256`, `event_quota_sha256`, `non_event_positions_sha256`) for all four policies (`M1–M4`).

| Policy | Total Causal Targets | Unique Causal Pos. Ever Selected | Selected 100% of Exposures | Mean / Med / P90 Count (of ~5.35) | Rate: `CAUSE` / `PRECOND` / `Both` | Rate: Deg 1 / 2 / 3–4 / 5+ | Rate: Rare Q1 / Common Q4 | Trigger Len 1 / 2 / 3+ (%) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **M1** | 28,863 | 57.71% | 0.01% | 0.80 / 1.0 / 2.0 | 0.141 / 0.137 / 0.140 | 0.138 / 0.137 / 0.142 / 0.139 | 0.124 / 0.141 | 98.79 / 1.19 / 0.02 |
| **M2** | 85,376 | 91.14% | 6.11% | 2.36 / 2.0 / 4.0 | 0.408 / 0.462 / 0.421 | 0.456 / 0.458 / 0.443 / 0.410 | 0.436 / 0.445 | 93.28 / 6.14 / 0.59 |
| **M3** | **140,563** | **98.05%** | **40.35%** | **3.89 / 4.0 / 6.0** | **0.679 / 0.751 / 0.649** | **0.756 / 0.735 / 0.704 / 0.622** | **0.744 / 0.695** | 92.76 / 6.35 / 0.89 |
| **M4** | 84,829 | 65.91% | 20.50% | 2.35 / 2.0 / 5.0 | 0.401 / 0.455 / 0.404 | 0.449 / 0.450 / 0.434 / 0.395 | 0.442 / 0.431 | 92.40 / 6.83 / 0.77 |

**Key Audit Finding (Saturation & Repetition in M3):**
- Across the `2,809` training windows containing at least one causal trigger, **`48.77%` (`1,370 / 2,809`) have total causal tokens $\le E$** (the 25% event budget cap). In all of those windows, exact priority-maximizing DP (`maximize_priority=True`) deterministically selects **100% of causal triggers on every single pass**.
- Consequently, `M3`'s +65% causal exposure gain over `M2` reflects **both** near-complete coverage (`98.05%` vs `91.14%`) **and** heavy deterministic repetition: **`40.35%` of all corpus causal trigger positions are masked on 100% of their window's exposures** (5–6 times each), compared with only `6.11%` in `M2` and `0.01%` in `M1`. Even more strikingly, high-degree causal hubs (`deg >= 5`) are actually selected at a *lower* rate (`62.2%`) than low-degree `deg = 1` causal events (`75.6%`) because hub-rich windows are denser and exceed `E`, whereas sparse windows saturate completely.

---

## 5. Intermediate MLM Optimization Audit (Section 6)

1. **Saved Stage 5 Training States (`checkpoints/stage5/{M1..M4}/seed42/training_state.pt`):**
   - All four runs verified identical starting weights (`full_state_sha256 = 13df275227f5...`, `encoder_state_sha256 = 970806834fc9...`) with runtime weight tying active (`word_embeddings.weight.data_ptr() == lm_head.decoder.weight.data_ptr()`).
   - All four runs completed exactly **`500 / 500` successful updates**, `0` skipped updates, `mb_cursor = 2000`, `scheduler_last_epoch = 500` (`lr_final = 0.0` from `initial_lr = 5e-5`), final AMP scale `1024.0`, and Adam step count **`[500]` across all 106 trainable parameters** (40 weight-decay params at `wd = 0.01`, 66 bias/LayerNorm params at `wd = 0.0`).
2. **Controlled Read-Only Gradient & Step Diagnostic (Real M3 Batch, 8 Windows, 363 Targets, `lr = 5e-5`, FP16 AMP):**
   - Mean MLM loss = `2.453766` (finite), pre-clip grad norm = `17.6343`, step succeeded (`0` overflows).
   - **All `106 / 106` model parameters** received nonzero gradients (`none_grad_params = []`, `zero_grad_params = []`), with healthy gradient flow into every encoder block (`embeddings: 0.120`, `L0: 0.224`, `L1: 0.345`, `L2: 0.412`, `L3: 0.398`, `L4: 0.402`, `L5: 0.524`, `lm_head: 0.230`).
   - After 1 AdamW step, **all `106 / 106` parameters updated** (`encoder_step_delta_l2 = 0.3734`, `lm_head_step_delta_l2 = 0.0392`).

---

## 6. Checkpoint Provenance & Transfer Audit (Section 7)

Verified across all 15 checkpoints in [checkpoint_verification.csv](file:///home/kubra/cmpe586/reports/stage7/checkpoint_verification.csv):

- **Pre-FT Encoders (`M0` + Stage 5 `M1–M4`):** All 5 encoders have distinct SHA-256 hashes; all 4 Stage 5 encoders match `reports/stage5/checkpoint_manifest.json` exactly and moved away from `M0`.
- **MLM → Downstream Transfer:** Freshly instantiating `EventCausalityClassifier` from each Stage 5 checkpoint reproduces every single one of the 101 encoder tensors bit-for-bit (`max_abs_tensor_diff = 0.0`), cleanly discards `lm_head`, and produces **identical initial `pair_head` weights (`sha256 = 37212d0ecb876250...`)** across all five conditions (`M0–M4`).
- **Frozen Checkpoints (`checkpoints/stage{4,6}/M*/frozen_seed42`):** Every frozen checkpoint saves only `pair_head` (`full_state = False`), reloads its exact Stage 5 encoder unchanged (`matches_own_pre_ft_encoder = True` for all 5), and has 5 distinct trained `pair_head` hashes.
- **Fine-Tuned Checkpoints (`checkpoints/stage{4,6}/M*/finetuned_seed42`):** Every fine-tuned checkpoint saves full state (`full_state = True`), genuinely updated its encoder away from its Stage 5 initialization (`matches_own_pre_ft_encoder = False` for all 5), and yields 5 distinct final encoder hashes and 5 distinct final `pair_head` hashes.

---

## 7. Downstream Implementation & Independent Evaluation Audit (Sections 12 & 13)

1. **Downstream Forward/Backward Verification:**
   - Vectorized `EventCausalityClassifier.pool_mentions` matches an explicit Python reference span-mean loop to `max_abs_err < 1e-5` (exact zeros for padded mentions).
   - Directional concatenation `[h_src; h_tgt]` is strictly asymmetric (`score(A, B) != score(B, A)`).
   - Fine-tuning optimizer assigns exact differential LRs (`[2e-5, 1e-3]`), flows nonzero gradients into all 101 active encoder tensors and all 4 `pair_head` tensors; only the unused `pooler.dense.{weight,bias}` tensors receive `grad = None` (never enter the loss).
   - Frozen mode keeps `encoder.training == False` even after `model.train()`, yields zero encoder gradients, and updates all 4 `pair_head` tensors.
2. **Independent Stage 6 Metric Recomputation ([recomputed_metrics.csv](file:///home/kubra/cmpe586/reports/stage7/recomputed_metrics.csv)):**
   - Recomputing every Frozen and Fine-tuned metric directly from the 10 saved mention-level prediction JSONLs matches `reports/stage6/baseline_comparison.csv`, `participant_group_fpr.csv`, `directional_diagnostics.csv`, and 2,000-resample paired bootstrap CIs with **`0` discrepancies**.
   - Confusion matrices satisfy `TP + FN = 3,505` (all gold positives), `FP + TN = 168,546` (all negative candidates), `unreachable_FN = 53`, and exact AP coverage scaling `E2E_AP == Cand_AP × (3452 / 3505)` to `< 1e-9`.
   - Zero shared or identical score vectors exist across any pair of conditions (`scores_identical = False` everywhere).

---

## 8. Minor Non-Bug Observations & Modeling Limitations Documented

1. **Unused `pooler.dense` in `AutoModel.from_pretrained`:** Stage 5 saves `RobertaForMaskedLM` (which omits `pooler.dense`). Loading into Stage 4/6 `AutoModel` instantiates unused `pooler.dense.{weight,bias}` (2 tensors), which remain in `encoder.named_parameters()` with `grad = None` and never enter forward loss or `clip_grad_norm_`. Stage 6's RNG isolation already prevented this from perturbing `pair_head` initialization. *Impact on results: None.*
2. **Simultaneous `internal_dev` Model & Threshold Selection:** Both `best_epoch` and `best_threshold` were selected on `internal_dev`, and the coarse `0.05` grid shifted operating points between `M0/M1` (`thr = 0.80`) and `M2–M4` (`thr = 0.75`). This makes threshold-free AP and matched-top-K agreement essential companions to F1 (already addressed in Stage 6 and re-verified here).
3. **No Intermediate Downstream Epoch Checkpoints Saved:** `train_end_to_end` overwrites only `best_epoch`, so epoch-by-epoch representation trajectories could not be inspected without new training (documented per Section 10).
4. **Classifier Readout Simplicity (Intentional Controlled Design):** The frozen linear vs. MLP probe gap (`~33.5%` → `~49.5%` participant-matched AP, `+16.0 pp`) confirms that `concat(h_A, h_B)` relies heavily on the MLP's hidden layer to synthesize pairwise interactions; explicit interaction features `[h_A - h_B; h_A * h_B]` are a well-motivated future ablation (Direction D), not a bug.
