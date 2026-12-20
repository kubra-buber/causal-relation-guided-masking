# Causal-Relation-Guided Masking for Intermediate Pre-training

Code, configurations, tests, and summary artifacts for the CMPE 586 (Special Topics: Transformer-Based Pre-training Methods in NLP, Boğaziçi University) course project investigating causal-relation-guided intermediate pre-training for Event Causality Identification (ECI).

## Research Question

> **Does using causal annotations to guide masked language modeling (MLM) target selection during intermediate pre-training improve downstream event causality identification beyond generic event masking under the same training data and masking budget?**

We also examine a follow-up question motivated by the masking results:

> **Does adding an explicit directional causal-relation objective to intermediate MLM improve frozen event representations, directional discrimination, and cross-corpus transfer?**

## Abstract & Main Findings

This project evaluates whether prioritizing causally participating event triggers (`M3`) or masking one endpoint of true causal pairs while keeping its causal partners visible (`M5`) improves ECI on **MAVEN-ERE v1.0** using **DistilRoBERTa-base**, relative to generic event masking (`M2a`) and matched shuffled-annotation controls (`M4`, `M6`) under an identical 15% MLM rate and exact dynamic-programming 25% shared event-token quota. We then test an explicit directional causal-relation auxiliary objective (`M7`) against generic event MLM (`M2b`) and a degree-/proximity-controlled rewired relation graph (`M8`), and evaluate cross-corpus transfer on **EventStoryLine v0.9**.

Key findings:

- **No downstream advantage for pure causal masking (negative result):** Across three random seeds (`42, 137, 2026`) on the locked MAVEN-ERE held-out set (`710` documents), neither causal-participant masking (`M3`: `36.49%` F1) nor causal-pair masking (`M5`: `36.74%` F1) improves fine-tuned ECI over generic event masking (`M2a`: `36.78%` F1) or matched shuffled controls (`M4`: `36.95%` F1; `M6`: `36.89%` F1). All four primary paired F1 contrasts are negative and non-significant after Holm correction (`p_Holm >= 0.072`).
- **Robustness ablations do not overturn the negative result:** Independent implementation audits (`0.0` max weight-transfer error), parameter-matched relational readouts (`+1.19` pp F1 uniformly across conditions), reduced downstream supervision (`10%`, `25%`), and 6× longer intermediate MLM training (`500 → 3,000` updates) do not produce a consistent causal-masking advantage. Proximity-matched diagnostics further show that `M5`'s causal-trigger MLM accuracy gain (`61.24%` vs. `59.29%` for `M6` at seed 42) is partly confounded by trigger proximity (`+0.00392` cross-entropy, 95% CI `[-0.00209, +0.01019]`).
- **Explicit relational supervision improves frozen representations and directional transfer, but not fine-tuned F1:** Adding a directional pairwise relation loss (`M7`, `λ = 1.0`, auxiliary head discarded before downstream training) improves MAVEN-ERE development frozen F1 by **`+1.85` pp** over `M2b` (`p_Holm < 0.001`) and **`+0.71` pp** over rewired control `M8` (`p_Holm = 0.029`), and improves independent Layer-6 directional probe F1 by `+1.05` pp over `M8`. However, the gain disappears under full fine-tuning (`36.73%` vs. `37.04%` / `37.17%`) and under a strictly matched 25% annotation budget (`31.90%` vs. `32.32%` / `32.34%`).
- **Mixed cross-corpus transfer to EventStoryLine v0.9 (20 unseen news topics):** `M7` transfers strong directional ranking accuracy (`+4.89` pp over `M2b`, `+3.01` pp over `M8`, 3/3 seeds) and participant-matched edge AP (`+1.67` pp / `+0.62` pp) in independent Layer-6 linear probes, but does not improve standard undirected E2E F1 (`37.33%` vs. `38.33%` `M2b` and `38.11%` `M8`, `p_Holm = 0.610`). Pure masking policies (`M3`, `M5`) show no consistent transfer advantage.

## Experimental Conditions (`M0`–`M8`)

All models share the `distilroberta-base` encoder (`L = 512` non-overlapping windows, `15%` MLM rate, `80/10/10` corruption, `500` optimizer updates, effective batch size `32` for main comparisons). `M4`, `M6`, and `M8` serve as matched counterfactual controls for `M3`, `M5`, and `M7`.

| ID | Method | Description | Primary Role |
|---|---|---|---|
| **M0** | Base model | Unadapted `distilroberta-base` encoder (no intermediate training) | Pre-adaptation baseline |
| **M1** | Random MLM | Uniform random subword masking (`15%` rate) | Domain-adaptation baseline |
| **M2** (`M2a` / `M2b`) | Generic event MLM | Complete event-trigger masking under shared `25%` event budget (`E <= R`) | Generic event-aware baseline |
| **M3** | Causal participants | Maximizes causal-participant trigger tokens within the same quota `E` | Participant-guided masking |
| **M4** | Shuffled participants | Identical algorithm to `M3` with document-level shuffled participation labels | Control for `M3` |
| **M5** | Causal pairs | Independent-set masking on the true causal graph to keep causal partners visible | Pair-guided masking |
| **M6** | Shuffled pairs | Identical algorithm to `M5` on a structure-matched shuffled causal graph | Control for `M5` |
| **M7** | True relation objective | `M2b` event MLM + directional causal-relation auxiliary loss (true edges, `λ = 1.0`) | Explicit relational supervision |
| **M8** | Rewired relation objective | `M2b` event MLM + identical auxiliary loss on a rewired graph (`0.00%` true-edge overlap) | Control for `M7` |

### Note on `M2a` vs. `M2b` Naming

In the final report, the generic event MLM baseline is split into **`M2a`** and **`M2b`** so each experimental arm is compared strictly against its pipeline-matched control:

- **`M2a`** — Generic event MLM trained under the pure masking pipeline (500-update `M1`–`M6` campaign). In code, configs, and CSV outputs, this condition is identified as **`M2`** in Stages 2–10 (`reports/stage2/` through `reports/stage10/`) and **`M2-S9B`** in the EventStoryLine transfer scripts/CSVs (`configs/stage12.yaml`, `reports/stage12/`).
- **`M2b`** — Fresh generic event MLM trained under the joint-objective pipeline with identical data order, masks, RNG streams, and software environment as `M7` and `M8`. In code, configs, and CSV outputs, this condition is identified as **`M2`** in Stage 11 (`configs/stage11.yaml`, `reports/stage11/`) and **`M2-S11`** in Stage 12 (`configs/stage12.yaml`, `reports/stage12/`).

## Headline Results Summary

### MAVEN-ERE Held-Out Evaluation (710 Documents, Fine-Tuned `relational_h128`, 3 Seeds)

| Condition | E2E F1 Mean ± SD (%) | E2E AP Mean ± SD (%) | Frozen F1 (%) | Frozen AP (%) |
|---|---:|---:|---:|---:|
| **M0** (Base) | `36.87 ± 0.36` | `29.64 ± 0.33` | `31.84 ± 0.31` | `24.67 ± 0.29` |
| **M1** (Random MLM) | `36.86 ± 0.11` | `29.51 ± 0.21` | `32.45 ± 0.79` | `25.62 ± 0.39` |
| **M2a** (Generic Event) | `36.78 ± 0.23` | `29.56 ± 0.17` | `32.28 ± 0.25` | `25.83 ± 0.20` |
| **M3** (Causal Participants) | `36.49 ± 0.53` | `29.45 ± 0.37` | `32.76 ± 0.50` | `25.75 ± 0.41` |
| **M4** (Shuffled Participants) | `36.95 ± 0.17` | `29.45 ± 0.27` | `32.62 ± 0.76` | `25.77 ± 0.38` |
| **M5** (Causal Pairs) | `36.74 ± 0.18` | `29.56 ± 0.16` | `32.73 ± 0.57` | `25.82 ± 0.37` |
| **M6** (Shuffled Pairs) | `36.89 ± 0.28` | `29.63 ± 0.06` | `32.96 ± 0.70` | `25.84 ± 0.23` |

### Explicit Relational Supervision (MAVEN-ERE Internal Dev) & EventStoryLine v0.9 Transfer (3 Seeds)

| Condition | MAVEN Dev Frozen F1 / AP (%) | MAVEN Dev FT F1 / AP (%) | MAVEN Dir. Probe F1 (%) | ESL Frozen F1 / AP (%) | ESL FT F1 / AP (%) | ESL Dir. Probe Acc. (%) |
|---|---:|---:|---:|---:|---:|---:|
| **M2b** (Generic Event MLM) | `34.19 / 27.47` | `37.04 / 30.87` | `90.85` | `38.33 / 30.84` | `36.26 / 30.84` | `65.03` |
| **M8** (Rewired Relation Aux) | `35.33 / 28.18` | `37.17 / 30.88` | `90.93` | `38.11 / 31.26` | `38.00 / 32.45` | `66.91` |
| **M7** (True Relation Aux) | **`36.04 / 29.26`** | `36.73 / 30.61` | **`91.99`** | `37.33 / 31.49` | `37.32 / 31.70` | **`69.91`** |

*(MAVEN-ERE uses directed event-level ECI; EventStoryLine v0.9 uses undirected mention-level 5-fold topic-disjoint CV. Raw F1 values are not directly comparable across corpora.)*

## Repository Structure

```text
.
├── configs/                        # YAML configurations for all experimental phases (stage1.yaml .. stage12.yaml)
├── data/
│   └── splits/                     # Deterministic document-ID split manifests only (no raw corpus text)
├── src/                            # Core library: tokenization, DP masking, pair masking, trainers, probes, plotting
├── scripts/                        # Reproducible CLI entry points and final-report figure generator
├── tests/                          # Automated unit and integration test suite (100 tests)
├── reports/
│   ├── final_report_figures/       # Clean presentation-revised PDF figures matching the final report
│   └── stage1/ .. stage12/         # Compact CSV/JSON tables, audits, summaries, and figures
├── requirements.txt                # Pinned Python dependencies
└── README.md
```

**Excluded from Git (see `.gitignore`):** virtual environments (`.venv/`), downloaded raw datasets (`data/raw/`), processed token/window caches (`data/processed/`), trained model checkpoints (`checkpoints/`, ~48 GB locally), raw per-pair prediction dumps (`reports/**/*.jsonl`, ~21 GB locally), and machine-specific execution logs (`execution_log.json`).

## Environment Setup

Tested on Linux with Python 3.13 and CUDA-enabled PyTorch (see `requirements.txt` for exact pinned versions):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you prefer not to activate the virtual environment, prefix commands with `.venv/bin/python` as shown below.

## Dataset Acquisition

Raw corpora are **not redistributed** in this repository and must be downloaded from their official distributions:

1. **MAVEN-ERE v1.0** (from [`THU-KEG/MAVEN-ERE`](https://github.com/THU-KEG/MAVEN-ERE)):
   ```bash
   mkdir -p data/raw/maven_ere
   .venv/bin/gdown "https://drive.google.com/uc?id=1fxomYO6zPl5DDrDr_HeWFK14s8BpW1z-" -O data/raw/maven_ere/MAVEN-ERE.zip
   unzip -o data/raw/maven_ere/MAVEN-ERE.zip -d data/raw/maven_ere/
   ```

2. **EventStoryLine v0.9** (from [`tommasoc80/EventStoryLine`](https://github.com/tommasoc80/EventStoryLine), CC BY 3.0):
   ```bash
   mkdir -p data/raw/esl
   curl -L https://github.com/tommasoc80/EventStoryLine/archive/refs/heads/master.tar.gz -o data/raw/esl/EventStoryLine-master.tar.gz
   tar -xzf data/raw/esl/EventStoryLine-master.tar.gz -C data/raw/esl/
   ```

`distilroberta-base` weights and tokenizer are downloaded automatically from Hugging Face Hub on first run.

## Reproducing the Experiments

All commands below have been verified against the repository's actual CLI definitions. Internal `stage*` filenames are retained in commands to match the codebase and saved configurations.

### 1. Data Preparation, Masking Audits, and Downstream Dataset Construction

```bash
# MAVEN-ERE parsing, leakage-safe splitting, alignment, and L=512 coverage audit
.venv/bin/python scripts/prepare_data.py --config configs/stage1.yaml
.venv/bin/python scripts/run_coverage_audit.py --config configs/stage1.yaml

# Controlled shared-budget masking audit (M1-M4, 44,820 realizations)
.venv/bin/python scripts/run_masking_audit.py --config configs/stage2.yaml

# Directional event-pair downstream dataset and non-neural sanity baselines
.venv/bin/python scripts/prepare_downstream_data.py --config configs/stage3.yaml
.venv/bin/python scripts/run_downstream_audit.py --config configs/stage3.yaml
.venv/bin/python scripts/run_sanity_baselines.py --config configs/stage3.yaml
```

### 2. Pure MLM Causal Masking: Seed-42 Pilots, Implementation Audit, and Ablations

```bash
# Unadapted M0 baseline and matched 500-update M1-M4 intermediate MLM + downstream comparison (seed 42)
.venv/bin/python scripts/profile_downstream_training.py --config configs/stage4.yaml
.venv/bin/python scripts/train_downstream.py --config configs/stage4.yaml --mode full_m0_stage4
.venv/bin/python scripts/run_stage5.py --config configs/stage5.yaml
.venv/bin/python scripts/run_stage6.py --config configs/stage6.yaml
.venv/bin/python scripts/analyze_stage6.py --config configs/stage6.yaml

# Independent weight-transfer audit, Layer-6 representation similarity, and linear probes
.venv/bin/python scripts/run_stage7_audit.py --config configs/stage7.yaml

# Reduced downstream supervision (10%, 25%, 100%) and parameter-matched relational readout ablation
.venv/bin/python scripts/run_stage8a.py --config configs/stage8a.yaml

# Causal-pair independent-set masking (M5) vs. shuffled-edge control (M6), seed 42
.venv/bin/python scripts/run_stage8b.py --config configs/stage8b.yaml --phase all

# Longer intermediate MLM scaling (500 -> 1,500 -> 3,000 updates, M1-M6, seed 42)
.venv/bin/python scripts/run_stage9a.py --config configs/stage9a.yaml --phase all
```

### 3. Multi-Seed Confirmation and Locked Held-Out Evaluation on MAVEN-ERE

```bash
# Multi-seed intermediate MLM + downstream evaluation (M0-M6 x seeds 42, 137, 2026 on internal_dev)
.venv/bin/python scripts/run_stage9b.py --config configs/stage9b.yaml --phase all

# Locked one-shot held-out evaluation (84 verified checkpoints, zero retraining or threshold tuning)
.venv/bin/python scripts/run_stage10.py --config configs/stage10.yaml --phase verify
.venv/bin/python scripts/run_stage10.py --config configs/stage10.yaml --phase infer --allow-held-out --device cuda
.venv/bin/python scripts/run_stage10.py --config configs/stage10.yaml --phase analyze --allow-held-out
```

### 4. Explicit Directional Causal-Relation Auxiliary Supervision (`M2b`, `M7`, `M8`)

```bash
# Pair-sampling / rewiring audit and 50-update gradient-balance pilot (freezes lambda = 1.0)
.venv/bin/python scripts/run_stage11.py --config configs/stage11.yaml --phase audit
.venv/bin/python scripts/run_stage11.py --config configs/stage11.yaml --phase pilot --device cuda

# Joint intermediate pre-training (15 encoders) and downstream supervision / budget-matched experiments (66 runs)
.venv/bin/python scripts/run_stage11.py --config configs/stage11.yaml --phase train_mlm --device cuda
.venv/bin/python scripts/run_stage11.py --config configs/stage11.yaml --phase train_downstream --device cuda
.venv/bin/python scripts/run_stage11.py --config configs/stage11.yaml --phase analyze --device cuda
```

### 5. External Cross-Corpus Transfer on EventStoryLine v0.9

```bash
# Parse ESL v0.9, verify zero MAVEN-ERE train overlap, check 27 encoder hashes, and run dev-only pilot
.venv/bin/python scripts/run_stage12.py --config configs/stage12.yaml --phase prepare
.venv/bin/python scripts/run_stage12.py --config configs/stage12.yaml --phase pilot --device cuda

# 5-fold topic-disjoint CV (primary M0/M2b/M7/M8 + secondary M2a/M3-M6; space-separated --conditions)
.venv/bin/python scripts/run_stage12.py --config configs/stage12.yaml --phase train --conditions M0 M2-S11 M7 M8 --device cuda
.venv/bin/python scripts/run_stage12.py --config configs/stage12.yaml --phase train --conditions M2-S9B M3 M4 M5 M6 --device cuda

# Pooled OOF metrics, topic/document bootstraps, and independent ESL Layer-6 probes
.venv/bin/python scripts/run_stage12.py --config configs/stage12.yaml --phase analyze --device cuda
```

### 6. Regenerating Final-Report Publication Figures

To regenerate the clean PDF figures in `reports/final_report_figures/` directly from the saved CSV/JSON tables (no GPU or datasets required):

```bash
.venv/bin/python scripts/generate_final_report_figures.py --out-dir reports/final_report_figures
```

## Running the Automated Test Suite

Run all 100 unit and integration tests covering masking invariants, dynamic-programming budget matching, graph rewiring, weight transfer, frozen-encoder immutability, held-out safety guards, and evaluation metrics:

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests/
```

## Hardware and Storage Requirements

- **Hardware used:** Single NVIDIA RTX 3060 Laptop GPU (6 GB VRAM) for early single-seed phases and a laboratory workstation with two NVIDIA RTX 4090 GPUs (24 GB VRAM each) for multi-seed training, auxiliary-objective experiments, and 270-run EventStoryLine cross-validation.
- **Optimization & resumability:** Mixed precision (`FP16`), dynamic padding, gradient accumulation, atomic checkpointing, and completed-run skip logic are built into the training scripts.
- **Disk footprint if reproducing everything from scratch:** Expect ~48 GB for all intermediate and downstream checkpoints (`checkpoints/`), ~1.6 GB for raw and processed datasets (`data/`), and ~21 GB if retaining all per-pair `.jsonl` prediction dumps.

## Licenses and Acknowledgments

- **MAVEN-ERE v1.0:** Distributed by THU-KEG ([`THU-KEG/MAVEN-ERE`](https://github.com/THU-KEG/MAVEN-ERE)) for research purposes; subject to the original authors' license terms. Raw corpus files are excluded from this repository.
- **EventStoryLine v0.9:** Distributed under the **Creative Commons Attribution 3.0 Unported (CC BY 3.0)** license ([`tommasoc80/EventStoryLine`](https://github.com/tommasoc80/EventStoryLine)); raw files are excluded from this repository and downloaded directly from the official archive.
- **Pretrained Backbone:** `distilroberta-base` (Hugging Face / Sanh et al., 2019), released under the **Apache 2.0** license.
- **Core Dependencies:** PyTorch (BSD-3-Clause), Hugging Face Transformers & Tokenizers (Apache 2.0), NumPy / SciPy / Pandas (BSD-3-Clause), Matplotlib (PSF/BSD-compatible), PyYAML & pytest (MIT).
