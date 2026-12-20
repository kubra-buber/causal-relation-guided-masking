# Stage 9B — Multi-Seed Hypothesis Assessment

**Primary Classification:** Outcome D (No consistent causal-guidance benefit across seeds); Outcome C (Modest general domain/event MLM gain without causal specificity)

## 1. Key Multi-Seed Contrasts (Primary: Fine-Tuned `relational_h128`, `internal_dev`, 3 Seeds)

| Comparison | 3-Seed Mean ΔF1 ± SD (pp) | Seeds > 0 | Seed-Avg Doc-Boot 95% CI (F1) | 3-Seed Mean ΔAP ± SD (pp) | Seeds > 0 | Seed-Avg Doc-Boot 95% CI (AP) |
|---|---:|---:|---|---:|---:|---|
| **M3 - M2** | `-0.05 ± 0.36` | `1/3` | `[-0.52, +0.44]` (`p=0.889`) | `-0.10 ± 0.31` | `1/3` | `[-0.45, +0.28]` (`p=0.633`) |
| **M3 - M4** | `+0.06 ± 0.30` | `2/3` | `[-0.44, +0.61]` (`p=0.779`) | `+0.14 ± 0.56` | `1/3` | `[-0.19, +0.47]` (`p=0.461`) |
| **M5 - M6** | `-0.03 ± 0.22` | `2/3` | `[-0.48, +0.44]` (`p=0.924`) | `+0.27 ± 0.26` | `3/3` | `[-0.11, +0.66]` (`p=0.165`) |
| **M5 - M2** | `+0.09 ± 0.43` | `2/3` | `[-0.35, +0.59]` (`p=0.719`) | `+0.04 ± 0.29` | `2/3` | `[-0.33, +0.45]` (`p=0.794`) |
| **M5 - M3** | `+0.14 ± 0.25` | `2/3` | `[-0.35, +0.59]` (`p=0.572`) | `+0.14 ± 0.41` | `2/3` | `[-0.10, +0.40]` (`p=0.241`) |
| **M1 - M0** | `+0.26 ± 0.27` | `2/3` | `[-0.23, +0.76]` (`p=0.284`) | `+0.16 ± 0.62` | `1/3` | `[-0.34, +0.64]` (`p=0.505`) |
| **M2 - M1** | `-0.15 ± 0.23` | `1/3` | `[-0.66, +0.33]` (`p=0.588`) | `+0.25 ± 0.43` | `2/3` | `[-0.27, +0.68]` (`p=0.323`) |
| **M6 - M3** | `+0.17 ± 0.17` | `2/3` | `[-0.31, +0.65]` (`p=0.577`) | `-0.12 ± 0.21` | `1/3` | `[-0.56, +0.31]` (`p=0.567`) |

## 2. Uncertainty Scope
- **Document-sampling uncertainty (`95%` doc-bootstrap CI):** Conditional on the 3 trained model replications across the `291` `internal_dev` documents.
- **Seed variability (`3-seed SD`):** Observed spread across complete training replications (`42, 137, 2026`). With `n = 3` seeds, universal equivalence claims across unseen seeds are not warranted.
- **Objective mismatch caution:** Negative pure-MLM masking results establish that pure token-level causal/edge masking did not reliably outperform generic or shuffled controls under this setup; they do not by themselves prove an auxiliary relational objective will succeed without separate experimentation.
