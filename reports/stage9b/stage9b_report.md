# Stage 9B Report — Multi-Seed Confirmation of Causal-Guided Masking

**Date:** 2026-12-17  
**Seeds:** `42` (reused & verified from Stages 4–8B), `137` (new), `2026` (new)  
**MLM Budget:** Locked dedicated `500`-update schedule (`12` new MLM runs + `6` reused seed-42 MLM runs)  
**Downstream Matrix:** `7` conditions × `3` seeds × `2` readouts × `2` modes (`84` evaluations; `56` new + `28` reused)  
**Held-Out Status:** **`held_out_eval_accessed = false`**

---

## 1. Executive Verdict
- **Outcome Classification:** Outcome D (No consistent causal-guidance benefit across seeds); Outcome C (Modest general domain/event MLM gain without causal specificity).
- **Hardware & Runtime Provenance:** Seed `42` checkpoints were reused & SHA-256 verified from Stages 4–8B (local RTX 3060 Laptop GPU, `torch 2.15.0+cu132`); seeds `137` and `2026` (`12` MLM + `56` downstream + `mlm_diag`) executed in parallel across `2 × NVIDIA GeForce RTX 4090 (24 GB)` on `neonmind` (`torch 2.5.1+cu121`, `transformers 4.57.6`) with exact Stage-5 `distilroberta-base` initial-state SHA-256 parity (`13df275227f515d2`). Total recorded compute across phases (`audit` + parallel remote workers + local `analyze`) = `195.03` worker-minutes (`0` AMP skips, `0` masking violations, `56/56` synced downstream checkpoint SHA-256 verified).

## 2. Multi-Seed Masking Audit, MLM Validation & Mechanistic Diagnostics
- **Masking parity (`masking_audit.csv`):** All `3` seeds passed `exposure_order`, `event_quota`, and `non_event` parity with `0` violations. `M2–M6` held identical event shares per seed (`24.85–24.86%`). `M5` sustained `92.79%–92.95%` post-corruption any-partner visibility (`90.46%–90.68%` all-partner) vs `M6` (`66.70%–66.97%` / `36.15%–36.81%`) and `M3` (`38.84%–38.99%` / `15.09%–15.36%`), with `M5 vs M6` event Jaccard `0.3919–0.3943` and `6.26%–6.40%` identical corrupted sequences. The known structural proximity confounder persisted identically across seeds (`M5` `51.7%–52.2%` within-sentence, mean `53.3–53.8` tokens vs `M6` `16.9%–17.0%`, mean `77.6–78.1` tokens).
- **Fixed-dev MLM reconstruction (`mlm_results.csv`):** `M5` reproduced the highest true-causal MLM accuracy on all `3` seeds (`61.24%`, `60.71%`, `61.06%`; 3-seed mean **`61.00%`**) vs `M6` (`59.29%`, `60.18%`, `59.12%`; mean **`59.53%`**), `M3` (`60.00%`, `60.18%`, `60.18%`; mean `60.12%`), and `M2` (`59.65%`, `60.18%`, `60.35%`; mean `60.06%`), while overall MLM CE remained best for random `M1` (`1.5217–1.5246` vs `1.5448–1.5495` for `M2–M6`).
- **Partner-visibility MLM diagnostic (`partner_visibility_summary.json`):** Across `3` seeds, `M5 − M6` partner sensitivity ΔCE averaged `+0.00411` (`95% CI [+0.00094, +0.00738]`, `p = 0.011`) on `all_paired` (`n = 1,123`), but dropped below significance on the `proximity_matched_common_support` subset (`n = 375`, `201` docs: `+0.00392`, `95% CI [-0.00209, +0.01019]`, `p = 0.175`, with seed `137` negative at `-0.00182`).
- **Layer-6 representations & linear probes (`representation_similarity.csv`, `diagnostic_probe_results.csv`):** Across all `3` seeds, pre-FT Layer-6 `true_causal_trigger` representations stayed tightly clustered (`M3 vs M2`: `rel_L2 = 3.84%–4.05%`, `CKA = 0.9991`; `M3 vs M4`: `4.14%–4.16%`, `CKA = 0.9990`; `M5 vs M6`: `3.48%–3.52%`, `CKA = 0.9992`). Linear Probe A (causal participation AP: `73.21–73.53%`), Probe B (participant-matched edge AP: `33.20–33.73%`), and Probe C (reverse-direction rank acc: `90.61–91.14%`) showed no consistent advantage for `M3` or `M5` over `M2`/`M6` (e.g., Probe B 3-seed mean: `M6 = 33.64%`, `M2 = 33.54%`, `M5 = 33.54%`, `M3 = 33.50%`).

## 3. Aggregate Downstream Results Across 3 Seeds (`internal_dev`, %)

### Table 2A — Primary Readout (`relational_h128`, Fine-Tuned & Frozen)

| Mode | Cond. | F1 Mean ± SD [min, max] | AP Mean ± SD [min, max] | PM-Edge AP Mean ± SD | Dir. Acc Mean ± SD |
|---|---|---:|---:|---:|---:|
| `finetuned` | **M0** | `36.89 ± 0.28` `[36.60, 37.17]` | `30.29 ± 0.44` `[29.85, 30.73]` | `54.92 ± 0.04` | `94.35 ± 0.13` |
| `finetuned` | **M1** | `37.15 ± 0.13` `[37.04, 37.29]` | `30.45 ± 0.33` `[30.09, 30.72]` | `54.86 ± 0.55` | `94.07 ± 0.07` |
| `finetuned` | **M2** | `37.00 ± 0.36` `[36.76, 37.41]` | `30.70 ± 0.29` `[30.47, 31.03]` | `55.40 ± 0.47` | `94.15 ± 0.22` |
| `finetuned` | **M3** | `36.96 ± 0.36` `[36.54, 37.20]` | `30.60 ± 0.59` `[30.05, 31.21]` | `55.10 ± 0.37` | `94.22 ± 0.07` |
| `finetuned` | **M4** | `36.89 ± 0.09` `[36.81, 36.98]` | `30.46 ± 0.22` `[30.25, 30.69]` | `55.36 ± 0.43` | `94.31 ± 0.17` |
| `finetuned` | **M5** | `37.10 ± 0.18` `[36.96, 37.30]` | `30.74 ± 0.51` `[30.29, 31.29]` | `55.04 ± 0.26` | `94.24 ± 0.03` |
| `finetuned` | **M6** | `37.12 ± 0.23` `[36.86, 37.31]` | `30.47 ± 0.63` `[30.06, 31.20]` | `55.18 ± 0.88` | `94.33 ± 0.04` |
| `frozen` | **M0** | `33.93 ± 0.11` `[33.84, 34.05]` | `26.85 ± 0.41` `[26.54, 27.32]` | `49.88 ± 0.52` | `92.59 ± 0.24` |
| `frozen` | **M1** | `34.02 ± 0.36` `[33.71, 34.41]` | `27.00 ± 0.49` `[26.66, 27.56]` | `50.65 ± 0.64` | `92.30 ± 0.35` |
| `frozen` | **M2** | `34.29 ± 0.46` `[34.00, 34.83]` | `27.42 ± 0.35` `[27.09, 27.79]` | `50.99 ± 0.60` | `92.63 ± 0.19` |
| `frozen` | **M3** | `34.15 ± 0.38` `[33.89, 34.58]` | `27.23 ± 0.47` `[26.90, 27.77]` | `50.88 ± 0.84` | `92.59 ± 0.30` |
| `frozen` | **M4** | `34.20 ± 0.22` `[33.95, 34.39]` | `27.24 ± 0.53` `[26.78, 27.83]` | `50.81 ± 0.76` | `92.53 ± 0.32` |
| `frozen` | **M5** | `34.09 ± 0.24` `[33.82, 34.24]` | `27.24 ± 0.37` `[26.97, 27.67]` | `50.86 ± 0.67` | `92.63 ± 0.22` |
| `frozen` | **M6** | `34.09 ± 0.34` `[33.86, 34.48]` | `27.35 ± 0.28` `[27.12, 27.66]` | `50.95 ± 0.74` | `92.65 ± 0.37` |

### Table 2B — Reference Readout (`concat_h256`, Fine-Tuned & Frozen)

| Mode | Cond. | F1 Mean ± SD [min, max] | AP Mean ± SD [min, max] | PM-Edge AP Mean ± SD |
|---|---|---:|---:|---:|
| `finetuned` | **M0** | `36.03 ± 0.14` `[35.86, 36.13]` | `28.88 ± 0.38` `[28.65, 29.32]` | `53.48 ± 0.47` |
| `finetuned` | **M1** | `36.16 ± 0.25` `[36.01, 36.46]` | `29.65 ± 1.20` `[28.88, 31.03]` | `53.22 ± 0.94` |
| `finetuned` | **M2** | `36.25 ± 0.30` `[35.91, 36.48]` | `29.85 ± 1.24` `[28.65, 31.12]` | `53.90 ± 0.61` |
| `finetuned` | **M3** | `36.12 ± 0.34` `[35.75, 36.42]` | `29.57 ± 1.38` `[28.76, 31.16]` | `53.48 ± 0.55` |
| `finetuned` | **M4** | `36.17 ± 0.26` `[35.93, 36.44]` | `29.97 ± 0.98` `[28.99, 30.95]` | `53.88 ± 0.51` |
| `finetuned` | **M5** | `36.18 ± 0.42` `[35.70, 36.52]` | `29.62 ± 1.37` `[28.65, 31.18]` | `53.43 ± 0.86` |
| `finetuned` | **M6** | `36.23 ± 0.22` `[35.97, 36.36]` | `28.73 ± 0.84` `[27.96, 29.64]` | `53.45 ± 0.69` |
| `frozen` | **M0** | `32.64 ± 0.38` `[32.36, 33.07]` | `25.55 ± 0.21` `[25.31, 25.70]` | `48.03 ± 0.33` |
| `frozen` | **M1** | `33.16 ± 0.19` `[33.04, 33.38]` | `26.02 ± 0.19` `[25.86, 26.23]` | `49.03 ± 0.03` |
| `frozen` | **M2** | `33.14 ± 0.24` `[32.99, 33.42]` | `26.13 ± 0.46` `[25.61, 26.51]` | `49.17 ± 0.17` |
| `frozen` | **M3** | `33.29 ± 0.43` `[32.96, 33.78]` | `26.02 ± 0.34` `[25.63, 26.29]` | `49.23 ± 0.28` |
| `frozen` | **M4** | `33.10 ± 0.33` `[32.72, 33.32]` | `26.16 ± 0.46` `[25.64, 26.54]` | `49.13 ± 0.17` |
| `frozen` | **M5** | `33.25 ± 0.29` `[33.03, 33.58]` | `26.17 ± 0.10` `[26.05, 26.23]` | `49.17 ± 0.15` |
| `frozen` | **M6** | `33.27 ± 0.36` `[32.96, 33.66]` | `26.16 ± 0.12` `[26.01, 26.23]` | `49.19 ± 0.19` |

## 4. Figures (`reports/stage9b/figures/`, PNG + PDF)
1. `fig1_downstream_f1_ap_multiseed` — Downstream F1 & AP across `M0–M6` and all 3 seeds (mean ± seed SD + individual seeds).
2. `fig2_paired_effects_multiseed` — Paired contrasts (`M3 vs M2/M4`, `M5 vs M2/M6/M3`, `M1−M0`, `M2−M1`, `M6−M3`) with 3-seed points and seed-averaged 95% doc-bootstrap CIs.
3. `fig3_frozen_vs_finetuned_multiseed` — Frozen vs Fine-Tuned (`relational_h128`, 3-seed mean ± SD).
4. `fig4_relational_vs_concat_multiseed` — `relational_h128` vs `concat_h256` (Fine-Tuned, 3-seed mean ± SD).
5. `fig5_mlm_accuracy_vs_downstream` — Causal-trigger MLM accuracy vs downstream E2E AP and PM-Edge AP.
6. `fig6_pm_edge_and_directionality` — Participant-matched causal edge AP and reverse-direction rank accuracy across `M0–M6`.
7. `fig7_partner_visibility_multiseed` — `all_paired` vs `proximity_matched_common_support` partner-visibility MLM sensitivity across all 3 seeds.

## 5. Answers to the 10 Stage 9B Questions

1. **Are the previous single-seed findings reproducible?** Yes — across seeds `42, 137, 2026`, the overall performance hierarchy (`relational_h128` > `concat_h256` by ~`+0.8–1.0 pp` F1 and `+0.7–1.7 pp` AP, fine-tuned > frozen, generic event MLM `M2 > M1` in frozen `relational_h128` AP by `+0.42 pp` [`p=0.005`, `3/3` seeds], and tight clustering of `M1–M6` after fine-tuning) reproduces cleanly without any causal-specific breakthrough.
2. **Does `M3` consistently outperform `M2` and `M4`?** No. In primary fine-tuned `relational_h128`, `M3 − M2 = -0.05 ± 0.36 pp` F1 (`1/3` seeds > 0, seed-avg doc CI `[-0.52, +0.44]`, `p=0.889`) and `-0.10 ± 0.31 pp` AP (`1/3`, `p=0.633`); `M3 − M4 = +0.06 ± 0.30 pp` F1 (`2/3`, `[-0.44, +0.61]`, `p=0.779`) and `+0.14 ± 0.56 pp` AP (`1/3`, `p=0.461`). In frozen `relational_h128`, `M3` slightly trailed `M2` on all `3/3` seeds (`-0.19 pp` AP, `p=0.043`).
3. **Does `M5` consistently outperform `M2` and `M6`?** No. In primary fine-tuned `relational_h128`, `M5 − M6 = -0.03 ± 0.22 pp` F1 (`2/3` seeds > 0, seed-avg doc CI `[-0.48, +0.44]`, `p=0.924`) and `+0.27 ± 0.26 pp` AP (`3/3` seeds > 0, `[-0.11, +0.66]`, `p=0.165`, while PM-Edge AP was `-0.14 ± 0.68 pp`); `M5 − M2 = +0.09 ± 0.43 pp` F1 (`2/3`, `[-0.35, +0.59]`, `p=0.719`) and `+0.04 ± 0.29 pp` AP (`2/3`, `p=0.794`). In frozen `relational_h128`, `M5` trailed `M2` on `3/3` seeds in AP (`-0.18 pp`, `p=0.018`).
4. **How large is training-seed variability relative to the masking effects?** Seed-to-seed standard deviations of paired causal contrasts (`0.22 pp` F1 for `M5−M6`, `0.36 pp` for `M3−M2`, `0.43 pp` for `M5−M2`) are comparable to or larger than the mean observed effects (`-0.05` to `+0.09 pp` F1).
5. **Are causal-trigger reconstruction improvements reproducible?** Partially: `M5` reproduced the highest fixed-dev causal-trigger MLM accuracy on all `3/3` seeds (`61.00%` mean vs `59.53%` for `M6` and `60.06%` for `M2`) and a positive `all_paired` partner-visibility ΔCE (`+0.00411`, `p=0.011`), but once token distance was controlled on `proximity_matched_common_support` (`n = 375`), `M5 − M6` ΔCE was non-significant (`+0.00392`, `95% CI [-0.00209, +0.01019]`, `p=0.175`, negative on seed `137`).
6. **Do reconstruction improvements translate into causal relation identification?** No — `M5`'s higher causal-trigger MLM accuracy did not yield consistent gains in primary fine-tuned F1, participant-matched edge AP (`55.04%` vs `55.40%` `M2`, `55.18%` `M6`), frozen `relational_h128` AP (`27.24%` vs `27.42%` `M2`, `27.35%` `M6`), or Layer-6 linear Probe B (`33.54%` vs `33.64%` `M6`).
7. **Are results consistent across classifier architectures?** Yes on F1 and against `M2` (`concat_h256` fine-tuned `M5 − M6 = -0.05 ± 0.22 pp` F1, `1/3` seeds > 0; `M5 − M2 = -0.07 ± 0.20 pp` F1 and `-0.23 ± 0.79 pp` AP). While `concat_h256` fine-tuned `M5 − M6` AP averaged `+0.89 ± 2.14 pp` (`p=0.006`), that variance was driven by a single F1-checkpoint-selection artifact on seed `2026` where `M6` selected epoch 5 (`36.36%` F1, `27.96%` AP) over epoch 4 (`36.29%` F1, `31.09%` AP vs `M5`'s epoch 4 `31.18%` AP), while on seed `137` `M6` beat `M5` by `+0.98 pp` AP (`29.64%` vs `28.65%`). Thus Stage 8B's isolated `seed=42` `concat_h256` AP bump did not reflect a consistent multi-seed `M5` advantage.
8. **What conclusions are supported, and what uncertainties remain?** Across `3` complete training seeds, neither unary causal-participant masking (`M3`) nor partner-visible causal-pair masking (`M5`) delivers a reproducible downstream ECI advantage over generic (`M2`) or shuffled (`M4`, `M6`) controls, whereas explicit relational readout features (`relational_h128`) and generic event masking (in frozen probes) reproduce reliably. With `n = 3` seeds, very small effects (`<0.5 pp`) cannot be formally ruled out via equivalence testing, and independent generalization on `held_out_eval` remains to be measured in Stage 10.
9. **Is the project ready for independent held-out evaluation?** Yes — all `7` conditions × `3` seeds (`18` MLM encoders + `M0`, `84` downstream checkpoints with locked dev epochs and dev thresholds) are hashed and audited in `final_evaluation_protocol.md`.
10. **Is an auxiliary relational objective scientifically justified as a separate extension?** Yes as an explicitly separate follow-up direction (only after Stage 10 closes the pure-MLM question on `held_out_eval`), since pure token-level MLM masking policies consistently failed to separate from generic/shuffled controls across 3 seeds and all mechanistic diagnostics. Note that this motivates testing an auxiliary objective without proving it will succeed beforehand.
