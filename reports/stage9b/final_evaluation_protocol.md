# Stage 10 — Locked Independent Held-Out Evaluation Protocol (Prepared, Not Executed)

**Status:** LOCKED FOR STAGE 10 — `held_out_eval` (`710` documents) has NOT been accessed or evaluated in Stages 1–9B.

## 1. Locked Experimental Scope
- **Conditions (all 7 retained):** `M0, M1, M2, M3, M4, M5, M6`.
- **Training seeds (all 3 retained):** `42, 137, 2026` (no seed cherry-picking).
- **MLM budget:** Locked dedicated `500`-update intermediate MLM schedule (`distilroberta-base`, `L=512`, `15%` MLM budget, `25%` event cap, `lr=5e-5`, `warmup=50`, `bs=8 x grad_accum=4`).
- **Downstream architectures:**
  - Primary: `relational_h128` (`[h_A; h_B; h_A - h_B; h_A * h_B]`, `Linear(3072,128)->GELU->Dropout(0.1)->Linear(128,1)`), both **fine-tuned** (primary endpoint: event-level E2E F1; complementary: E2E AP) and **frozen**.
  - Reference: `concat_h256` (`[h_A; h_B]`, `Linear(1536,256)->GELU->Dropout(0.1)->Linear(256,1)`), fine-tuned and frozen.
- **Aggregation & unreachable pairs:** `mean_logit` across candidate mention pairs per ordered event pair; cross-window gold pairs absent from candidate generation count strictly as **false negatives** in End-to-End F1/AP.
- **Strict anti-leakage rules:** Use ONLY the `internal_dev`-selected checkpoint epochs and `internal_dev`-selected probability thresholds listed below. Held-out threshold tuning, checkpoint re-selection, or condition pruning are strictly prohibited.

## 2. Primary Causal Comparisons & Statistical Procedure
- Primary contrasts: `M3 − M2`, `M3 − M4`, `M5 − M6`, `M5 − M2`, `M5 − M3`, plus `M1 − M0`, `M2 − M1`, `M6 − M3`.
- Report per-seed held-out F1, AP, precision, recall, participant-matched edge AP, directional rank accuracy, subtype (`CAUSE` / `PRECONDITION`) recall, distance-stratified recall, and Group 0/1/2 FPR.
- Run `2,000`-resample paired document-level bootstraps across the `710` `held_out_eval` documents per seed and seed-averaged using identical document draws.

## 3. Locked MLM Checkpoints & Hashes

| Condition | Seed | Checkpoint Path | Encoder SHA-256 (prefix) |
|---|---:|---|---|
| `M1` | `137` | `checkpoints/stage9b/mlm/M1/seed137` | `1ccbdcf77b07182f` |
| `M1` | `2026` | `checkpoints/stage9b/mlm/M1/seed2026` | `42dbdc8ac65826c7` |
| `M1` | `42` | `checkpoints/stage5/M1/seed42` | `72bc33da94c70792` |
| `M2` | `137` | `checkpoints/stage9b/mlm/M2/seed137` | `cd3b2bdb7abf1d79` |
| `M2` | `2026` | `checkpoints/stage9b/mlm/M2/seed2026` | `9e6febf52cf3beb3` |
| `M2` | `42` | `checkpoints/stage5/M2/seed42` | `d951b4e78f1ced65` |
| `M3` | `137` | `checkpoints/stage9b/mlm/M3/seed137` | `e880f62f22313a35` |
| `M3` | `2026` | `checkpoints/stage9b/mlm/M3/seed2026` | `8519636f629604c4` |
| `M3` | `42` | `checkpoints/stage5/M3/seed42` | `40f1dd47f66b8398` |
| `M4` | `137` | `checkpoints/stage9b/mlm/M4/seed137` | `bfe65df70f161851` |
| `M4` | `2026` | `checkpoints/stage9b/mlm/M4/seed2026` | `fe829350b2332786` |
| `M4` | `42` | `checkpoints/stage5/M4/seed42` | `f111dde99f6ea36c` |
| `M5` | `137` | `checkpoints/stage9b/mlm/M5/seed137` | `c89fc903922325a0` |
| `M5` | `2026` | `checkpoints/stage9b/mlm/M5/seed2026` | `ceac3c9f047d04d3` |
| `M5` | `42` | `checkpoints/stage8b/mlm/M5/seed42` | `4c01b9381a32a7d7` |
| `M6` | `137` | `checkpoints/stage9b/mlm/M6/seed137` | `a05484068c309b7d` |
| `M6` | `2026` | `checkpoints/stage9b/mlm/M6/seed2026` | `fd997cdbf49d8d80` |
| `M6` | `42` | `checkpoints/stage8b/mlm/M6/seed42` | `a81b313b7e2b1bfe` |

## 4. Locked Downstream Checkpoints, Dev Epochs & Dev Thresholds (84 Models)

| Mode | Readout | Condition | Seed | Dev Best Epoch | Dev Threshold | Checkpoint Path | Checkpoint SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---|---|
| `finetuned` | `concat_h256` | `M0` | `42` | `7` | `0.80` | `checkpoints/stage4/M0/finetuned_seed42` | `3d4aa2f4596e04a4` |
| `finetuned` | `concat_h256` | `M0` | `137` | `5` | `0.75` | `checkpoints/stage9b/downstream/concat_h256/M0/finetuned_seed137` | `1748d529fbda8227` |
| `finetuned` | `concat_h256` | `M0` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/concat_h256/M0/finetuned_seed2026` | `43a1f105d2e8e95a` |
| `finetuned` | `concat_h256` | `M1` | `42` | `6` | `0.80` | `checkpoints/stage6/M1/finetuned_seed42` | `c5020c9a53070714` |
| `finetuned` | `concat_h256` | `M1` | `137` | `6` | `0.80` | `checkpoints/stage9b/downstream/concat_h256/M1/finetuned_seed137` | `15d64d25c8d7fa15` |
| `finetuned` | `concat_h256` | `M1` | `2026` | `4` | `0.70` | `checkpoints/stage9b/downstream/concat_h256/M1/finetuned_seed2026` | `b12723d7a7870620` |
| `finetuned` | `concat_h256` | `M2` | `42` | `7` | `0.75` | `checkpoints/stage6/M2/finetuned_seed42` | `465cf19a1cfad4d6` |
| `finetuned` | `concat_h256` | `M2` | `137` | `4` | `0.70` | `checkpoints/stage9b/downstream/concat_h256/M2/finetuned_seed137` | `4ac033f73d5bf07e` |
| `finetuned` | `concat_h256` | `M2` | `2026` | `4` | `0.72` | `checkpoints/stage9b/downstream/concat_h256/M2/finetuned_seed2026` | `2ee7cbeda6b8ecfe` |
| `finetuned` | `concat_h256` | `M3` | `42` | `7` | `0.75` | `checkpoints/stage6/M3/finetuned_seed42` | `0abb6c4020f29907` |
| `finetuned` | `concat_h256` | `M3` | `137` | `6` | `0.80` | `checkpoints/stage9b/downstream/concat_h256/M3/finetuned_seed137` | `3855958c8bd863bf` |
| `finetuned` | `concat_h256` | `M3` | `2026` | `4` | `0.70` | `checkpoints/stage9b/downstream/concat_h256/M3/finetuned_seed2026` | `4010f399a73bfa37` |
| `finetuned` | `concat_h256` | `M4` | `42` | `7` | `0.75` | `checkpoints/stage6/M4/finetuned_seed42` | `4d25d87a4d690cb4` |
| `finetuned` | `concat_h256` | `M4` | `137` | `4` | `0.75` | `checkpoints/stage9b/downstream/concat_h256/M4/finetuned_seed137` | `af41bea317e58dbb` |
| `finetuned` | `concat_h256` | `M4` | `2026` | `4` | `0.73` | `checkpoints/stage9b/downstream/concat_h256/M4/finetuned_seed2026` | `369a0fabdd17e131` |
| `finetuned` | `concat_h256` | `M5` | `42` | `7` | `0.75` | `checkpoints/stage8b/downstream/concat_h256/M5/finetuned_seed42` | `faa4b5a3618851a6` |
| `finetuned` | `concat_h256` | `M5` | `137` | `6` | `0.80` | `checkpoints/stage9b/downstream/concat_h256/M5/finetuned_seed137` | `85c54bc654f67cc6` |
| `finetuned` | `concat_h256` | `M5` | `2026` | `4` | `0.70` | `checkpoints/stage9b/downstream/concat_h256/M5/finetuned_seed2026` | `3019f9196369be59` |
| `finetuned` | `concat_h256` | `M6` | `42` | `7` | `0.75` | `checkpoints/stage8b/downstream/concat_h256/M6/finetuned_seed42` | `5e6b68742237b391` |
| `finetuned` | `concat_h256` | `M6` | `137` | `4` | `0.70` | `checkpoints/stage9b/downstream/concat_h256/M6/finetuned_seed137` | `b26c51f0078d5cae` |
| `finetuned` | `concat_h256` | `M6` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/concat_h256/M6/finetuned_seed2026` | `be2537c35b606a8d` |
| `finetuned` | `relational_h128` | `M0` | `42` | `6` | `0.80` | `checkpoints/stage8a/exp_b/relational_h128/M0/finetuned_seed42` | `71058744f9a372c6` |
| `finetuned` | `relational_h128` | `M0` | `137` | `6` | `0.80` | `checkpoints/stage9b/downstream/relational_h128/M0/finetuned_seed137` | `b81ae4573115d96d` |
| `finetuned` | `relational_h128` | `M0` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M0/finetuned_seed2026` | `491e0c38fb9a9b7d` |
| `finetuned` | `relational_h128` | `M1` | `42` | `6` | `0.80` | `checkpoints/stage8a/exp_b/relational_h128/M1/finetuned_seed42` | `31c6ba2a3f4d3466` |
| `finetuned` | `relational_h128` | `M1` | `137` | `6` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M1/finetuned_seed137` | `93165181821b0643` |
| `finetuned` | `relational_h128` | `M1` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M1/finetuned_seed2026` | `0bfd1ec5530c000a` |
| `finetuned` | `relational_h128` | `M2` | `42` | `8` | `0.75` | `checkpoints/stage8a/exp_b/relational_h128/M2/finetuned_seed42` | `8a9bee68d63d37fc` |
| `finetuned` | `relational_h128` | `M2` | `137` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M2/finetuned_seed137` | `9461b09894ed7b7c` |
| `finetuned` | `relational_h128` | `M2` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M2/finetuned_seed2026` | `9e998943b2e2d3c2` |
| `finetuned` | `relational_h128` | `M3` | `42` | `7` | `0.80` | `checkpoints/stage8a/exp_b/relational_h128/M3/finetuned_seed42` | `73fae4bbbfb95b6b` |
| `finetuned` | `relational_h128` | `M3` | `137` | `6` | `0.80` | `checkpoints/stage9b/downstream/relational_h128/M3/finetuned_seed137` | `4ed74622f6c69d41` |
| `finetuned` | `relational_h128` | `M3` | `2026` | `5` | `0.80` | `checkpoints/stage9b/downstream/relational_h128/M3/finetuned_seed2026` | `e457056729f248a1` |
| `finetuned` | `relational_h128` | `M4` | `42` | `7` | `0.75` | `checkpoints/stage8a/exp_b/relational_h128/M4/finetuned_seed42` | `9d111e4b6d5ff4cf` |
| `finetuned` | `relational_h128` | `M4` | `137` | `8` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M4/finetuned_seed137` | `e0647db0392f6419` |
| `finetuned` | `relational_h128` | `M4` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M4/finetuned_seed2026` | `fb1b7a83e903c79f` |
| `finetuned` | `relational_h128` | `M5` | `42` | `6` | `0.80` | `checkpoints/stage8b/downstream/relational_h128/M5/finetuned_seed42` | `d9eeca846cb0062b` |
| `finetuned` | `relational_h128` | `M5` | `137` | `6` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M5/finetuned_seed137` | `2d65ddcee55e5b41` |
| `finetuned` | `relational_h128` | `M5` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M5/finetuned_seed2026` | `debf35c6c262d6ef` |
| `finetuned` | `relational_h128` | `M6` | `42` | `6` | `0.75` | `checkpoints/stage8b/downstream/relational_h128/M6/finetuned_seed42` | `119c1949d9993920` |
| `finetuned` | `relational_h128` | `M6` | `137` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M6/finetuned_seed137` | `dde7f567e839b6a9` |
| `finetuned` | `relational_h128` | `M6` | `2026` | `5` | `0.75` | `checkpoints/stage9b/downstream/relational_h128/M6/finetuned_seed2026` | `fb3ea5f97e375f35` |
| `frozen` | `concat_h256` | `M0` | `42` | `8` | `0.65` | `checkpoints/stage4/M0/frozen_seed42` | `8ea87566837d2c47` |
| `frozen` | `concat_h256` | `M0` | `137` | `8` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M0/frozen_seed137` | `48727bc42507d7ba` |
| `frozen` | `concat_h256` | `M0` | `2026` | `7` | `0.60` | `checkpoints/stage9b/downstream/concat_h256/M0/frozen_seed2026` | `6b7817b3b4e75f98` |
| `frozen` | `concat_h256` | `M1` | `42` | `8` | `0.65` | `checkpoints/stage6/M1/frozen_seed42` | `54e76429ed36760f` |
| `frozen` | `concat_h256` | `M1` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M1/frozen_seed137` | `d148f9782ea4885a` |
| `frozen` | `concat_h256` | `M1` | `2026` | `7` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M1/frozen_seed2026` | `904f1fdb48cbd1a0` |
| `frozen` | `concat_h256` | `M2` | `42` | `8` | `0.65` | `checkpoints/stage6/M2/frozen_seed42` | `f4ff496d64573494` |
| `frozen` | `concat_h256` | `M2` | `137` | `8` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M2/frozen_seed137` | `41fe207c25ced414` |
| `frozen` | `concat_h256` | `M2` | `2026` | `7` | `0.60` | `checkpoints/stage9b/downstream/concat_h256/M2/frozen_seed2026` | `d4a4228c5e4af14b` |
| `frozen` | `concat_h256` | `M3` | `42` | `8` | `0.65` | `checkpoints/stage6/M3/frozen_seed42` | `dcf0dda6944adf83` |
| `frozen` | `concat_h256` | `M3` | `137` | `8` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M3/frozen_seed137` | `3a3af9e21248b51b` |
| `frozen` | `concat_h256` | `M3` | `2026` | `8` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M3/frozen_seed2026` | `2e245f3f25e6d955` |
| `frozen` | `concat_h256` | `M4` | `42` | `8` | `0.65` | `checkpoints/stage6/M4/frozen_seed42` | `735e168b78517b53` |
| `frozen` | `concat_h256` | `M4` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M4/frozen_seed137` | `10e7fa15369781a6` |
| `frozen` | `concat_h256` | `M4` | `2026` | `7` | `0.68` | `checkpoints/stage9b/downstream/concat_h256/M4/frozen_seed2026` | `30c3a8252e94686b` |
| `frozen` | `concat_h256` | `M5` | `42` | `8` | `0.65` | `checkpoints/stage8b/downstream/concat_h256/M5/frozen_seed42` | `72fe5b211480c65e` |
| `frozen` | `concat_h256` | `M5` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M5/frozen_seed137` | `6ce329a0a7c0f9fd` |
| `frozen` | `concat_h256` | `M5` | `2026` | `8` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M5/frozen_seed2026` | `8cfc9b860f2ded9d` |
| `frozen` | `concat_h256` | `M6` | `42` | `8` | `0.65` | `checkpoints/stage8b/downstream/concat_h256/M6/frozen_seed42` | `602ddab3be84ac00` |
| `frozen` | `concat_h256` | `M6` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M6/frozen_seed137` | `458ebf2f61ffe4a0` |
| `frozen` | `concat_h256` | `M6` | `2026` | `8` | `0.65` | `checkpoints/stage9b/downstream/concat_h256/M6/frozen_seed2026` | `07998982a9d7fa63` |
| `frozen` | `relational_h128` | `M0` | `42` | `8` | `0.70` | `checkpoints/stage8a/exp_b/relational_h128/M0/frozen_seed42` | `16073e745f40fd21` |
| `frozen` | `relational_h128` | `M0` | `137` | `7` | `0.68` | `checkpoints/stage9b/downstream/relational_h128/M0/frozen_seed137` | `95e8651ae2d1587e` |
| `frozen` | `relational_h128` | `M0` | `2026` | `8` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M0/frozen_seed2026` | `52f40a7bed3ad19d` |
| `frozen` | `relational_h128` | `M1` | `42` | `8` | `0.70` | `checkpoints/stage8a/exp_b/relational_h128/M1/frozen_seed42` | `d51fb978aa84cfd0` |
| `frozen` | `relational_h128` | `M1` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M1/frozen_seed137` | `bead7e8291143a6f` |
| `frozen` | `relational_h128` | `M1` | `2026` | `6` | `0.69` | `checkpoints/stage9b/downstream/relational_h128/M1/frozen_seed2026` | `6f05ff42d6e8a8c4` |
| `frozen` | `relational_h128` | `M2` | `42` | `8` | `0.70` | `checkpoints/stage8a/exp_b/relational_h128/M2/frozen_seed42` | `99ed7ac5176dfecf` |
| `frozen` | `relational_h128` | `M2` | `137` | `7` | `0.69` | `checkpoints/stage9b/downstream/relational_h128/M2/frozen_seed137` | `3ae2271320e14791` |
| `frozen` | `relational_h128` | `M2` | `2026` | `7` | `0.70` | `checkpoints/stage9b/downstream/relational_h128/M2/frozen_seed2026` | `a6de2ef21e4556b4` |
| `frozen` | `relational_h128` | `M3` | `42` | `8` | `0.70` | `checkpoints/stage8a/exp_b/relational_h128/M3/frozen_seed42` | `db2943ca4d492a52` |
| `frozen` | `relational_h128` | `M3` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M3/frozen_seed137` | `9888928d6fe7ce73` |
| `frozen` | `relational_h128` | `M3` | `2026` | `8` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M3/frozen_seed2026` | `726643c3e54b6d4c` |
| `frozen` | `relational_h128` | `M4` | `42` | `8` | `0.65` | `checkpoints/stage8a/exp_b/relational_h128/M4/frozen_seed42` | `769f713cee54007f` |
| `frozen` | `relational_h128` | `M4` | `137` | `7` | `0.69` | `checkpoints/stage9b/downstream/relational_h128/M4/frozen_seed137` | `982c7e0e00e83a6b` |
| `frozen` | `relational_h128` | `M4` | `2026` | `7` | `0.70` | `checkpoints/stage9b/downstream/relational_h128/M4/frozen_seed2026` | `7b1f7d99cb478eb5` |
| `frozen` | `relational_h128` | `M5` | `42` | `8` | `0.70` | `checkpoints/stage8b/downstream/relational_h128/M5/frozen_seed42` | `9fd0757510ab2b99` |
| `frozen` | `relational_h128` | `M5` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M5/frozen_seed137` | `cbeab3803890d300` |
| `frozen` | `relational_h128` | `M5` | `2026` | `8` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M5/frozen_seed2026` | `7e70bfe6108b83c4` |
| `frozen` | `relational_h128` | `M6` | `42` | `8` | `0.65` | `checkpoints/stage8b/downstream/relational_h128/M6/frozen_seed42` | `fcb03694ff44e3d8` |
| `frozen` | `relational_h128` | `M6` | `137` | `7` | `0.65` | `checkpoints/stage9b/downstream/relational_h128/M6/frozen_seed137` | `9476d69742bacd25` |
| `frozen` | `relational_h128` | `M6` | `2026` | `7` | `0.70` | `checkpoints/stage9b/downstream/relational_h128/M6/frozen_seed2026` | `1a1f2284a7933ca9` |
