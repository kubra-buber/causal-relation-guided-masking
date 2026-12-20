# Stage 8B Masking Design & Validation Audit (`M5` vs `M6`)

**Project:** Causal-Relation-Guided Masking for Intermediate Pre-training  
**Scope:** Preliminary MAVEN-ERE causal-edge feasibility audit (Section 5), algorithm design for `M5` (actual causal-pair-guided masking) and `M6` (matched shuffled-edge masking), and multi-seed masking-only validation prior to MLM training (Section 7). All analyses strictly use `internal_train` (`2,622` documents, `2,988` `L=512` windows; `held_out_eval` untouched).

---

## 1. Why Participant-Only Masking (`M3`) Failed to Preserve Causal Context

The preliminary feasibility and baseline audit revealed a critical structural flaw in Stage 5's participant-only masking (`M3`):

- Across the `2,749` training windows containing at least one in-window causal edge (`92.00%` of all `2,988` windows), **`1,121` windows (`40.8%`) have `c_toks < E`** and **`198` windows (`7.2%`) have `c_toks == E`**, while another **`1,094` (`39.8%`) have `E < c_toks < 2E`**. Only **`336` windows (`12.2%`)** have `c_toks ≥ 2E`.
- Because `M3` greedily packs as many causal-participant tokens as possible into the event quota `E` without consulting causal edges, **`M3` simultaneously masks BOTH endpoints of `55.13%` of all in-window causal edges** (across 9 realizations: 3 seeds × 3 exposures), leaving only **`29.26%`** of masked causal triggers with even a single unselected true causal partner (`38.91%` post-80/10/10 corruption) and only **`10.56%`** (`15.15%` post-corruption) with *all* true causal partners visible!
- Paradoxically, participant-only `M3` **cut true causal partner visibility in half** relative to generic event masking `M2` (`62.62%` pre-corruption / `67.10%` post-corruption)!

---

## 2. Preliminary Feasibility Audit Summary ([masking_feasibility.json](file:///home/kubra/cmpe586/reports/stage8b/masking_feasibility.json))

| Quantity | Measured Value on `internal_train` (`L=512, O=0%`) |
|---|---|
| Training windows (`total` / `≥1 edge` / `≥2 edges`) | `2,988` / `2,749` (`92.00%`) / `2,580` (`86.35%`) |
| Eligible in-window directed causal edges | `32,257` (`6,052` `CAUSE` [`18.76%`], `26,205` `PRECONDITION` [`81.24%`]) |
| Within-sentence vs. cross-sentence edges | `12,152` (`37.67%`) vs. `20,105` (`62.33%`) |
| Forward vs. backward textual order (`source` precedes `target`) | `27,985` (`86.76%`) vs. `4,272` (`13.24%`) |
| Closest-mention token distance (`p10 / p25 / median / p75 / p90 / mean`) | `5 / 12 / 31 / 91 / 187 / 67.5` subwords |
| Sentence distance (`p25 / median / p75 / p90 / mean`) | `0 / 1 / 3 / 7 / 2.25` sentences |
| Causal graph degree per causal event (`median / p75 / p90 / max / mean`) | `1 / 2 / 4 / 37 / 2.16` (out-deg `p90=3, max=37`; in-deg `p90=2, max=18`) |
| Mentions per edge endpoint (`source` mean / `>1` share; `target` mean / `>1` share) | Source: `1.421` (`13.24% >1`); Target: `1.032` (`1.75% >1`) |
| Coreferential multi-mention causal events in same window | `1,289 / 29,886` (`4.31%`), of which **`82.70%` (`1,066`) share the exact same lexical trigger** |
| Edge windows with `≥1` non-causal G2 pair (`both causal`) / `G2 ≥ true edges` | `2,565 / 2,749` (`93.31%`) / `2,349 / 2,749` (`85.45%`) |
| Windows where zero G2 non-causal distinction is possible (`no edges` or `0 G2 pairs`) | `423 / 2,988` (`14.16%`: `239` no-edge + `184` tiny 2-causal-event windows) |
| Theoretical ceiling of within-sentence G2 non-causal matching | **`22.57%`** (`7,281 / 32,257`) vs. true within-sentence `38.06%` (random G2 base rate `6.22%`) |

### Coreference Policy Decision
Because **`82.70%`** of multi-mention causal events within the same `512`-token window repeat the exact same lexical trigger word, leaving one coreferential mention of a masked target event visible creates trivial lexical copying. Consequently, **both target selection and partner protection operate at the event level (`all complete mentions of the event inside the window`)**: selecting target event `u` masks all mentions of `u` in the window, and protecting partner event `v` keeps all mentions of `v` unmasked.

---

## 3. Selected Masking Algorithms (`M5` and `M6`)

Both `M5` and `M6` live in [causal_pair_masking.py](file:///home/kubra/cmpe586/src/causal_pair_masking.py) and strictly preserve Stage 2/5's exact budgets on every window (`B = min(N, round_half_up(0.15 * N))`, `R = min(B, round_half_up(0.25 * B))`, `E = max feasible complete-span event tokens ≤ R`, `80/10/10` corruption, dynamic masking across exposures, and identical shared `B - E` non-event sampling via `non_event_select_shared`).

### `M5` — Actual Causal-Pair-Guided Independent-Set Masking
1. Extract the in-window directed causal graph `G_true = (V_c, E_true)` over all `CAUSE` and `PRECONDITION` edges with both endpoints completely inside the window.
2. Shuffle `E_true` deterministically per `(base_seed, window_id, exposure_id)` and assign a **balanced 50/50 bidirectional orientation** (`50%` mask effect & protect cause; `50%` mask cause & protect effect).
3. **Pass 1 (strict orientation) & Pass 2 (reverse orientation only if event budget `< E`):** For each candidate `(target_ev u, partner_ev v)`:
   - Reject if `u` is already selected or protected, if `v` is already selected, or if **any** neighbor of `u` in `G_true` is already selected (independent-set invariant ensuring no true causal edge is co-masked!).
   - Tentatively mark all mentions of `u` as selected and **all mentions of every neighbor of `u` in `G_true`** as strictly protected/banned from masking.
   - Run **exact DP feasibility lookahead** over the remaining unbanned complete event mentions (`_can_reach_exact_quota`) to guarantee the exact shared event quota `E` remains reachable. Commit only if exact `E` is guaranteed.
4. **Exact-`E` fill:** Fill any remaining `E - |selected_event_positions|` tokens via exact DP (`_select_spans_exact_dp`), prioritizing **non-causal ("other") events first** so protected causal partners remain untouched and unvisited causal edges are not accidentally co-masked. Only if non-causal events are insufficient does exact DP fall back to remaining unbanned causal mentions (explicitly logged as `unbanned_causal_fb`).
5. **Non-event fill:** Sample `B - E` non-event tokens using Stage 2/5's exact shared RNG stream (`non_event_select_shared`).

### `M6` — Topology- and Proximity-Matched Shuffled-Edge Control
To guarantee observable masking separation from `M5` while matching marginal causal exposure, degree/hub topology, trigger lengths, coordinated pair count, and protected partner tokens:
1. Build a deterministic window-level pseudo-edge graph `G_shuf` on the **exact same causal-participant events `V_c`** (sorted by token position in the window).
2. Search candidate vertex permutations over `V_c` (cyclic shifts, local block shuffles preserving proximity, and random permutations) minimizing:
   - True undirected edge collisions (weight `12.0`),
   - Same-edge identity (`2.0`),
   - Within-sentence share error (`2.0`), mean `log(1 + tok_dist)` error (`1.5`), forward-order error (`1.5`), and endpoint trigger-length mismatch (`1.0`).
   Because `G_shuf` is isomorphic to `G_true` on the same vertices `V_c`, hub-and-spoke degree distributions and maximum independent-set sizes match `M5` closely!
3. Keep all non-colliding permuted edges (**`28,445 / 32,257` = `88.2%`** directly on seed 42), rewire colliding edges to unused distance/order/length-matched non-causal G2 pairs (**`2,784`** → **`96.81%` total pure G2 non-causal match!**), and only in tiny 2-causal-event windows with zero unused G2 pairs fall back to a distance-matched `(causal, other)` `G1_FB` pair (**`945` = `2.93%`**, explicitly logged).
4. Execute the **exact same selection algorithm as `M5`** on `G_shuf`.

*Why `M5` and `M6` create genuinely different observable MLM training sequences:* Both select `~12.7%` true causal tokens under exact `24.86%` event quota and protect `~18,000` partner tokens per pass, **but `M5` forbids co-masking across true causal edges `E_true` whereas `M6` forbids co-masking across disjoint non-causal G2 pseudo-edges `E_shuf`**. Consequently, `M5` selects a distinctly different subset of event triggers per window (event Jaccard `0.394`) so that masked causal triggers retain their true causal partners visibly (`92.89%`), whereas `M6` co-masks true causal pairs at the baseline rate (`23.61%`).

---

## 4. Multi-Seed Masking Validation Results & Training Gate ([masking_audit.csv](file:///home/kubra/cmpe586/reports/stage8b/masking_audit.csv))

Averaged across **9 full-corpus realizations** (`3` seeds `42, 137, 2026` × `3` exposures) plus a **6-epoch training-schedule coverage audit** (`seed 42`):

| Metric | M2 (Generic) | M3 (Participant) | M4 (Shuf. Part.) | **M5 (True Edge)** | **M6 (Shuf. Edge)** |
|---|---:|---:|---:|---:|---:|
| Total MLM targets (`B`) / rate | `124,024` (`15.00%`) | `124,024` (`15.00%`) | `124,024` (`15.00%`) | **`124,024` (`15.00%`)** | **`124,024` (`15.00%`)** |
| Event-token quota (`E`) / share | `30,837` (`24.86%`) | `30,837` (`24.86%`) | `30,837` (`24.86%`) | **`30,837` (`24.86%`)** | **`30,837` (`24.86%`)** |
| True causal target share (%) | `12.29%` | `20.23%` | `12.26%` | **`12.77%`** | **`12.63%`** (`Δ=0.14 pp`) |
| Unique causal coverage (6 ep) | `92.88%` | `98.58%` | `66.65%` | **`91.39%`** | **`89.74%`** |
| Saturated 100% of 6 epochs | `5.31%` | **`38.84%`** | `19.62%` | **`7.58%`** | **`7.80%`** |
| **Any true partner visible (pre-corr)** | `62.62%` | `29.26%` | `63.44%` | **`91.50%`** | **`62.30%`** (`+29.2 pp`) |
| **ALL true partners visible (pre-corr)** | `32.33%` | `10.56%` | `34.02%` | **`89.95%`** | **`32.60%`** (`+57.4 pp`) |
| **Any true partner visible (post-80/10/10)** | `67.10%` | `38.91%` | `67.90%` | **`92.89%`** | **`66.89%`** (`+26.0 pp`) |
| **ALL true partners visible (post-80/10/10)** | `36.41%` | `15.15%` | `38.07%` | **`90.55%`** | **`36.54%`** (`+54.0 pp`) |
| **True edges BOTH endpoints selected (pre)** | `23.51%` | **`55.13%`** | `22.05%` | **`3.87%`** | **`23.61%`** (`6.1×` lower) |
| Coordinated pairs / Protected tokens | — | — | — | `12,568` / `18,014` | `12,356` / `18,017` |
| Selected target len / Graph degree (`t` / `p`) | — | — | — | `1.187` / `1.82` / `4.41` | `1.184` / `1.89` / `4.19` |
| Budget & partial-span violations | `0` | `0` | `0` | **`0`** | **`0`** |

### Observable `M5` vs `M6` Sequence Contrast (Edge Windows, 9 Realizations)
- **Event-target Jaccard (`M5` vs `M6`):** **`0.3941 ± 0.0017`** (`>60%` of masked event targets differ on the same window!)
- **Total-target Jaccard (including shared `75.14%` non-event fill):** `0.7905 ± 0.0007`
- **Identical corrupted `input_ids` / identical `labels`:** **`6.28% ± 0.08%`** / **`6.21% ± 0.12%`**
- **Active partner-protection decision blocks:** Partner protection actively blocked candidate targets `16,500+` times per epoch in both `M5` and `M6`, confirming that partner protection directly shapes the selected target distribution.
- **Training Gate Verdict:** **ALL 5 / 5 CHECKS PASSED (`gate_passed = True`)**, authorizing matched-budget Stage 8B MLM training for `M5` and `M6`.

---

## 5. Real MAVEN-ERE Examples ([masking_examples.json](file:///home/kubra/cmpe586/reports/stage8b/masking_examples.json))

### Successful Contrast Example — *2009 Hong Kong Cricket Sixes* (`B=38, E=10, 10 true edges`)
- **Excerpt:** *"South Africa won the tournament, narrowly **defeating** hosts Hong Kong in the final, after Farhaan Behardien **hit** the required six... Irfan Ahmed was **awarded** the Ben Hollioake Trophy, **given** to the player of the tournament. He **played** in all seven of Hong Kong's matches, and **finished** with 163 runs."*
- **Annotated edges:** `hit → defeating`, `awarded → given`, `played → finished`, `competed → losing`, `claimed → ranking`, `claimed → taking`, etc.
- **`M3`:** Selects `10` causal tokens (`0` other), masking BOTH `awarded` & `given`, BOTH `played` & `finished`, BOTH `competed` & `losing`, and BOTH `claimed` & `taking` → **`vis_any = 20.0%`**, `4/10` true edges co-masked.
- **`M5`:** Selects `8` causal + `2` other (`E=10`), masking `defeating` (protecting `hit`), `awarded` (protecting `given`), `finished` (protecting `played`), `competed` (protecting `losing`), `ranking` (protecting `claimed`) → **`vis_any = 100.0%`, `vis_all = 100.0%`, `0/10` true edges co-masked**.
- **`M6`:** Selects `7` causal + `3` other (`E=10`, protecting `9` pseudo-partners matching `M5`'s `9`), but because its G2 pseudo-edges (`hit → awarded`, `losing → played`, `defeating → topped`) are non-causal, `M6` co-masks BOTH `defeating` & `hit`, BOTH `competed` & `losing`, and BOTH `claimed` & `ranking` → **`vis_any = 14.3%`**, `3/10` true edges co-masked (event Jaccard with `M5 = 0.43`).

### Documented Collapse & Fallback Cases
1. **Tiny 1-edge / tight-quota collapse (*Wakestock*):** Window has `E = 16` and only `16` total event tokens (including `1` causal edge `began → entered`). Preserving exact `E = 16` requires selecting all `16` event tokens, so both `M5` and `M6` collapse to identical targets (`coordinated_pairs = 0`).
2. **Quota-conflict fallback (*1962 Rangoon University protests*):** Dense hub graph (`protests` + `suppressed` with `12` edges) leaves fewer non-causal event tokens than `E - |T_coord|`, triggering logged fallback to unbanned causal mentions to strictly preserve exact `E`.

---

## 6. Known Residual Confounders & Limitations
1. **Within-sentence distance gap (`51.6%` in `M5` selected pairs vs. `~17%` in `M6`):** Caused by the structural MAVEN-ERE ceiling (`38.1%` of true edges are within-sentence vs. only `6.2%` of non-causal G2 pairs; theoretical matching ceiling `22.6%`). Any `M5 > M6` gain must be interpreted with awareness that `M5`'s protected true partners are somewhat closer in token/sentence distance than `M6`'s non-causal G2 partners.
2. **Annotation incompleteness:** Unannotated G2 pairs used in `M6` are not guaranteed semantic negatives—some may be unannotated weak preconditions or indirect causal links, which slightly attenuates any true `M5 − M6` contrast.
3. **Lower marginal causal target share than `M3` (`12.77%` vs `20.23%`):** Inevitable whenever partner protection prevents co-masking in the `87.8%` of edge windows with `c_toks < 2E`. Crucially, `M5` (`12.77%`) and `M6` (`12.63%`) are tightly matched to each other (`Δ = 0.14 pp`), while comparing `M6 vs M3` explicitly isolates this exposure/coordination shift.
