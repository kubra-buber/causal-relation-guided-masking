# Stage 11 — Next-Stage Recommendations and External Confirmation Feasibility

## 1. Strategic Recommendation: Conclude the Core Project (With an Optional, Clearly Scoped External Transfer Study)

Across Stages 1–11, the project has reached a **scientifically complete, cleanly closed arc**:

1. **Primary Research Question (Stages 1–10, Confirmatory on Locked `held_out_eval`):** Answered definitively within the tested setting (`distilroberta-base`, MAVEN-ERE v1.0, `500`–`3,000` updates, `3` seeds, two readout architectures). Neither causal-participant masking (`M3`) nor actual causal-pair-guided independent-set masking (`M5`) improves downstream ECI over generic event-trigger masking (`M2`) or matched shuffled controls (`M4`, `M6`), despite `M5` demonstrably improving causal-trigger MLM reconstruction.
2. **Follow-Up Mechanistic Question (Stage 11, Exploratory on `internal_dev`):** Answered cleanly with strict controls (`M8` rewired graph + `budget_matched_25pct` isolation). Adding an explicit directional causal-relation auxiliary loss (`M7`) **does** substantially improve frozen encoder representations (`+1.85 pp` F1 over `M2`, `+0.71 pp` F1 / `+1.08 pp` AP over `M8`, `3/3` seeds) and independent Layer-6 directional linear probes (`+1.05 pp` over `M8`, `3/3` seeds), confirming objective mismatch at the representation level. However, under **matched annotation budgets** (`100%` or `budget_matched_25pct`), full end-to-end fine-tuning completely erases `M7`'s advantage (`-0.31 pp` and `-0.42 pp` F1 vs `M2`), and `M8` reveals that ~61% of `M7`'s frozen F1 gain over `M2` comes from generic pairwise span-level auxiliary training rather than true causal labels.

### Recommendation

- **For a course project report, thesis chapter, or workshop/findings paper:** **Conclude the experimental campaign here.** The combined Stages 1–11 evidence already constitutes a unusually rigorous, self-contained negative + mechanistic study with locked held-out confirmation of the primary claim (Stages 1–10) and a controlled auxiliary-objective follow-up (Stage 11) that disentangles objective mismatch, structural auxiliary effects (`M8`), and same-corpus annotation exposure (`budget_matched_25pct`).
- **Do NOT run additional MAVEN-ERE intermediate-training variants** (e.g., tuning $\lambda$, combining `M5+M7`, or adding more MLM steps on MAVEN-ERE): `held_out_eval` has already been opened in Stage 10, and further tuning on `internal_dev` risks overfitting without adding confirmatory value.
- **Only if pursuing a standalone venue submission focused specifically on *cross-corpus relational pre-training transfer*:** Execute a tightly scoped external confirmation study on **EventStoryLine (ESL)** (feasibility assessed below). Do **not** execute it automatically without an explicit decision to extend scope.

---

## 2. Feasibility Assessment: Independent External Confirmation on EventStoryLine (ESL)

Because `M7` was trained on MAVEN-ERE's gold causal annotations and Stage 11 evaluated on MAVEN-ERE `internal_dev`, the single remaining open scientific question is:

> *Do `M7`'s frozen representation gains (`+0.71 pp` F1 / `+1.08 pp` AP over `M8`, `+1.05 pp` Probe-C directionality) transfer out-of-distribution to an unseen causal benchmark with different annotators, domains, and event schemas, or are they specific to MAVEN-ERE?*

### Dataset Profile & Compatibility with Our Existing Encoders

| Dimension | MAVEN-ERE v1.0 (Current) | EventStoryLine v0.9 / v1.5 (Candidate External Benchmark) | Compatibility / Risk |
|---|---|---|---|
| **Domain** | Wikipedia articles (general historical/encyclopedic events) | Wikinews articles organized into 22 disaster/incident topics | Moderate domain shift (news vs encyclopedia) — ideal for testing transfer |
| **Scale** | `2,622` train / `291` dev / `710` held-out docs (`~4,480` total) | `258` documents (`22` topics; standard 5-fold CV on Topics 1–20 + dev Topics 21–22, or intra-/cross-sentence splits) | Small corpus (`~10×` smaller than MAVEN-ERE), making **high-variance low-resource fine-tuning & frozen probing** realistic |
| **Causal Relation Schema** | Directed `CAUSE` + `PRECONDITION` (strictly directed `A -> B`) | `PLOT_LINK` (`PRECONDITION` / `FALLING_ACTION`; standard ECI benchmarks binarize to undirected or directed `RISING_ACTION` / `FALLING_ACTION`) | **Schema mismatch risk:** ESL annotations emphasize story-plot causal links (`PRECONDITION` vs `FALLING_ACTION`) and standard ECI papers evaluate **undirected** or directional intra-/cross-sentence F1; exact directionality conventions must be locked before touching ESL |
| **Event Trigger Definition** | MAVEN open-domain event ontology (nouns/verbs) | ECB+/CAT action/event mentions (including multi-word spans) | Requires a clean span-to-subword alignment adapter (`512`-token windowing matches our pipeline directly) |
| **Access / Licensing** | Public research dataset | Public GitHub repository (ECB+/ESL XML/CAT annotations, research license) | Straightforward to acquire and parse reproducibly |

### Minimal Scientifically Valid External Protocol (If Pursued Later)

If an external ESL study is later approved, it should obey four strict rules:

1. **Zero Retraining of Intermediate Encoders:** Reuse the **exact frozen Stage 11 SHA-256-locked intermediate encoders** (`M0`, `M2`, `M7`, `M8` across all `3` seeds = `10` encoders, optionally plus Stage 9B `M3`, `M5`). Never train MLM or auxiliary objectives on ESL.
2. **Primary Transfer Regimes:**
   - **Frozen Encoder + Fresh `relational_h128` Readout** (5-fold topic-level cross-validation on ESL, separating intra-sentence and cross-sentence ECI) — directly tests whether `M7`'s Stage 11 frozen representation advantage (`+0.71 pp` F1 / `+1.08 pp` AP over `M8`) survives cross-corpus transfer when same-corpus task exposure is eliminated!
   - **End-to-End Fine-Tuning on ESL** (5-fold topic-level CV, where ESL's small size `~200` train docs/fold mirrors our low-resource regime *without* same-corpus annotation leakage).
3. **Preserve Controls (`M2` and `M8`):** Comparing `M7` against both `M2` and `M8` on ESL is essential to verify whether any transfer gain comes from true causal supervision (`M7 > M8`) rather than generic pairwise pre-training (`M8 > M2`).
4. **Estimated Compute Cost:** Very low — `10` encoders × `5` ESL folds × `{frozen, finetuned}` = `100` small runs (`~200` docs/fold), taking **< 25 minutes total** on a single RTX 4090 (or ~60 minutes locally on RTX 3060).

### Summary Verdict

- **Feasibility of ESL external confirmation:** **High** (low compute cost, clean out-of-distribution test that removes Stage 11's same-corpus exposure confound).
- **Necessity for concluding the current project:** **Not required.** All original research questions (Stages 1–10) and the Stage 11 auxiliary-objective follow-up are already completely answered with rigorous controls, full statistical reporting, and reproducible artifacts.
