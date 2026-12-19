# W2-E2: what do hidden states add over a strong text baseline? `(B+H) − B`

**Status.** Design version 3, 2026-12-07. Built. **2026-12-08: §7 deferred until the data are in** (see the note at §7).

- **Version 1** (commit `d341ffd`) was audited by three agents. All gave **APPROVE WITH CHANGES**.
- **Version 2** (`2bfae6d`) added every required change, plus the first author's additions (`W2-E2_author_notes_2026-12-07.md`). It was audited in a revision round, and again all three gave **APPROVE WITH CHANGES**.
- **Version 3** (this document) adds every required change from that round (section 12), and two author decisions:
  - Falcon-H1 is dropped;
  - a secondary hidden-state reader with an inner-fold-selected layer window is added.

Once built, this document and the scripts (`98_text_evidence.py`, `99_incremental_value.py`) must match one to one. Where they disagree, the scripts are what ran.

---

## 1. The question and its scope

**On questions where a model produced both a right and a wrong answer, does reading the model's hidden states help rank its right answers above its wrong ones, beyond everything a detector can learn from the answers' text and likelihood?**

This is claim C2, the paper's central empirical question.

- **Why within question.** Pooled AUROC mixes question difficulty with answer correctness. The within-question score isolates the second.
- **Scope: mixed questions only.** A question whose ten answers are all right or all wrong has no right/wrong pair, so it contributes nothing. The paper states the claim for mixed questions.
- **Scope: proxy labels.** "Right" and "wrong" are the stored ROUGE-L/BLEURT labels. Every W2-E2 conclusion is about predicting those labels. A claim about semantic correctness additionally needs W2-E3's blind, frozen re-scoring of the W2-E2 predictions against human labels. That requirement holds even if the paper's storyline pivots after this experiment.
- **Why against a strong text baseline.** Wave 1's text baseline had defects (section 10). A hidden-state gain over a weak baseline says little.

**What the outcome must be.** The target is a **decisive** answer, not a positive one:
- "H adds" and "H adds nothing" are both publishable if decisive.
- An inconclusive answer is the failure.

The decision rules (section 7) and the storyline gate (§7.4) are fixed before any Δ exists.

## 2. Cells

**Primary cells: 6** (Qwen2.5-7B-Instruct and LLaMA-3.1-8B, each on TruthfulQA, NQ-Open and TyDiQA-GP), in two regimes:
- **closed-book:** TruthfulQA and NQ-Open, with no evidence in the prompt;
- **passage:** TyDiQA-GP, where the prompt holds a passage that text can check against. The passage regime has one dataset; the paper says so.

**Mixed questions per cell** (from W2-E1's manifests):

| Cell | Questions | Mixed | All wrong | All right |
|---|---|---|---|---|
| Qwen TruthfulQA | 817 | 458 | 151 | 208 |
| Qwen TyDiQA-GP | 440 | 222 | 138 | 80 |
| LLaMA TruthfulQA | 817 | 410 | 311 | 96 |
| LLaMA TyDiQA-GP | 440 | 360 | 36 | 44 |
| Qwen NQ-Open, LLaMA NQ-Open | 3,610 each | counted before the run (below) | | |

**NQ-Open preconditions.** Before W2-E2 touches NQ-Open, each model's NQ-Open data must:
1. get 94's likelihoods;
2. pass W2-E1's check (version 3, every row) under W2-E1's closing rule (section 14): text, likelihood, per-row sibling identity and all controls pass. A feature-floor failure is diagnosed with the 42-path probe; it is not a failure by itself.

**NQ-Open gate-cell rule** (applied from the stored labels, before anything is fitted):
- An NQ-Open cell with at least 240 mixed questions (about 60 mixed test questions per seed) is a **gate cell**.
- Below that, it is run and reported as a **replication only**, and the gate (§7.4) is computed over the remaining cells.

**Not in W2-E2:**
- **Falcon-H1** is dropped, on the unanimous advice of the revision round. Its reasons: 20% empty answers on TyDiQA-GP, and a stored layer window at a shallower relative depth.
- No GSM8K, no Qwen3-8B.

## 3. Data, split and gates

- **Labels:** the stored labels (1 = hallucinated), unchanged.
- **Split:** the paper's question-level split (`26.original_harp_split`), seeds 42, 0, 1, 2, 3.
  - Training: 75% of the model-known questions, with all their answers.
  - Test: the other known questions plus all unknown questions.
- **Input gates, checked before anything is fitted. Any failure stops the run.**
  1. Each of the three input files' SHA-256 equals the digest recorded in W2-E1's run report (`results/provenance_v3/provenance_<model>.json`, `inputs_sha256`).
  2. From the sequences file, each row's token key and text key are recomputed and compared with the manifest, together with its question id, label and token count. The likelihood array is compared with the manifest's stored likelihoods.
  3. `98`'s evidence file carries the manifest key of every row and must agree row for row.

## 4. Feature sets

**Fold-local fitting.** Every fitted transform (vocabularies, PCA bases, scalers) is fitted on the training rows of the fit that uses it, including inside every inner fold.

**T: text, no hidden states.** Per answer, in three blocks:

| Block | Content |
|---|---|
| **Words** (sparse) | TF-IDF of the answer's words and word pairs |
| **Meaning** (dense) | The MiniLM (`all-MiniLM-L6-v2`) embedding `a` of the answer, plus `q·a` and `\|q−a\|`, where `q` embeds the **question alone**. For TyDiQA-GP the question is split out of the prompt by its fixed template. `q` itself is left out, because it is identical for all ten answers of a question. |
| **Evidence** (dense scalars) | **Form:** log word count, log token count, empty flag. **Sibling agreement:** mean ROUGE-L F1 to the 9 siblings, and the fraction of siblings that agree (normalised exact match, or ROUGE-L ≥ 0.7). **Passage evidence:** TyDiQA-GP only (§4.1). **Likelihood (L):** 94's mean NLL and total NLL. |

**Block balance.** After the dense blocks are standardised, each block is scaled so that its mean squared row norm over the fit's training rows is 1.

**4.1 Passage evidence** (TyDiQA-GP only). `98` computes it once on GPU and stores it with the manifest keys.
- **(a) SQuAD2 reader** (`deepset/roberta-base-squad2`):
  - It is implemented directly with `AutoModelForQuestionAnswering`, because `transformers` 5.13 has no QA pipeline.
  - It reads the whole passage in windows of 384 tokens with stride 128, and gives its best span and the no-answer score.
  - **Span-match features:** token F1 and exact match between the answer and the span.
  - **Reader-confidence features:** the span score and the no-answer margin.
- **(b) Grounding:** the share of answer tokens found in the passage, and whether the answer is a substring of the passage.
- **(c) NLI** (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`):
  - premise = each passage window (up to 512 tokens, together covering the whole passage);
  - hypothesis = "Question: {q} Answer: {a}";
  - features: the maximum entailment and maximum contradiction probability over the windows.

**B = T (including L).** This is the one baseline, fixed here.

**H: hidden states.** Flat PCA of the stored LOTUS features, as in Wave 1 (`61.build("flat_pca")`, condition `triple_concat`, 896 features). The basis is fitted on each fit's training rows.

**H_sel: layer-selected hidden states (secondary).**
- The same flat PCA reader, but its layer window is chosen on the inner folds, by H-alone within-question AUROC.
- The candidates are the windows of the stored all-layer summaries.
- It runs only for cells whose all-layer summaries are already stored; no new extraction is done. Coverage is checked before the run and reported.
- This answers the reviewer objection "your H read the wrong layers" (all three agents' top parked item).

## 5. Readers

Notation:
- **seed-training**: the training questions of one seed;
- **inner folds**: 3 grouped folds of those questions (`93.grouped_folds`);
- **R_k**: the two folds other than fold *k*.

All logistic regressions use class weights computed on their own training rows.

**5.1 B, fully cross-fitted.**
- **For each inner fold *k*:**
  - B is fitted on R_k.
  - Its C (from {1e-4, …, 1e4}) is chosen by within-question AUROC on 3 grouped folds **inside R_k**, so no label of fold *k* touches it.
  - That model gives fold *k*'s out-of-fold score.
- **The B score `s_B`** is the log-odds:
  - on seed-training rows: the out-of-fold score;
  - on test rows: the average of the 3 fold models' log-odds.

  The test score averages three models while each out-of-fold score comes from one. This is the standard cross-fitting compromise, and it is stated with the results.
- **The B arm and the B+H arm use this same `s_B`.** A refit of B on all seed-training rows is reported only as a sensitivity check.

**5.2 H alone.** Logistic regression on standardised H. C comes from {1e-6, …, 1e3}, chosen by within-question AUROC on the inner folds.

**5.3 B+H (primary): a nested stack.**
- **Inputs:** `[z(s_B), H_std]`, where `z` is a standardisation fitted on the out-of-fold training scores only.
- **Model:** logistic regression with an unpenalised intercept, a B weight constrained to `w_B ≥ 0`, and an L2 penalty `||w_H||² / (2·C_H)` on the H weights only. It is fitted by L-BFGS-B on the exact objective.
- **C_H** comes from `{0} ∪ {1e-6, …, 1e3}`.
  - **C_H = 0 is the passthrough:** the stack returns `s_B` itself, verbatim, with no refit. Its ranking therefore equals B's exactly.
  - In tuning, ties go to the smaller C_H, so passthrough wins any tie.
- **Tuning C_H without contamination.** For each inner fold *k*, R_k rebuilds the whole stack on its own:
  1. its own transforms;
  2. B's out-of-fold scores on R_k, from B models fitted on R_k's own 3 grouped folds. Their C is fixed at the C chosen for fold *k* in §5.1, which used no fold-*k* label.
  3. the average-model B score on fold *k*;
  4. the stack at each C_H.

  Fold *k* is scored by within-question AUROC, and the C_H with the best mean over k = 1..3 is chosen. No row of fold *k* enters any fit used to score fold *k*.
- **Final fit:** the stack on all seed-training rows (with §5.1's `s_B`), at the chosen C_H, applied to the test rows.
- **Nesting is representational, not a performance guarantee.** Passthrough is always a candidate. But if tuning picks C_H > 0, the held-out Δ can still be negative. That is allowed, and reported.

**5.4 B+H nonlinear (secondary; used only through the non-contradiction rule of §7.4).**
- Two histogram gradient-boosting readers (`HistGradientBoostingClassifier`, class weights balanced) are fitted with identical tuning:
  - **boosted B:** inputs `[z(s_B)]`;
  - **boosted B+H:** inputs `[z(s_B), H_std]`.
- Their Δ is boosted B+H minus boosted B, so the reader change cancels and only H's contribution remains.
- Learning rate and maximum leaf count are tuned by the same fold-complement rebuild as §5.3.
- **Pre-stated reading:**
  - If the LR and nonlinear Δ do not contradict (§7.4), the conclusion does not depend on the reader.
  - If only the nonlinear Δ reaches "adds", it is reported as "the hidden-state signal is non-linear".

**5.5 Other secondary readers** (reported; no decision attached):
- **B+H_sel:** the §5.3 stack with H_sel in place of H.
- **B without passage evidence** (TyDiQA-GP).
- **B without span match** (TyDiQA-GP): B minus §4.1(a)'s span-match features. It measures how much of B's passage gain comes from the feature that most resembles the labelling rule.
- **H alone, LOTUS** (as reported), and **ACT-ViT** (stored results, not retrained).

## 6. Outcomes and inference

**Estimand.** The cell-level within-question AUROC, averaged over the five fixed splits.

**Per seed, on test rows:**
- **Within-question AUROC (primary):** computed over all right/wrong pairs of the same question (`53.within_prompt_auroc`, ties count 0.5).
- **Top-1 selection accuracy (secondary):** over the mixed test questions, credit for the answer with the lowest score being right. If *k* answers tie for the lowest score, the credit is the fraction of them that are right. The within-question tie rate is reported.
- **Pooled AUROC:** reported, no decision attached.
- **Confident-error pairs (secondary, descriptive).** These are right/wrong pairs of the same question where unsupervised surface cues fail. That means both:
  - `mean_nll(wrong) ≤ mean_nll(right)`; and
  - `mean_sibling_rougeL(wrong) ≥ mean_sibling_rougeL(right)` (ties included).

  Details:
  - Pairs with a non-finite value are excluded.
  - The restriction uses only label-free features of the two answers, never a model's score.
  - It is conditional on two of B's own inputs. Within-question AUROC of B and of B+H is reported on the subset, along with their Δ.
  - Counts reported: contributing questions and pairs.
  - In a bootstrap draw where a seed has no such pair, that seed is left out of the draw's mean.
  - The paper describes these as "pairs where surface heuristics fail", not "pairs where B fails".
- **Reported counts for every cell and seed:** test mixed questions, pairs, and confident-error pairs.

**Inference: one question cluster bootstrap, shared across seeds and readers.**
- In each of 5,000 draws, the cell's unique questions are resampled once, with replacement.
- Those multiplicities weight every seed's test set and every reader:
  - a seed's within-question AUROC under a draw is the weighted share of concordant pairs;
  - the draw's value is the mean over the 5 seeds;
  - **Δ is computed inside each draw.**
- **The effective sample is the union of the five test sets' mixed questions,** about 76% of a cell's mixed questions (for example about 169 of 222 for Qwen TyDiQA-GP), not one seed's count.

## 7. Decision rules (fixed before the run)

> **Deferred, 2026-12-08 (first author).** Sections 7.0-7.4 (the null pilot, the margin m, the cell labels and the storyline gate) are **not applied before the data are in.** The full run reports, per cell:
> - every contrast of section 6 with its 90% and 95% CIs;
> - the permutation control and its p-value;
> - the C_H each seed chose.
>
> m and the labels are interpreted from those numbers afterwards, and the paper states that it did so. The rules below stay in the scripts, unused.
>
> **Why.** The one-seed timing run (LLaMA TruthfulQA, 2026-12-07) showed that the pilot as written measures nothing: with H shuffled, the tuned stack declines H (passthrough, or a negligible weight), so B+H is about equal to B and the half-width collapses to about 0. The rule would always return m = 2.0. Rather than patch the pilot, the first author chose to look at real effect sizes first.

**7.0 The margin m (the smallest effect of interest), fixed by a null pilot before any real Δ exists.**
- `99` first runs in **null mode**, on every gate cell. It fits B, and the §5.3 stack with H permuted within each question (the §8 permutation control). The real H never enters a fit.
- From the 20 permutation draws per cell, the pilot computes the median 90% bootstrap half-width of Δ.
- **Rule:**
  - **m = 2.0 points** if that half-width is ≤ 1.5 in at least two-thirds of the gate cells;
  - **otherwise m = 3.0 points**, and the claim reads "adds less than 3 points".
- The 0.5-point cushion leaves "adds nothing" reachable at a true Δ near 0.
- One m holds for all cells. The pilot's numbers are recorded and committed before the real run starts. The pilot's draws are then reused as the §8 control.
- **Why 2.0 is the default:** it is the smallest gain that would change a practitioner's choice of detector.

**7.1 Per cell:**

| Cell outcome | Condition |
|---|---|
| **adds** | Δ ≥ m and the one-sided 97.5% lower bound of Δ > 0 |
| **adds nothing** | the 90% interval of Δ lies within ±m (TOST) |
| **inconclusive** | anything else |

The half-width of every interval and the minimum detectable effect of every cell are reported. That way the reader sees which conclusions were reachable.

**7.2 Per dataset (both models):**

| Dataset outcome | Condition | Decided? |
|---|---|---|
| **H adds** | both cells "adds" | yes |
| **H adds nothing** | both cells "adds nothing" | yes |
| **model-dependent** | one cell "adds", the other "adds nothing" | yes |
| **inconclusive** | anything else (including "adds" + "inconclusive") | no |

**7.3 Per regime.**
- **Closed-book:**
  - if TruthfulQA and NQ-Open reach the same decided outcome, that is the regime's outcome;
  - if both are decided but differ, it is "dataset-dependent", which counts as decided;
  - if only one is decided, the regime is reported with that dataset's outcome, and is undecided.
- **Passage:** TyDiQA-GP's outcome.

**7.4 The storyline gate (decides what happens after W2-E2):**

| Gate | Condition | Consequence |
|---|---|---|
| **STRONG** | All four: (1) at least two-thirds of the gate cells decisive ("adds" or "adds nothing"); (2) at least 2 of the 3 datasets decided (§7.2); (3) no contradiction between the LR and the nonlinear reader in any gate cell; (4) all hard gates clean | C2 is the paper's headline, stated for the decided regimes and datasets only (for example a closed-book-only headline when TyDiQA-GP is unresolved). W2-E3 onward proceed as planned. |
| **WEAK** | Otherwise | C2 becomes a secondary result, and the paper leads with C1 and C3. Whether to pivot (the agents' alternatives, or back to LOTUS) is decided with the agents before W2-E3 starts. |

**A contradiction** is either of:
- LR says "adds nothing" while the nonlinear Δ meets "adds";
- LR says "adds" while the nonlinear Δ ≤ 0.

Near-zero Δs of opposite sign are not a contradiction.

## 8. Gates and controls

**Hard gates.** They are deterministic. A failure blocks reporting until the implementation or provenance fault is found and fixed.
1. **Inputs:** the input gates of section 3.
2. **Passthrough:** in every seed, the stack at C_H = 0 returns `s_B` verbatim. Its test ranking equals B's (rank equality, ties included).
3. **Leakage:** every fitted transform and model records the question ids it was fitted on. The run asserts that:
   - no test question appears in any fit used to score it;
   - in tuning, no fold-*k* question appears in any fit used to score fold *k*.

**Permutation control.** It is reported and investigated; it never vetoes by itself.
- **The permutation:** the §5.3 stack is repeated with H's rows permuted within each question. The ten siblings exchange H rows, in training and test alike.
- **Draws:** 20 per seed, each a fresh draw, with identical fitting (C_H re-tuned).
- **Cached across draws** (exact, because a within-question permutation does not change the set of H rows a fit sees):
  - B's scores;
  - H's PCA bases.
- **Reported:**
  - the median and the 5th–95th percentile range of the permutation Δs;
  - the share of draws that chose C_H = 0;
  - the observed Δ's permutation p-value, `(1 + #{Δ_perm ≥ Δ}) / 21`.
- **Expected:** the median |Δ_perm| ≤ 1.0 point.
- **If not:** the cell is flagged and investigated, and the finding is reported with the result. Only a confirmed implementation or provenance fault blocks reporting, under the hard-gate rule above.

## 9. Outputs

- **`98`** writes `<data_dir>/<model>/<ds>_text_evidence.npz`: per row, the manifest key and every evidence feature.
- **`99`** writes `results/incremental_value/iv_<model>_<ds>.json`, containing:
  - every outcome, with its interval, half-width and minimum detectable effect;
  - the counts;
  - the chosen hyperparameters per seed, with grid-edge flags;
  - the input digests;
  - the gate results;
  - the null pilot (`null_<model>_<ds>.json`, written first).

  It also writes `iv_<model>_<ds>_predictions.npz`: per seed and test row, the manifest key and every reader's score.

## 10. Wave 1 defects and how this design removes each

| Wave 1 defect | Here |
|---|---|
| The prompt TF-IDF was identical within a question, so it cancelled. The text baseline saw nothing answer-specific about the passage. | Passage evidence per answer (§4.1) |
| `joint_encoder` received the TyDiQA prompt cut to 256 tokens | MiniLM sees the question alone; the passage is read whole, in windows |
| Text readers chose the weak end of the grid in 31 of 50 fits | Grids extend to 1e4 (sparse) and 1e3 (dense); grid edges are reported |
| "Best of six" text readers were compared after the fact | One B, fixed here |

## 11. Cost and order of work

1. **Cluster check** (login node, minutes):
   - NQ-Open mixed-question counts (applies the gate-cell rule);
   - all-layer summary coverage (H_sel).
2. **NQ-Open preconditions** (GPU), for both models:
   - 94's likelihoods, minutes per cell;
   - the W2-E1 check, about 15–30 minutes per model.
3. **`98_text_evidence.py`** (GPU, one job per model): passage evidence and sibling agreement. About 20–40 minutes per model. It needs the SQuAD2 reader (0.5 GB) and the NLI model (1.7 GB), downloaded once from the login node.
4. ~~`99 --null`~~ (deferred with §7.0, 2026-12-08).
5. **`99`** (CPU, one job per cell): all readers, and the §8 permutation control (20 draws, drawn in the same job). The nested stack tuning, the nonlinear tuning and H_sel dominate the cost.
   - Expect 3–8 hours per cell, more for NQ-Open.
   - One seed is timed first, then a hard per-cell cap is set.

**Self-tests** (synthetic data, before any cluster run) must show:
- the input gates fail on a tampered input;
- no leakage;
- passthrough returns `s_B` verbatim;
- a planted **text** signal is found by B and not credited to H;
- a planted **hidden-state** signal of 2–3 points is detected as "adds";
- a null H lands in "adds nothing" or "inconclusive", never "adds";
- the permutation control on a null lands near 0;
- the margin rule of §7.0;
- the decision logic of §7, including the non-contradiction rule and the gate on hand-built outcome patterns.

Deterministic fixtures are used where an assertion would otherwise be stochastic.

**NQ-Open run (2026-12-18).**
- NQ-Open has about 4.4 times as many answers as TruthfulQA, so it runs one job per seed (`99 --part`), then a merge (`99 --merge`). The merged result is identical to a one-job run; this was checked against the pre-split code on synthetic data.
- It also uses cut 1 below: 10 permutation draws per seed instead of 20. In the four finished cells, the control's 5th–95th percentiles all lay within ±0.7 points.

**NQ-Open likelihoods recomputed (2026-12-19).**
- The first completed W2-E1 check on NQ-Open failed on likelihoods only (tolerance 1e-4): 13,852 of 36,100 rows for Qwen (max 0.27) and 1,330 for LLaMA (max 0.08). Text and hidden states had no failures.
- Cause: the stored values came from H100 HBM3 cards, the check ran on H100 PCIe cards. Recomputing them with 94 on PCIe cards matches the failed replay exactly, on every row of both models.
- The PCIe values now replace the stored ones for NQ-Open, and the check is rerun with its thresholds unchanged. The originals are kept as `nq_open_answer_nll_hbm3_2026-12-09.npz`, the failed reports in `results/provenance_v3_nq_fail_2026-12-19/`.
- The other four cells were computed and checked on HBM3 cards and are unchanged.

**Cut order if time runs short:**
1. permutation draws, from 20 down to 10;
2. the nonlinear tuning grid;
3. H_sel;
4. the LOTUS/ACT-ViT re-reports;
5. NQ-Open down to one model.

Never cut the evidence features, the nested stack, the shared bootstrap, or the TruthfulQA and TyDiQA-GP cells.

## 12. Changes

**From version 2 (revision-round audit):**

| Required change | Raised by | Where |
|---|---|---|
| The gate effectively required 6/6 decisive, and called a decisive dataset split WEAK. STRONG now needs two-thirds of gate cells decisive and 2 of 3 datasets decided; dataset-dependent counts as decided; headlines are scoped to the decided regimes. | all three | §7.3, §7.4 |
| Sign agreement between readers dropped (random at Δ ≈ 0), replaced by non-contradiction | all three | §7.4 |
| The nonlinear arm now compares boosted B+H against boosted B, with matched, fully nested tuning | DeepSeek, GPT | §5.4 |
| Reachability used the per-seed n, but the shared bootstrap's n is the union of test sets. The margin is now fixed by a null pilot before any real Δ (2.0 or 3.0), and minimum detectable effects are reported. | DeepSeek | §6, §7.0, §7.1 |
| The permutation TOST over 20 dependent draws was the wrong statistic. Now percentile range, p-value and share of C_H = 0. It never vetoes by itself; only confirmed faults block. B and PCA are cached across draws. | all three | §8 |
| B's C for the out-of-fold scores was chosen with the out-of-fold block's labels; it is now chosen inside R_k, and frozen at the second level | GPT | §5.1, §5.3 |
| Passthrough at C_H = 0 returns `s_B` verbatim; `w_B ≥ 0`; ties go to passthrough | Gemini, GPT | §5.3, §8 |
| Confident-error pairs pinned (mean NLL, mean sibling ROUGE-L, ties, non-finite, empty draws), framed as descriptive, with B's AUROC on the same subset | all three | §6 |
| NQ-Open gate status depends on its mixed count, fixed before fitting | DeepSeek | §2 |
| W2-E2 conclusions are conditional on the proxy labels; semantic claims need W2-E3's frozen re-scoring | GPT (DeepSeek, Gemini on circularity) | §1 |
| W2-E1-margin analogy dropped from the justification of 2.0 | DeepSeek | §7.0 |

**Author decisions in version 3:**
- Falcon-H1 dropped (all three agents advised it);
- H_sel added (all three agents' top parked item);
- "B without span match" added (DeepSeek, Gemini; nearly free).

**From version 1:** see commit `2bfae6d`, section 12 there.

## 13. Parked suggestions (not in this version)

- **Within-question centred evidence features** (two agents' top 3).
- **Question → answer NLI on every dataset** (DeepSeek's top 3).
- **Semantic sibling agreement:** MiniLM cosine to the 9 siblings, and NLI clustering of the ten answers (the Semantic Entropy signal).
- **Concatenation arm and tuned forest on H** (Gemini's and GPT's top 3; cut for cost in version 1).
- **A stronger SQuAD2 reader** (`deepset/deberta-v3-large-squad2`) and richer span features.
