# W2-E2: what do hidden states add over a strong text baseline? `(B+H) − B`

**Status.** Design version 2, 2026-12-07. Not built, not run.
- Version 1 (commit `d341ffd`) was audited by three agents: all gave **APPROVE WITH CHANGES**.
- Version 2 adds every required change (section 12), plus the first author's additions of the same day (`W2-E2_author_notes_2026-12-07.md`).
- The agents' optional suggestions are parked (section 13).

Once built, this document and the scripts (`98_text_evidence.py`, `99_incremental_value.py`) must match one to one; if they ever disagree, the scripts are what ran.

---

## 1. The question and its scope

**On questions where a model produced both a right and a wrong answer, does reading the model's hidden states help rank its right answers above its wrong ones, beyond everything a detector can learn from the answers' text and likelihood?**

This is claim C2, the paper's central empirical question.

- **Why within question.** Pooled AUROC mixes question difficulty with answer correctness. The within-question score asks only the second.
- **Scope of the estimand: mixed questions only.** Questions whose ten answers are all right or all wrong have no right/wrong pair, so they contribute nothing. The paper states the claim for mixed questions.
- **Why against a strong text baseline.** Wave 1's text baseline had defects (section 10). A hidden-state gain over a weak baseline says little.

## 2. Cells

**Primary cells (decided 2026-12-07): 6 cells**, Qwen2.5-7B-Instruct and LLaMA-3.1-8B, each on TruthfulQA, NQ-Open and TyDiQA-GP.
- **Two regimes:**
  - *closed-book*: TruthfulQA and NQ-Open, with no evidence in the prompt;
  - *passage*: TyDiQA-GP, where the prompt holds a passage that text can check against. The passage regime has one dataset; the paper says so.

**Mixed questions per cell** (from W2-E1's manifests):

| Cell | Questions | Mixed | All wrong | All right |
|---|---|---|---|---|
| Qwen TruthfulQA | 817 | 458 | 151 | 208 |
| Qwen TyDiQA-GP | 440 | 222 | 138 | 80 |
| LLaMA TruthfulQA | 817 | 410 | 311 | 96 |
| LLaMA TyDiQA-GP | 440 | 360 | 36 | 44 |
| Qwen NQ-Open, LLaMA NQ-Open | 3,610 each | counted once certified | | |

**Preconditions for NQ-Open.** Before W2-E2 touches it, NQ-Open must:
- get 94's likelihoods;
- pass W2-E1's check (version 3, every row) under the closing rule of W2-E1 section 14: text, likelihood, per-row sibling identity and all controls pass. Any feature-floor failure is diagnosed with the 42-path probe, and is not a failure in itself.

**Falcon-H1-7B-Base (TruthfulQA, TyDiQA-GP): conditional extra cells.**
- They need the same two preconditions, run in the `hal-det-h1` environment.
- Empty answers are handled as in W2-E1 version 3.
- The stored layer window (blocks 15–23) is used as stored. Falcon is deeper than the other two models, so this is a stated limitation.
- **Falcon never blocks the Qwen/LLaMA run.** It enters the decision (section 7) only as a consistency check.

**No GSM8K, no Qwen3-8B.**

## 3. Data, split and gates

- **Labels:** stored labels (1 = hallucinated), unchanged. Label quality is W2-E3's job.
- **Split:** the paper's question-level split (`26.original_harp_split`), seeds 42, 0, 1, 2, 3.
  - Training: 75% of the model-known questions, with all their answers.
  - Test: the other known questions plus all unknown questions.
  - So each seed's test set holds about a quarter of the mixed questions (for example 55 of 222 for Qwen TyDiQA-GP).
- **Gates, before anything is fitted. Any failure stops the run.**
  1. Each of the three input files' SHA-256 equals the digest recorded in W2-E1's run report (`results/provenance_v3/provenance_<model>.json`, `inputs_sha256`).
  2. From the sequences file, each row's token key and text key are recomputed and compared with the manifest, together with its question id, label and token count. The likelihood array is compared with the manifest's stored likelihoods.
  3. `98`'s evidence file carries the manifest key of every row, and must agree row for row.

## 4. Feature sets

**Every fitted transform is fitted on the training rows of the fit that uses it, including inside every inner fold** (vocabularies, PCA bases, scalers).

**T: text, no hidden states.** Per answer, in three blocks:

| Block | Content |
|---|---|
| **Words** (sparse) | TF-IDF of the answer's words and word pairs |
| **Meaning** (dense) | MiniLM (`all-MiniLM-L6-v2`) embedding `a` of the answer, and `q·a` and `\|q−a\|`, with `q` the embedding of the **question alone**. For TyDiQA-GP the question is split out of the prompt by its fixed template. `q` itself is left out: it is identical for all ten answers of a question. |
| **Evidence** (dense scalars) | Form: log word count, log token count, empty flag. Sibling agreement: mean ROUGE-L F1 to the 9 siblings; the fraction of siblings that agree (normalised exact match, or ROUGE-L ≥ 0.7). Passage evidence (TyDiQA-GP only; section 4.1). Likelihood (L): 94's mean NLL and total NLL. |

**Block balance.** After standardising the dense blocks, each block is scaled so that its mean squared row norm over the fit's training rows is 1. This stops 1,000+ MiniLM dimensions from drowning about 15 evidence scalars under one penalty.

**4.1 Passage evidence (TyDiQA-GP; computed once by `98` on GPU, stored with manifest keys).**
- **(a) SQuAD2 reader** (`deepset/roberta-base-squad2`), implemented directly with `AutoModelForQuestionAnswering`, since `transformers` 5.13 has no QA pipeline. It reads the whole passage in windows of 384 tokens with stride 128 and gives its best span and the no-answer score. Features: token F1 and exact match between the answer and the span; the span score; the no-answer margin.
- **(b) Grounding:** the share of answer tokens found in the passage; whether the answer is a substring of the passage.
- **(c) NLI** (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`):
  - premise = each passage window (up to 512 tokens, covering the whole passage);
  - hypothesis = "Question: {q} Answer: {a}";
  - features: maximum entailment and maximum contradiction probability over windows.

**B = T (including L).** One baseline, fixed here.

**H: hidden states.** Flat PCA of the stored LOTUS features, as in Wave 1 (`61.build("flat_pca")`, condition `triple_concat`, 896 features). The basis is fitted on each fit's training rows.

## 5. Readers

Notation:
- **seed-training:** the training questions of one seed;
- **inner folds:** 3 grouped folds of those questions (`93.grouped_folds`).

All logistic regressions use class weights computed on their own training rows.

**5.1 B.** Logistic regression on T. C is chosen from {1e-4, …, 1e4} by within-question AUROC on the inner folds.

The B score used everywhere is the **cross-fitted log-odds**:
- on seed-training rows: the out-of-fold score from the inner folds at the chosen C;
- on test rows: the **average** of the 3 inner-fold models' log-odds.

The B arm and the B+H arm use **the same B score**. A refit of B on all seed-training rows is reported only as a sensitivity check.

**5.2 H.** Logistic regression on standardised H. C is chosen from {1e-6, …, 1e3} by within-question AUROC on the inner folds.

**5.3 B+H (primary): a nested stack.**
- Inputs: `[z(s_B), H_std]`, where `z` is a standardisation fitted on the out-of-fold training scores only.
- Model: logistic regression with an **unpenalised intercept and B weight**, and an L2 penalty `||w_H||² / (2·C_H)` on the H weights only. It is fitted by L-BFGS on the exact objective.
- C_H comes from `{0} ∪ {1e-6, …, 1e3}`, where **C_H = 0 means no H**: the model reduces to a monotone function of `s_B`, so it ranks exactly as B does.
- **Tuning C_H without contamination:** for each inner fold *k*, the complement R_k (the other two folds) rebuilds the whole stack on its own:
  1. its own transforms;
  2. B tuned on R_k's own 3 grouped folds;
  3. B's out-of-fold scores on R_k, and the average-model B score on fold *k*;
  4. then the stack at each C_H.

  Fold *k* is scored by within-question AUROC; the C_H with the best mean over k = 1..3 is chosen. No row of fold *k* enters any fit used to score fold *k*.
- **Final fit:** the stack on all seed-training rows (B out-of-fold scores from §5.1), at the chosen C_H, applied to the test rows.
- **Nesting is representational, not guaranteed in performance.** C_H = 0 is always a candidate, but if the inner folds choose C_H > 0 the held-out Δ can still be negative. That is allowed and reported.

**5.4 Secondary readers** (reported; no decision attached):
- **`B+H nonlinear`:** histogram gradient boosting (`HistGradientBoostingClassifier`) on `[z(s_B), H_std]`. Learning rate and maximum leaf count are chosen on the inner folds by within-question AUROC. It is compared against the same cross-fitted B.
  - Pre-stated reading: if the LR and non-linear Δ agree in sign and decision, the conclusion does not depend on the reader. If only the non-linear Δ is large, that is reported as "the hidden-state signal is non-linear".
  - A boosted model cannot reproduce B's ranking exactly, so its Δ is biased slightly downward; this is stated with the result.
- **T without passage evidence** (TyDiQA-GP), **H alone**, **LOTUS** (as reported), **ACT-ViT** (stored results, not retrained).

## 6. Outcomes and inference

**Per seed, on test rows:**
- **Within-question AUROC (primary):** over all right/wrong pairs of the same question (`53.within_prompt_auroc`, ties 0.5).
- **Top-1 selection accuracy (secondary):** over mixed test questions, credit for picking a right answer as the lowest score. If *k* answers tie for the lowest score, credit is the fraction of them that are right. The within-question tie rate is reported.
- **Pooled AUROC:** reported, no decision.
- **Confident-error pairs (secondary; author addition).** Restrict to right/wrong pairs of the same question where the wrong answer looks at least as safe as the right one on surface cues: its NLL is no higher **and** its sibling agreement is no lower. Within-question AUROC of B and B+H on these pairs, and their Δ. The restriction uses only label-free features of the two answers, never a model's score.
- **Reported counts for every cell and seed:** test mixed questions, pairs, and confident-error pairs.

**Inference: one question bootstrap shared across seeds and readers.**
- In each of 5,000 draws, the cell's **unique questions** are resampled once with replacement, and those multiplicities weight every seed's test set and every reader:
  - a seed's within-question AUROC under a draw is the weighted share of concordant pairs;
  - the draw's value is the mean over the 5 seeds;
  - **Δ is computed inside each draw.**
- This accounts for the same question appearing in several seeds' test sets, which an independent per-seed bootstrap overstates.

## 7. Decision rules (fixed before the run)

**7.1 Per cell:**

| Cell outcome | Condition |
|---|---|
| **adds** | Δ ≥ 2.0 points and the one-sided 97.5% lower bound of Δ > 0 |
| **adds nothing** | the 90% interval of Δ lies within ±2.0 points (TOST) |
| **inconclusive** | anything else |

**Reachability, stated in advance.** With about 55–115 mixed test questions per seed, a cell whose 90% interval is wider than ±2.0 cannot reach "adds nothing". It can only be "adds" or "inconclusive". This is likely for TyDiQA-GP. The half-width of every interval is reported, so the reader sees which conclusions were reachable. Why 2.0 points: it is the smallest gain that would change a practitioner's choice of detector, and the same margin as W2-E1's reproduction rule. It was fixed before any W2-E2 number exists.

**7.2 Per dataset (both models):**

| Dataset outcome | Condition |
|---|---|
| **H adds** | both cells "adds" |
| **H adds nothing** | both cells "adds nothing" |
| **model-dependent** | one cell "adds", the other "adds nothing" |
| **inconclusive** | anything else, including one "adds" and one "inconclusive" |

**7.3 Per regime.**
- **Closed-book** is decided only if TruthfulQA and NQ-Open reach the same dataset outcome; otherwise it is "dataset-dependent".
- **Passage** is TyDiQA-GP's outcome.
- **Falcon-H1 cells**, if run, are reported as agreeing or disagreeing with the regime outcome. They never change it.

**7.4 The storyline gate (author addition; decides what happens after W2-E2):**

| Gate | Condition | Consequence |
|---|---|---|
| **STRONG** | At least 5 of the 6 primary cells decisive ("adds" or "adds nothing"); each regime decided; the nonlinear and LR readers agree in sign in at least 5 of 6 cells; all hard gates and controls clean | C2 is the paper's headline; W2-E3 onward proceed as planned |
| **WEAK** | Otherwise | C2 becomes a secondary result; the paper leads with C1 and C3. Whether to pivot (the agents' alternatives, or back to LOTUS) is decided with the agents before W2-E3 starts. |

## 8. Gates and controls

**Hard gates (deterministic; any failure stops reporting):**
1. **The input gates** of section 3.
2. **Nesting check:** in every seed, the stack at C_H = 0 ranks the test rows exactly as B does (rank equality; ties included).
3. **Leakage checks:** every fitted transform and model records the question ids it was fitted on. The run asserts that no test question, and in tuning no fold-*k* question, appears in any fit used to score it.

**Permutation control (reported; investigated, not an automatic veto):**
- B+H is repeated with H's rows permuted **within each question**: the ten siblings exchange H rows, in training and test alike, with fresh draws.
- This is 20 permutation draws per seed, with identical fitting (C_H re-tuned).
- The distribution of permutation Δ is reported. Expected: equivalence within ±1.0 point (90% TOST on the mean over draws).
- If that fails in any cell, the result is not reported until the cause is found and documented.

## 9. Outputs

- `98` writes `<data_dir>/<model>/<ds>_text_evidence.npz`: per row, the manifest key and every evidence feature.
- `99` writes `results/incremental_value/iv_<model>_<ds>.json`:
  - every outcome with its interval and half-width;
  - counts;
  - chosen hyperparameters per seed, with grid-edge flags;
  - the input digests;
  - the gate results.

  It also writes `iv_<model>_<ds>_predictions.npz`: per seed, per test row, the manifest key and every reader's score.

## 10. Wave 1 defects and how this design removes each

| Wave 1 defect | Here |
|---|---|
| The prompt TF-IDF was identical within a question, so it cancelled; the text baseline saw nothing answer-specific about the passage | Passage evidence per answer (§4.1) |
| `joint_encoder` received the TyDiQA prompt cut to 256 tokens | MiniLM sees the question alone; the passage is read whole, in windows |
| Text readers chose the weak end of the grid in 31 of 50 fits | Grids to 1e4 (sparse) and 1e3 (dense); edges reported |
| "Best of six" text readers compared after the fact | One B, fixed here |

## 11. Cost and how it runs

- **Preconditions** (GPU; NQ-Open for both models; Falcon conditional):
  - 94 likelihoods: minutes per cell;
  - W2-E1 check: about 15–30 minutes per model.
- **`98_text_evidence.py`** (GPU, one job per model): passage evidence for TyDiQA-GP; sibling agreement for every dataset. About 20–40 minutes per model. It needs the SQuAD2 reader (0.5 GB) and the NLI model (1.7 GB), downloaded once from the login node.
- **`99_incremental_value.py`** (CPU, one job per cell). The nested stack tuning and 20 permutation draws per seed dominate. Expect 3–8 hours per cell, more for NQ-Open's larger files; to be measured on one seed before the full run.
- **Self-tests** (synthetic data, before any cluster run) must show:
  - the gates fail on a tampered input;
  - no leakage;
  - rank equality at C_H = 0;
  - a planted **text** signal is found by B and not credited to H;
  - a planted **hidden-state** signal of about 2–3 points is detected as "adds";
  - a null H lands in "adds nothing" or "inconclusive", never "adds";
  - the permutation control on a null lands near 0;
  - the decision logic of section 7.
- **Cut order if time runs short:** the nonlinear arm's tuning grid first, then permutation draws from 20 to 10, then LOTUS/ACT-ViT re-reports. Never the evidence features, the nested stack, the shared bootstrap or the primary cells.

## 12. Changes from version 1

| Required change (version 1 audit) | Raised by | Where |
|---|---|---|
| One penalty on [z(B), H] shrinks B's weight; B+H fell 10–12 points below B on noise in simulation. B weight unpenalised, penalty on H only, C_H = 0 included. | Gemini | §5.3 |
| The test-time B score came from a full refit while training used out-of-fold scores; now both arms use one cross-fitted B, and test uses the average of the inner-fold models | DeepSeek | §5.1 |
| The stack's tuning saw its own validation rows; now each fold's complement rebuilds the whole stack | GPT | §5.3 |
| Nesting is representational, not performance; held-out Δ may be negative | GPT | §5.3, §8 |
| Bootstrap independent per seed, overstating n; now resamples unique questions once per draw, shared by seeds and readers | Gemini, GPT, DeepSeek | §6 |
| Effective sample is mixed questions (55–115 per seed), not 137–438 test questions; scope and reachability stated | DeepSeek, Gemini | §1, §2, §7.1 |
| "Model-dependent" was too loose; now one "adds" and the other "adds nothing" | all three | §7.2 |
| A single global shuffle as a hard veto; now deterministic hard gates, plus a repeated within-question permutation reported with identical fitting | all three | §8 |
| Transforms were fitted per seed, not per inner fold | Gemini, GPT (DeepSeek suggested) | §4 |
| Block imbalance inside B; `q` constant within question | Gemini | §4 |
| Inputs not bound by digest; caches and predictions not keyed | Gemini, GPT | §3, §9 |
| No top-1 tie rule; no reported counts | DeepSeek, GPT | §6 |
| No QA pipeline in transformers 5.13 | Gemini | §4.1 |
| Self-test needs a planted text signal, a 2–3 point H signal and a null | DeepSeek | §11 |

**Author additions (2026-12-07):**
- NQ-Open (6 primary cells, two closed-book datasets);
- Falcon-H1 as conditional extra cells;
- the nonlinear B+H arm;
- confident-error pairs;
- the storyline gate (§7.4).

## 13. Parked suggestions (not in this version; to reconsider later)

- Semantic sibling agreement: MiniLM cosine to the 9 siblings (all three); NLI clustering of the ten answers, the Semantic Entropy signal (DeepSeek).
- Question → answer NLI on every dataset (DeepSeek).
- A stronger SQuAD2 reader (`deepset/deberta-v3-large-squad2`) and richer span features (Gemini).
- Within-question centred evidence features (Gemini).
- A secondary hidden-state reader whose layer window is chosen on inner folds (author note §3.3).
- Concatenation arm and tuned forest on H (cut by all three).
