# W2-E2: what do hidden states add over a strong text baseline? `(B+H) − B`

**Status.** Design draft, 2026-12-07. Not built, not run. To be audited before any code is written. Once built, this document and the scripts (`98_passage_evidence.py`, `99_incremental_value.py`) must match one to one; if they ever disagree, the scripts are what ran.

**Scope decided 2026-12-07:** Qwen2.5-7B-Instruct and LLaMA-3.1-8B on TruthfulQA and TyDiQA-GP. These are the 4 cells W2-E1 certified. No other models, no GSM8K.

---

## 1. The question

**Given everything a detector can learn from the answer's text and its likelihood, does reading the generator's hidden states still help tell a model's right answers from its wrong ones to the same question?**

This is claim C2. It is the paper's central empirical question.

- **Why within question.** Pooled AUROC mixes two things: which questions are hard, and which answer to a given question is wrong. Hidden states could win pooled AUROC on question difficulty alone. The within-question score asks the harder thing, ranking the ten answers to one question, which is what a detector must do to pick an answer.
- **Why against a strong text baseline.** Wave 1's text baseline had three defects (section 8), so it understated what text can do. A hidden-state gain over a weak baseline says little.

## 2. Data

- **Cells:** the 4 cells above. Each has 10 beam answers per question (TruthfulQA: 817 questions, 8,170 answers; TyDiQA-GP: 440 questions, 4,400 answers).
- **Labels:** stored labels (1 = hallucinated), unchanged. Label quality is W2-E3's job, not this experiment's.
- **Split:** the paper's question-level split (`26.original_harp_split`), seeds 42, 0, 1, 2, 3.
  - Training holds 75% of the model-known questions, with all their answers.
  - Test holds the other known questions plus all unknown ones.
- **Gate:** before anything else, each cell's sequences file is checked against W2-E1's manifest (`results/provenance_v3/manifest_<model>_<ds>.npz`).
  - Each row's token key and text key are recomputed and compared, along with its question id, label and token count.
  - Any mismatch stops the run.

## 3. The feature sets

Everything that is fitted (vocabularies, PCA bases, scalers, classifiers) is fitted on training questions only, inside each seed.

**T: text, no hidden states.** Per answer:

| Block | Content | Notes |
|---|---|---|
| Answer words | TF-IDF of the answer's words and word pairs | Vocabulary from training answers |
| Answer meaning | MiniLM (`all-MiniLM-L6-v2`) embedding `a` of the answer, and `[q, a, q·a, \|q−a\|]` with `q` the embedding of the **question alone** | For TyDiQA-GP the question is split out of the prompt (fixed template), so the encoder no longer receives a 256-token cut of the passage. `q` alone is constant within a question; its products with `a` are not. |
| Form | log word count, log token count, empty flag | |
| Sibling agreement | For each answer: its mean ROUGE-L F1 to its 9 siblings, and the fraction of siblings that agree with it (normalised exact match, or ROUGE-L ≥ 0.7) | Uses no labels and no references, only the model's own other answers. A strong signal in prior work (lexical similarity, self-consistency). |
| Passage evidence (TyDiQA-GP only) | (a) A SQuAD2 reader (`deepset/roberta-base-squad2`) reads the **whole** passage in sliding windows (384 tokens, stride 128) and gives its best span and the no-answer score. Features: token F1 and exact match between the generated answer and that span; the span score; the no-answer margin. (b) Lexical grounding: the share of answer tokens that occur in the passage; whether the answer is a substring of the passage. (c) An NLI model (`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`): premise = each passage window (up to 512 tokens, covering the whole passage); hypothesis = "Question: {q} Answer: {a}". Features: maximum entailment and maximum contradiction probability over windows. | Computed once per answer on GPU (`98`), stored, then read on CPU. Fixes Wave 1's passage-blind text baseline. |

**L: likelihood.** 94's stored mean NLL per answer token, plus total NLL (mean × tokens). Their direction is learned in the fit.

**B = T + L.** One baseline, fixed here. It is never chosen afterwards from a set of candidates.

**H: hidden states.** Flat PCA of the stored LOTUS features, as in Wave 1 (`61.build("flat_pca")`, condition `triple_concat`, 896 features). This is the reader that matched or beat LOTUS and ACT-ViT within question.

## 4. The readers

All are logistic regressions with class balancing. C is chosen on 3 inner folds of whole training questions (`93`'s grouped folds), by **within-question AUROC**.

| Reader | Input | C grid |
|---|---|---|
| `B` | TF-IDF (sparse) + standardised dense blocks of T and L | 1e-4 … 1e4 (9 values, ×10) |
| `H` | standardised H | 1e-6 … 1e3 (10 values) |
| **`B+H`** | `[z(B score), standardised H]`. The B score is **cross-fitted**: on training rows, the out-of-fold B score from the inner folds at B's chosen C; on test rows, B refitted on all training rows. | 1e-6 … 1e3 |

**Why `B+H` is built by stacking and not by concatenating all features.** With B's score as one input, `B+H` can always reproduce B by putting zero weight on H. That is the nesting the contrast needs: `(B+H) − B` measures only what H adds. Concatenating 896 dense columns with tens of thousands of sparse TF-IDF columns under one penalty would let the penalty, not the information, decide the result. Concatenation is still reported as a sensitivity arm (`B+H concat`).

**Grids.** These are wider than Wave 1's, where text readers hit the weak end of the grid in 31 of 50 fits. Every fit records its chosen C and whether that C is at an end of the grid. More than 20% of fits at the weak end is reported as a warning against that reader.

## 5. Outcomes

Per test set and seed:
- **Within-question AUROC (primary):** over all pairs of a right and a wrong answer to the same question (`53.within_prompt_auroc`, ties 0.5).
- **Top-1 selection accuracy (secondary):** over test questions with at least one right and one wrong answer, the fraction where the answer with the lowest hallucination score is right.
- **Pooled AUROC (reported, no decision).**

Each is averaged over the 5 seeds.

**Intervals:**
- A question bootstrap: 5,000 draws of test questions, the same draws for every reader, averaged over seeds as in `92`/`96`.
- The contrast `Δ = (B+H) − B` is computed inside each draw (paired).

## 6. Decision rule (fixed before the run)

Per task (TruthfulQA, TyDiQA-GP), using both models:

| Outcome | Condition |
|---|---|
| **H adds** | In **both** models: Δ ≥ 2.0 points and the one-sided 97.5% lower bound of Δ > 0 |
| **H adds nothing** | In **both** models: the 90% interval of Δ lies inside ±2.0 points (equivalence, TOST) |
| **Model-dependent** | H adds in one model and not the other; reported as such |
| **Inconclusive** | Anything else |

- **No pooling across tasks.** The paper reports the outcome per task. A task where the passage lets text check the answer (TyDiQA-GP) may differ from one where it cannot (TruthfulQA), and that difference would itself be a finding.
- **Top-1 accuracy:** Δ is reported with its interval, with no decision attached.
- **Negative control (must hold, or the pipeline is wrong):**
  - Repeat `B+H` with H's rows randomly permuted, separately within training and test, so that H carries no information about its answer.
  - Its Δ must be within ±1.0 point, with the 95% interval covering 0, in all 4 cells.
  - If it fails, no result is reported until the cause is found.

## 7. Arms reported alongside (no decision attached)

- **T alone, L alone, B, H alone, `B+H`, `B+H concat`, shuffled control.**
- **B without passage evidence (TyDiQA-GP):** shows how much the passage adds to text.
- **LOTUS** (forest on the Tucker-2 core, as reported in the paper), and **ACT-ViT** (stored results, not retrained).
- **Tuned forest on H:** `min_samples_leaf` and `max_features` chosen on the inner folds, with the share of tied scores within questions reported. A forest that outputs many ties is penalised by within-question AUROC.
- **Exact-length pairs:** right/wrong pairs to the same question with identical token counts. B and `B+H` are scored on these pairs only, which removes length as an explanation.

## 8. Wave 1 defects and how this design removes each

| Wave 1 defect (found in round 3) | Here |
|---|---|
| `joint_tfidf` used prompt-only TF-IDF, which is identical for all ten answers of a question, so it cancels within question; the text baseline saw nothing of the passage that could tell answers apart | Passage evidence is computed **per answer** against the passage (span agreement, grounding, NLI) |
| `joint_encoder` received the whole TyDiQA prompt cut to 256 tokens, so the question and much of the passage were lost | MiniLM sees the question alone; the passage is read by the SQuAD2 and NLI models, in windows covering all of it |
| Text readers chose C = 10, the weak end of the grid, in 31 of 50 fits | Grids extend to 1e4 (sparse) and 1e3 (dense); edges are reported |
| Several text readers were compared after the fact ("best of six") | One B, fixed here |

## 9. Cost and how it runs

- **`98_passage_evidence.py` (GPU, one job per model, TyDiQA-GP only).**
  - It also computes sibling agreement for both datasets (CPU-light).
  - Estimate: 20–40 minutes per model. It writes `<data_dir>/<model>/<ds>_text_evidence.npz` (under 5 MB).
  - It needs two models downloaded once from the login node: SQuAD2 reader about 0.5 GB, NLI model about 1.7 GB. MiniLM is already cached.
- **`99_incremental_value.py` (CPU, one job per cell).**
  - 5 seeds × (B, H, `B+H`, concat, control, secondary arms).
  - Estimate: 1–3 hours per cell. Results go to `results/incremental_value/`.
- **Total:** about 1–1.5 GPU-hours, 10–15 CPU-hours, under 50 MB new disk.
- **Self-tests:** both scripts ship one, on synthetic data, before any cluster run.
  - It checks the manifest gate, cross-fitting with no test leakage, that `B+H` nests B, that the shuffled control gives about 0, and the decision logic.
  - It also checks that a planted hidden-state signal is detected as "H adds".

## 10. What the auditor should check (design stage)

1. Does the design answer C2 as stated in section 1, and is within-question AUROC the right primary outcome?
2. Is B strong enough that a positive Δ would be convincing? Is anything a text-only detector could reasonably use missing?
3. Is stacking (section 4) a sound way to nest B in `B+H`? Is anything leaking from test to training through the cross-fitting?
4. Are the decision thresholds and the equivalence margin (2.0 points) sensible for these sample sizes (137–438 test questions per seed, depending on the cell)?
5. Is the negative control sufficient?
6. Anything in section 7 that should be primary, or dropped.
