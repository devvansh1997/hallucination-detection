# What is the hidden-state gain made of? (follow-ups to W2-E2)

Written 2026-12-19, after all six W2-E2 cells were seen (B+H - B: +0.5 to +4.7 points) and before any result of
experiments 1 and 2 below. Script: `100_hidden_state_value.py`. Splits, text baseline B, stack, tuning grids, metric
(within-question AUROC) and question bootstrap are W2-E2's, unchanged.

## 1. Whose hidden states? (`--exp reader`, primary)

Objection to answer: "hidden states win because a 7B model reads text better than TF-IDF and MiniLM".
The other model (LLaMA for Qwen's answers, Qwen for LLaMA's) reads the same answers, after the same question, and its
states go through the same PCA and stack. Only the source of the states changes.

- Primary contrasts: (B + own) - (B + reader), and (B + both) - (B + reader).
- Own clearly ahead in both directions: the generator's states carry something an outside reader does not recover.
- Tie: the gain is good reading of the text, and the claim must say so. A tie needs a tight interval around 0.
- Own ahead for one generator only: confounded with which model is the better reader; reported as such.
- Control: the generator's states shuffled within question, added to B + reader (5 draws). Should be about 0.
- Check: B and B + own must reproduce W2-E2's saved scores for the same seed (correlation > 0.999), else the job stops.
- B already holds the generator's own answer likelihood, so "own" here means beyond that likelihood.

### 1b. Falcon-H1 as a third reader (`--exp falcon`; added 2026-12-19 after seeing 1, before any Falcon result)

Section 1 gave own - reader above 0 for Qwen's answers and at or below 0 for LLaMA's, so "own states" and "Qwen is the
better reader" cannot be told apart. Falcon reads both models' answers (TruthfulQA, TyDiQA-GP; files exist, no GPU).
- Qwen's states beat Falcon's on LLaMA's answers: supports "Qwen is the better reader".
- LLaMA's own states beat Falcon's on LLaMA's answers: leaves room for an own-model effect, but is not proof.
- Limit, fixed in advance: all files hold hidden states 16-24. That is 36-55% of Falcon's 44 layers, against 57-86% of
  Qwen's 28 and 50-75% of LLaMA's 32. Falcon losing may therefore be a layer effect. Falcon matching or beating a
  model's own states is the informative outcome.

## 2. How many labels? (`--exp labels`)

B, B+H and H alone trained on 5, 10, 25, 50 and 100% of the training questions; 3 nested subsamples per seed below 100%.
The PCA basis uses all training answers, since it needs no labels; at 100% this differs slightly from W2-E2, where the
basis was also refitted inside the tuning folds. A share with fewer than 24 mixed training questions in any draw is not reported.
Reported: gain at each share, and gain at that share minus gain at 100%.

## 3. Where is the gain? (`--breakdown`, descriptive, no fitting)

W2-E2's saved test scores, split by answer pair: whether likelihood and sibling agreement mislead, relative answer length,
share of wrong answers in the question, and the size of the text score gap. "Fixed" = B ranks the pair wrongly and B+H rightly.
The direction-based strata (cues mislead) select pairs where part of B is wrong, so some gain there is expected from any useful
extra signal. The gap strata use only the size of B's gap, not its direction, and do not have that problem.
