# Author notes on W2-E2, 2026-12-07 (after the design draft, while the design audit runs)

These notes come from the authors, with the analysis done before sharing. They feed the design revision that follows your audit.

## 1. Scope changes the authors want

- **Add NQ-Open** for Qwen2.5-7B and LLaMA-3.1-8B. That gives 6 cells instead of 4, with two closed-book datasets instead of one.
  - Generations, labels and LOTUS features are stored for it.
  - The answer likelihoods (94) and the W2-E1 provenance check still have to run on it first: minutes of GPU per cell.
- **Add Falcon-H1-7B-Base** (TruthfulQA and TyDiQA-GP are stored) **if** its files are usable. That would be 8 cells across 3 architectures. Conditions:
  - it passes the W2-E1 check first;
  - it gets 94's likelihoods, in its own environment `hal-det-h1` (hybrid Mamba kernels);
  - its empty answers are handled as in W2-E1 version 3;
  - its stored layer window (blocks 15–23) is used as stored, and stated as a limitation, because the model is deeper than the other two.

  Falcon must not block the Qwen/LLaMA run.
- **Add a non-linear B+H as a secondary arm,** reported but not used to decide: gradient-boosted trees on the same 897 inputs (B score + 896 H features), against a gradient-boosted B on B's dense inputs.
  - Logistic regression stays primary, because only it guarantees that B+H nests B exactly.
  - Pre-stated reading:
    - LR and non-linear Δ agree: the conclusion holds regardless of the reader.
    - Only the non-linear Δ is large: reported as the finding "the hidden-state signal is non-linear".

## 2. The authors' main concern, in their words

> C2 ("how much can text-based detectors do, versus adding hidden states") is the core of the paper, and every later experiment cascades from it. So W2-E2 must not only survive but thrive. If its results are weak or "not enough", it is pointless to keep running experiments on a failed storyline. We would pivot instead, with the agents' help, or go back to LOTUS.

## 3. Critical analysis of that concern (written before sharing it with you)

**3.1 What "thrive" should mean.** For an analysis paper, both "H adds" and "H adds nothing" are publishable *if they are decisive*. What kills the storyline is an **inconclusive** result: intervals too wide to say either, or signs that flip between models with no pattern.

So the goal is **decisiveness**, not a positive Δ. "Thrive" must never mean tuning the design until H wins. The decision rule stays fixed before the run.

**3.2 What Wave 1 already tells us** (H alone vs text alone; Wave 1's text baselines were weak, and B+H was never measured). Within-question AUROC × 100, from `wave-01-results/batch3/within_question_full/`:

| Cell | H (tuned flat PCA) | LOTUS | Best Wave 1 text (joint encoder / joint TF-IDF) | Likelihood alone | H − best text (95% CI) |
|---|---|---|---|---|---|
| Qwen TruthfulQA | 83.8 | 82.1 | 81.9 | 71.0 | +2.0 (−0.3, +4.3) |
| LLaMA TruthfulQA | 83.2 | 82.7 | 83.9 | 72.4 | −0.7 (−3.8, +2.3) |
| Qwen TyDiQA-GP | 91.2 | 88.1 | 85.4 | 34.4 | +5.8 (+3.0, +8.8) |
| LLaMA TyDiQA-GP | 84.0 | 81.3 | 69.7 | 60.1 | +14.3 (+11.0, +17.9) |

What follows, as hypotheses only, not results:
- **TruthfulQA:** text alone already matches H. Whether B+H beats B depends on whether the two carry **different** information, and Wave 1 never measured the combination. That is W2-E2's genuinely open question.
- **TyDiQA-GP:** H's large lead is over a **passage-blind** text baseline, the Wave 1 bug. W2-E2's passage evidence may close much of it.
- **Caution about circularity.** Labels come from ROUGE-L/BLEURT against reference answers, and TyDiQA-GP references are passage spans. A SQuAD2 reader's span-match feature approximates the labelling rule itself. That is not leakage (no labels or references are used), and it is how real retrieval-augmented verifiers work. But B on TyDiQA-GP may come close to the ceiling because it agrees with the **labeller**, not necessarily with the truth. This interacts with W2-E3 (label audit). W2-E3's frozen re-scoring of W2-E2 predictions against human labels is what tests it.
- **Plausible outcome pattern:** H adds little over a strong B in both regimes. That would be a **negative headline** ("the hidden-state advantage largely disappears against properly built text baselines"). Reviewers scrutinise negative headlines hardest. Their first objection would be "your H was weak", which is why §3.3's second and third points matter.

**3.3 Legitimate ways to make W2-E2 decisive, all fixed before the run:**
1. **More cells.** 6–8 cells, with two closed-book datasets, so a pattern per regime is not one dataset's quirk (§1).
2. **H at its strongest.** A negative claim is only credible against the best reader we have:
   - the non-linear arm (§1);
   - a secondary H whose layer window is chosen on inner folds from the stored all-layer summaries, where those exist (Wave 1 found earlier windows better for LLaMA by 2–3 points).

   The primary H stays as designed.
3. **B at its strongest:** already designed (passage evidence, sibling agreement, both likelihoods).
4. **Narrow paired intervals.** Δ is computed inside each bootstrap draw, B and B+H share their errors, and NQ-Open adds many test questions.
5. **A "where" analysis that makes either outcome informative.** The interpretability angle the paper needs: Δ restricted to **confident errors**, meaning right/wrong pairs where the wrong answer has low NLL and high sibling agreement.
   - **If H adds anywhere,** the prediction is that it adds there, on hallucinations that text and likelihood cannot flag.
   - **If H adds nothing even there,** that is a strong negative.

   Pre-registered as a secondary outcome with its own interval.

**3.4 A go/no-go gate for the storyline, fixed before the run:**

| Gate | Condition | Consequence |
|---|---|---|
| **STRONG** | A decisive outcome ("adds" or "adds nothing") in at least 5 of 6 Qwen/LLaMA cells, consistent within each regime (closed-book; passage); negative control clean in all cells; LR and non-linear Δ agree in sign | C2 is the headline; W2-E3 onward proceed as planned |
| **WEAK** | Mostly inconclusive or model-dependent cells | C2 becomes a secondary result; the paper leads with C1 (readout tuning, feature budget) and C3 (provenance, label audit), which stand on their own. The pivot (agents' alternatives, or back to LOTUS) is decided together with the agents before W2-E3 starts. |
| **FAILED** | The negative control fails anywhere | Nothing is reported until the cause is found |

**3.5 The paper is not single-threaded.** C1 is largely measured (Wave 1 and batch 3), and C3 has its provenance half done (W2-E1). A weak C2 shrinks the paper; it does not erase it. A strong C2 makes it.

## 4. What we ask of you in the revision round

Critique §3:
- Is "decisive, not positive" the right target?
- Is the gate right?
- Is the confident-error analysis well defined and free of selection on test labels?
- Is the TyDiQA-GP circularity point real, and how should the paper handle it?
- Is a secondary layer-selected H worth its cost?
