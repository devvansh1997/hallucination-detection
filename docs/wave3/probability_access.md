# Does the choice of confidence scores change which model spots mistakes better?

Pilot plan agreed on 2026-12-20, before seeing peer probabilities. TruthfulQA only.

**No direct answer found in the papers checked.** All three independent reviews favored
comparing a writer with another model reading the same answers. Two put probability access
first. The broad question of whether hidden states improve a combined output baseline
already has [a study by Li, Ma and Wang](https://arxiv.org/abs/2610.27455).
[Gorbett and Jana](https://arxiv.org/abs/2603.25450) use cross-model probabilities.
[Liu et al.](https://arxiv.org/abs/2404.15993) study combinations of target and tool model
signals. [Panthee](https://arxiv.org/abs/2612.01106) crosses writers and readers on code
and examines reader surprisal. The narrower test here switches the **source of probabilities**
while keeping the two sets of hidden states and the free-form answers fixed.

## Why spend compute on this?

On TruthfulQA, the previous point estimates favored Qwen's states by 2.06 within-question
AUROC points on Qwen's answers and 0.52 on LLaMA's answers. Qwen also led on the other
two datasets in both directions. The old detector always got the writer's likelihoods.
It might already have some of the information in the writer's states.

Take one question and the ten answers LLaMA wrote. Give the detector LLaMA's confidence
scores. Compare adding LLaMA's states with adding Qwen's. Give the detector Qwen's
confidence scores and repeat. Then give it both scores and measure how much each set
of states still adds. Do the same on Qwen's answers. A change of winner would matter
to someone deciding which model's internal signals are worth collecting.

### What the earlier local refits established

The 120 exploratory fits used four text baselines, six writer/dataset combinations and
five splits. Entries are mean within-question AUROC on the 0–100 scale. Relative length
means centered log word and token lengths within the ten answers. NLL means negative
log-likelihood. All probability features in this table came from the writer.

| Writer | Dataset | Previous baseline | Remove NLL | Remove NLL, add relative length | Relative length plus raw and centered NLL |
|---|---|---:|---:|---:|---:|
| Qwen | TruthfulQA | 83.50 | 83.78 | 83.48 | 83.29 |
| Qwen | NQ-Open | 73.71 | 73.70 | 73.62 | 73.83 |
| Qwen | TyDiQA-GP | 89.21 | 88.94 | 88.18 | 88.31 |
| LLaMA | TruthfulQA | 85.79 | 84.50 | 84.89 | 85.62 |
| LLaMA | NQ-Open | 79.08 | 78.08 | 77.73 | 78.91 |
| LLaMA | TyDiQA-GP | 85.42 | 85.28 | 85.37 | 85.60 |

Writer NLL added 0.40 points on average (paired 95% interval 0.03 to 0.79).
With added relative lengths, raw and centered NLL added 0.38 (0.04 to 0.73).
TruthfulQA differed by writer in the original comparison, −0.29 for Qwen and
+1.29 for LLaMA. Those fits tell us nothing directly about peer probabilities.
Reusing old fitted state weights would also miss how the detector adapts.

## Frozen design

* 817 questions per writer, ten beam-sampled answers each. Qwen2.5-7B-Instruct and
  LLaMA-3.1-8B base. No new generation, prompts, labels or model downloads. Keep all
  16,340 rows, including duplicates. There are 458 mixed questions for Qwen and 410
  for LLaMA over the full dataset. Each held-out split includes only about 100–118
  mixed questions per writer, so wide intervals are plausible.
* Verify both sequence file digests and every v3 row. Follow 94 on native ids and
  65 on peer ids, using the scorer's original prompt for the same question. Preserve
  whitespace. Map literal EOS to the scorer's EOS and include it in token scores.
  Compare all decoded completions exactly. Each GPU reruns its own likelihoods as
  a check against v3 (correlation above 0.999 and mean absolute deviation below
  0.01 nats per token, also report maximum and count above 0.0001). The H100 types
  differ. Do not demand bitwise equality. The local tokenizer check found 0 and 61
  literal EOS rows and 11 and 1 changed self re-tokenizations for Qwen and LLaMA
  respectively. Repeat the evaluation excluding those 12 rows with fits held fixed.
* For every answer, sum negative natural log probabilities at the positions that
  predict answer tokens. Also compute mean NLL per token, total NLL per UTF-8 byte
  of decoded text, and mean full-vocabulary predictive entropy. Store only summaries
  and row identifiers. The per-byte denominator excludes literal special tokens.
* Use 99's answer words, embeddings, prompt interaction and sibling agreement.
  Remove both old NLL columns. Include both token counts, word and byte lengths,
  within-question relative lengths and their absolute deviations, literal EOS and
  generation-cap flags in **every** arm. Center features among siblings without labels.
  Use raw and centered versions of the four probability summaries per source.
  Zero unused probability columns so the dense block has fixed width.
* Cross four probability choices (neither, writer, peer, both) with three state
  choices (none, writer, peer). Refit the baseline and both stacks for each probability
  choice. Hold the two PCA projections fixed within each fold. Separately rerun the
  old baseline and writer stack and require both to correlate above 0.999 with 99.
  This pilot compares adding each set individually. The old concatenated state arm
  used a shared penalty and cannot establish the gain of adding one set to the other.
* Retain the original question-grouped split at seeds 42, 0, 1, 2 and 3. Train on
  75% of questions with any correct answer. Test on the rest and all questions with
  no correct answer. Use 99's nested three-fold tuning, training-only transformations,
  out-of-fold scores, flat PCA and optional zero-weight passthrough. Check that no
  question enters both fit and evaluation. No saved intermediate projections.

## What would change our decision?

Primary measure is the percentage of wrong/right pairs from the same held-out question
where the wrong answer scores higher, counting ties as half. Only mixed questions
contribute. Also report how often the lowest-risk answer is correct on mixed questions,
sharing credit across ties.

For each probability choice P, let G(P) be AUROC with writer states minus AUROC
with peer states over the same baseline. The **primary interaction** is
**G(writer probabilities) − G(peer probabilities)**. A negative value means providing
writer probabilities makes the writer's states look relatively less useful.
Show both gaps and both writer directions before averaging. A change in gap alone
does not imply a change of winner. Call a clear reversal only when the two gaps
have opposite signs and their respective intervals exclude zero.

Average five seed estimates equally, then average the two writers equally. Use 5,000
paired question bootstrap draws (seed 0) with identical weights for each question
across arms, seeds and writers. Recompute ratios, differences and averages inside
each draw. Report percentile 95% intervals conditional on the fitted models and
observed splits. Show the five estimates. Repeated questions are never independent
replicates.

* A primary interval entirely inside −1 to +1 AUROC point rules out a material
  **average** shift here. Check for cancellation between writers.
* An interval entirely beyond either boundary supports a material shift. Check which
  reader wins and whether top-choice accuracy moves before proposing a larger study.
* Otherwise the size remains unresolved. Do not scale up just because a point estimate
  looks favorable.
* Secondary estimates are the gains from each set of states over both probability
  sources, and from adding peer probabilities to writer probabilities alone.
  Report continuous estimates and intervals. An interval containing both zero and
  +2 points leaves a potentially useful gain unresolved. These secondary checks
  are exploratory.

The targets are existing automatic ROUGE-L/BLEURT judgments. Both models reread
answers, including their own. Existing state windows use indices 16–24 in networks
of different depths. Training style and model identity differ too. This pilot cannot
establish private knowledge, true factuality, or a general best reader. A larger study
would need relative-depth matching, a matched model control, fresh questions and
independent evaluation of changed selections.

## Run and cost

After approval, push only the tested pilot changes to the research repository.
Both clusters share the checkout. Pull with `git pull --ff-only` before each wave.
Submit from a plain login shell. Run local checks in `hal-det`.

1. Newton, `DRY=1 bash submit_probability_access.sh score`, then the same command
   without `DRY=1`. Two single-H100 jobs in `normal`, 64 GB and four CPUs each.
   Estimated 1–2 GPU-hours total including startup. Cap 2 hours each. Previous
   cross-reads took 276 and 413 seconds excluding startup.
2. After both complete, transfer only `results/probability_access/score_*.npz`
   to the same local directory. Run `python 101_answer_probabilities.py --verify
   --data-dir ../data-local --prov-dir ../cluster_results/provenance_v3`.
   Inspect replay differences before continuing.
3. Stokes, `bash submit_probability_access.sh fit QWEN_SHA LLAMA_SHA` with the two
   printed hashes. Dry-run first. Ten 12-CPU, 64 GB jobs, about 2–3 hours each
   based on the previous reader fits (240–360 core-hours total). Each has a
   12-hour limit, totaling at most 1,440 core-hours. Queuing time is additional.
4. Transfer the ten `parts/*.npz` files to the corresponding local directory.
   Run `python 102_probability_access.py --merge --data-dir ../data-local
   --prov-dir ../cluster_results/provenance_v3`. Retain raw outputs outside Git.
   Review the paired intervals and the top-choice results before deciding on more compute.

For a previously approved two-wave run, the workstation can perform steps 2 and 3
with `python 103_follow_probability_access.py --jobs QWEN_JOB_ID LLAMA_JOB_ID`.
It uses the existing SSH connections, checks Newton every ten minutes, requires two
successful jobs and replays the validation above locally. It checks the shared checkout
and score hashes, runs the Stokes dry run and submits once. It exits after recording
all ten IDs in `results/probability_access/stokes.txt`. An empty or partial receipt
requires checking the queue before any retry. Step 4 is separate.

On the first launch, Newton node evc26 reported no accessible device. The Qwen
allocation was stopped after 230 seconds and replaced with a 110-minute allocation
on a different node. Both jobs now exclude evc26. The total GPU limit stays below
four hours including the interrupted attempt.
