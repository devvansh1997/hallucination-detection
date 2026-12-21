# Does the choice of reader improve answer selection across datasets?

Plan fixed December 21, 2026, before new fits. The [matched pilot](matched_readers.md)
suggested a first-choice gain on TruthfulQA. The pilot's primary pairwise comparison
was inconclusive. This follow-up makes first-choice accuracy primary on three other
datasets. Some questions already appeared in earlier studies of this project.

## Scope

| Dataset | Questions shared by the three writers | Answer rows | New fits |
|---|---:|---:|---:|
| TruthfulQA | 817 | 24,510 | 5 |
| TyDiQA-GP, English | 440 | 13,200 | 15 |
| NQ-Open | 3,610 | 108,300 | 15 |
| TriviaQA | 2,000 of 9,960 | 60,000 | 15 |
| Total | 6,867 | 206,010 | 50 |

Every writer supplies ten saved beam-sampled candidates per question. Keep all
duplicates and all automatic labels. The [input digests](reader_grid_inputs.sha256)
pin the sequence files. For TriviaQA draw 2,000 unique question IDs from 0..9959
with NumPy default_rng(20261221), sort and apply the same subset to all writers.
The sample keeps the PCA fits within the CPU and storage budget. No new generation.

* Writers are LLaMA-3.1-8B Base, Falcon-H1-7B Base and Qwen2.5-7B Instruct.
* Readers are Qwen2.5-7B Instruct (hidden indices 16–24), LLaMA-3.1-8B Base and
  LLaMA-3.1-8B Instruct (both 19–27). Use 64's matched window centers and 104's
  identical token streams for the LLaMA pair. Falcon is a third-family writer.
* For each writer and split fit one shared baseline, then add each reader's states
  separately. Use 98's text and agreement features including span, grounding and
  entailment evidence for TyDiQA. Keep 105's probability, entropy, length and
  termination controls. On Falcon answers, use Qwen and LLaMA token counts and
  all three readers' probabilities. Keep the original cap and EOS flags. A zero-byte
  completion uses a denominator of one for NLL per byte and has a blank indicator.
* Reuse the two completed TruthfulQA writer cells including all ten splits. There are
  36 writer/reader/dataset combinations, six from the pilot. All new held-out scores
  use the same five seeds (42, 0, 1, 2, 3), 75% of known questions for training,
  three-fold nested tuning and training-only PCA. The PCA bases remain in memory.

## Primary question and interpretation

Among answers to the same question with at least one correct and one incorrect
candidate, how often does the lowest-risk candidate carry a correct label? Ties
split credit. The primary contrast is Qwen-Instruct minus LLaMA-Instruct in percentage
points. Average the five split differences equally for each writer/dataset, then
give LLaMA-Base and Falcon equal weight within each of NQ-Open, TyDiQA and TriviaQA.
Average those three datasets equally. Both instruction-tuned readers are outside
checkpoints in these six comparisons. Falcon is outside both reader families.
Qwen as writer is a separate self-reading control. Keep all TruthfulQA results out
of the primary estimate.

Use 5,000 question bootstrap draws with shared weights across readers, writers and
splits within a dataset and independent draws across datasets. Recompute the ratios
and averages inside each draw. Report paired percentile 95% intervals conditional
on the fitted splits and these particular datasets. Never count seeds as independent
studies. Report wins, ties and losses, each dataset mean, the Falcon-only estimate
and each leave-one-dataset-out estimate. A positive interval supports an average
advantage. Describe a consistent direction only if all three dataset means favor
the same reader. Report the actual magnitudes and flag any contradictory cells.
An interval spanning zero leaves the direction uncertain.

Also show each reader's gain over the shared baseline, the matched Base reader,
within-question AUROC with half credit for ties, and held-out sensitivity excluding
blank answers before computing mixed questions and winners, keeping fits fixed.
Falcon has 873 blank answers out of 4,400 on TyDiQA. Report any sensitivity of the
conclusion. These endpoints are secondary. Label quality, shared model families
and candidate sampling limit claims about general verifier quality.

## Execution

The shared checkout and Lustre files are the handoff. After fast-forward pulls,
use the plain login shells and dry-run each stage first. The submitter records the
scheduler IDs in `results/reader_grid/jobs` and skips existing submissions.

1. On Newton run `bash submit_reader_grid.sh extract`. Twelve independent H100
   jobs score three readers on four datasets. The Qwen job also fills missing
   text evidence. Replay shared layer 24 before reusing old arrays. Keep only
   the missing summaries under `../data-crossread/reader_grid/`. The upper
   estimate before compression is 130.5 GB of new hidden feature arrays.
2. On Stokes run `bash submit_reader_grid.sh fit`. Fifty CPU fits are placed on
   user hold. No fit can begin before its dataset passes validation.
3. On Stokes run `bash submit_reader_grid.sh control`. One small Slurm job on
   Stokes validates the three Newton outputs per dataset, releases the corresponding
   held fits and merges the completed results. It needs no PC or SSH connection.
   Failures are recorded, never silently folded into a partial average.
4. Check `results/reader_grid/` and `slurm_logs/rg-*` for results and diagnostics.
   The GPU time limits total 19.5 hours. The CPU fit limits total 6,240 core-hours.
   The controller requests one CPU for up to six days to accommodate queue delays.
   It checks the shared status files every three minutes and writes changes to
   `progress.json`. It writes `summary.json` only after all fits pass. A missing
   completion file at the deadline leaves the affected work incomplete. Inspect
   the logs before restarting the controller. Already released fits run independently.

## TriviaQA recovery, December 21

Newton job 1325204 stopped before saving any TriviaQA output for the LLaMA-Base
reader. On its own answers the minimum correlation between the old and replayed
layer 24 was 0.976060, below the required 0.98. The mean was 0.999997. Controller
1245495 left all 15 TriviaQA fits on hold and exited after the other 35 completed.

After examining the three available datasets, we changed how we obtain one window.
For LLaMA-Base reading its own TriviaQA answers, compute all nine hidden states
19–27 and eight updates together. Exclude the previous features from this cell.
Repeat the forward pass on all 20,000 answer rows and compare the fresh pooled
state at 24 to direct max pooling in the second pass. Retain the same correlation
cutoffs, strictly above 0.98 for every row and 0.999 on average. This checks
repeatability of the new data. The discrepancy with the old file remains unresolved.
The other two writers for this reader already called for full windows.
This adds about 4.6 GB before compression. The sample, answers, features used by
the detector, splits, endpoints and analysis weights are unchanged.

Only the failed extraction and controller need replacement. After a dry run, use
`bash submit_reader_grid.sh extract 1325204` on Newton and then
`bash submit_reader_grid.sh control 1245495` on Stokes. Each retry requires
an explicit failure status, archives the earlier job list in `jobs/history/`
and updates one ID. Keep the original fit jobs. Recheck the old verification
records against their original code and file digests before merging. Record
the code versions per dataset in the final summary.
