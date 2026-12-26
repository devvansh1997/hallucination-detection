# All-block summaries, readouts and label budgets

Protocol frozen on December 26 before these refits. The full-span exploratory
results in the December 26 mandatory batch motivated the hypotheses. These are
follow-ups on existing questions. No new test corpus is involved.

## Question and comparisons

Does the advantage of Tucker over layer averaging depend on the classifier
and on how many labeled prompts are available? The primary outcome is
within-prompt AUROC. For each budget compute

    interaction = (Tucker RF - average RF) - (Tucker LR - average LR)

A positive value means the Tucker versus averaging difference is more
favorable under the forest. Report both component differences. A positive
interaction alone does not establish that Tucker wins with either classifier.
Compare both scarce budgets against the 100% budget by subtracting paired
draws. Keep the 5% and 10% estimates separate. Also compare the actual LOTUS
forest with the averaged logistic control at each budget.

## Shared inputs and fitting

Use the three configured writers on TruthfulQA and English TyDiQA-GP.
Each of five original question splits per setting contributes three fits
at 5%, 10%, and 100% of the original known-question training pool, including
the validation allocation. Each question has ten pinned beams. The upstream
known-question screen uses answer grades. These budgets measure access to
the screened pool, not the acquisition cost of finding known questions.

Use the matched ACT answer boundary (drop final generated token, retain
zero-length rows), identical fitting prompts, and the same validation
prompts for all arms in each split. Verify the archived 100% ACT fit/valid
rows and reconstruct scarce sets using script 124, comparing both row lists
to the December 26 E1-4 archive. Only the 5% and 10% labeled pools are
nested. The fitting subsets need not be nested. Exclude every outer test
question from every fit. Check digests against the original extraction
checkout and pin the sequence and archive identities.

- Fit robust clipping and scaling per layer/channel on fitting rows only.
  Reuse this transformation for the peak, static quantile and velocity
  streams. Drop the embedding row and its initial difference.
- Tucker uses ranks (5,64), (5,64), (4,64), totaling 896 coordinates.
  Averaging uses the depth mean of each scaled stream, totaling five times
  the hidden width. Train the 200-tree balanced RF and balanced logistic
  readouts on each. The default forest samples sqrt(width) features.
- Standardize LR coordinates on the fitting rows. The LR path uses the
  ascending grid in script 99 (1e-6 through 1e3), with training-only warm
  starts. Pick the highest validation within-AUROC, breaking ties toward
  smaller C, without refitting on validation. Also report C=1 from the same
  path for every arm, regardless of validation performance. Some validation
  sets contain only one mixed prompt.
- Width sensitivity uses a fixed, data-independent orthonormal random
  projection of the averaged streams to 320, 320 and 256 columns. Use thin
  QR on Gaussian matrices, seeds 20261226 through 20261228. Reuse the same
  draw across budgets and splits. This tests one projection at matched
  width. It cannot separate compression from information lost by that map.
- Forest sensitivity holds either the candidate count (29) or fraction
  (29/896, rounded down after multiplying by input width) at the Tucker
  default when fitting the full-width averaged representation. All forests
  use the same seed in a split. Save the realized feature counts.
- Report newly fitted forests and the archived matched LOTUS scores
  separately. The latter permit a direct sensitivity check on refit drift.

## Evaluation and outputs

Report the within-question fraction of correctly ordered wrong/correct
pairs with half credit for ties. Also report equal-question AUROC and
top-1 for mixed and all test questions, splitting credit across tied
minima. The two first-minimum top-1 columns follow script 124 for comparison
to ACT scarcity aggregates. Average ACT initialization metrics, then split
metrics and finally the six settings with equal weight. Intervals are
percentiles of 3,000 paired question bootstraps with shared multiplicities
across writers, budgets and splits within each dataset, conditional on
the fitted systems. Treat contrasts as exploratory. The scarce ACT archive
has aggregate metrics only. Its comparisons are descriptive.

Run the unittest modules test_readout_budgets, test_actvit_matched and
test_lotus_depth. With the local December 24-26 archives in place,
`python 130_readout_budgets.py --check-local` validates the 90 partitions.
On Stokes preview `bash submit_readout_budgets.sh --dry-run`, then use
`--submit` once from the clean dedicated checkout. Task zero is Qwen/TyDi
seed 42 at all budgets. The other 29 tasks and the report depend on success.
Each task reads one matched cache and emits three atomic prediction files.

The sibling directory `results_dec26_readout/` holds jobs.tsv, the per-split
NPZ files with fit/validation/test rows and scores, splits.json, summary.json,
summary.md and SHA256SUMS. A successful report requires all 90 files from a
single commit. To check the downloaded files, run `sha256sum -c SHA256SUMS`
in that directory. The report can also be recomputed with
`python 131_readout_report.py --local` from this same commit.
