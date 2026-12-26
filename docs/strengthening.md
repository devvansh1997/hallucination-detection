# LOTUS strengthening runs | December 26

These are follow-ups on existing questions. The primary metric is within-prompt
AUROC in points, with half credit for ties. Also report the equal-question
version, top-1 splitting ties among minimum scores on mixed and all held-out
questions, and first-minimum top-1 for historical checks. Keep the question
as the resampling unit. Split estimates overlap. Average splits within setting
and weight settings equally. Do not choose methods using held-out scores.

## Combining output and activation scores

Use the original full-span protocol on the same pinned ten answers. Reproduce
the old fixed C=1 B+LOTUS stack on the six Qwen and LLaMA settings. The main
new comparison is B+LOTUS versus B+AVG. Also compare each to B alone, and
test B+AVG+LOTUS versus B+AVG for remaining predictive value. B uses likelihood,
text, sibling agreement and, on TyDiQA, passage features. AVG is a tuned
linear classifier over depth averages of the same three scaled streams.
Transformations and AVG tuning are rebuilt strictly inside each grouped
out-of-fold training complement. The three outer-training folds for the
combiner are shared with B and LOTUS. The combiner standardizes training
predictions, constrains B's coefficient to be nonnegative, leaves B and
the intercept unpenalized and uses C=1 on every extra coefficient.
Exclude the old CV combiner. The outer AVG scores come from package C.

Archive the six-setting result separately. Falcon extends all three datasets.
Recompute its likelihood and evidence from the original tokens using the
same routines and feature definitions. Check every decoded answer, row key,
token count, input digest and a deterministic nine-question NLL replay.
This verifies the new export. It is distinct from the older v3 all-row
hidden-state replay on Qwen and LLaMA. No answers are generated.

## Independent refits

Independently seed the randomized SVDs and random forests five times within
each of 45 fixed splits. Run both ACT-matched and original protocols. Match
the forest seed for native-width layer averaging. Compare mean metrics of
individual refits, not a prediction ensemble. Average the three archived
ACT within-selected initialization metrics separately. The matched contrast
against ACT is primary. Original-span comparisons concern the two forests.
Report both question-only and joint question plus within-split refit resamples.
Both condition on the outer splits and available ACT runs.

## Directional transfer

Use all six source-to-target directions in TruthfulQA and English TyDiQA-GP
and the five existing split seeds. Source S reads the ten answers of target T
using the cached all-block cross-reads. Calibration uses paired reads of
the same answers. It costs source forwards, even with no target grades.

* Blind split. Choose three quarters of **all** question IDs by a seeded
  permutation before any target correctness screening. Use every target
  answer in that partition to learn the target projection and alignment.
  Train the source projection and forest only on source-known questions
  inside this partition. Hold out all other questions from every fit.
  Dataset identity and grades stored in the caches are checked for integrity.
  The blind splitter, projection and mapping functions require no target
  correctness labels. The supervised target benchmark uses only known
  calibration questions and is fitted separately once transfer scores are fixed.
* Historical split. Reproduce script 66's target-known screen and exclusion
  of target test questions from source training. These scores have a
  different test distribution. Do not attribute a difference between the
  two protocols to target screening alone.
* Primary contrasts are ridge-aligned minus direct source read (proxy) and
  ridge-aligned minus target-supervised. Report both directions and dataset
  summaries, absolute gaps and held-out alignment R-squared. Compare against
  naive coordinates, diagonal sign and scale matching, and centered
  orthogonal Procrustes. As a secondary alternative, regress source forest
  risk directly on unlabeled paired target cores. Both ridge penalties are
  selected by grouped reconstruction R-squared on calibration rows only,
  conditional on the projection fitted to that pool. A small signed average
  gap does not establish equivalence. Direction-specific results matter.

## Queuing and retrieval

Use a separate clean worktree at each pushed commit. Run the following
launchers from their own checkouts after pulling, with the default dry run
and then the explicit --submit argument. Newton uses submit_strengthen_falcon.sh.
Stokes uses submit_strengthen_fits.sh, submit_strengthen_transfer.sh and
submit_strengthen_reports.sh. The Stokes Falcon workers wait for the atomic
Newton outputs using the registered job IDs. Reports have separate dependencies
for common, fusion, matched, original, blind and historical.

The sibling directory results_dec26_strengthen contains stage folders and
job registries. From that directory, check each reports/*/SHA256SUMS with
sha256sum --check. Each summary.md shows primary estimates and intervals.
summary.json contains every paired contrast and splits.json holds run details
including refit variation. To replay from local copies of the original
December 24-26 archives use 136_strengthen_report.py STAGE --local. This
writes to local_reports and leaves the Stokes reports alone.
