# LOTUS / hallucination detection: research code

Code behind the LOTUS paper (Tucker-2 summaries of hidden states, a forest on top) and the ACL 2027 evaluation
audit built on it. Everything runs from this folder: scripts load each other by file name, and the Slurm stages run
`python <script>` from the repo root. **Do not move scripts into subfolders** without changing every loader and
submit script (planned for after the January 2027 deadline).

- **Rules for working here:** `AGENTS.md` (conventions, cluster pitfalls, what never to do).
- **History of every session and decision:** `docs/PROJECT_LOG.md`.
- **New to the code:** `docs/ONBOARDING.md`, then `docs/HANDOFF_METHODS.md`.
- The [TruthfulQA probability access pilot](docs/wave3/probability_access.md) and [matched reader follow-up](docs/wave3/matched_readers.md) build on the designs in `docs/wave2/`.
- The [four-dataset reader grid](docs/wave3/reader_grid.md) tests answer selection across three writers and three readers.

## How to read a script

Each numbered script is one experiment or one stage. Its docstring says why it exists, what it reads and writes, and
how to read its result. Every script has `--self-test`. Most results go to `results/<topic>/`. Each `submit_*.sh`
queues the cluster jobs for one script; see "Cluster" below.

## Map of the scripts

**Shared core.** Other scripts load these by file name. Change them only with great care.

| Script | Role |
|---|---|
| `26_grouped_baseline.py` | question-level (paper) split, robust scaling, Tucker-2 projection, `fit_eval` (forest / LR) |
| `27_extract_band.py`, `28_eval_band.py`, `30_pin_manifest.py`, `31_eval_session03.py`, `33_eval_session04.py` | early-session helpers still imported by the pipeline |
| `43_eval_phase2.py`, `44_eval_phase3.py` | LOTUS evaluation; `44` holds `CONDITION_SPECS` and loads the feature files |
| `56_run_method.py` + `methods/` | one harness for every baseline method (perplexity, LN-entropy, lexical similarity, EigenScore, HalluGuard, ACT-ViT) |
| `61_flatten_control.py` | feature reductions at matched width (`hosvd`, `flat_pca`, `layer_mean`, `random_proj`) |
| `78_math_same_question.py` | GSM8K loaders, question folds, same-question statistics |
| `92_text_and_forest.py`, `93_tuned_readers.py` | question bootstrap, text readers, tuned linear readers (Wave 1 onward) |

**Data pipeline, per model and dataset** (run once; outputs live on the cluster)

| Script | Stage |
|---|---|
| `39_generate_dataset.py` → `40_validate_dataset.py` | 10-beam generation, judge labels, validation |
| `42_extract_phase2.py` | LOTUS summaries (`*_phase2_features.npz`) |
| `44_eval_phase3.py`, `52_pipeline_summary.py` | LOTUS results and one report per model |
| `49`–`51` | HARP on our generations; judge agreement with HARP |
| `57`, `59`, `65`, `69`, `74`, `76`, `77` | further stores: all layers, ACT-ViT tensors, cross-reads, token states, RAGTruth, GSM8K |

**Studies, by topic** (the paper and its ablations)

| Topic | Scripts |
|---|---|
| Sessions 01–05: re-baselining and extraction forensics (history) | `26`–`38`, `41` |
| PI-meeting figures | `45`–`48` |
| Competitors: HalluGuard, ACT-ViT | `53`–`55`; `59`, `62`, `87`, `88` |
| Ablations: layers, ranks, window, flattening, spectra, cross-model, K, cost | `57`, `58`, `60`, `61`, `63`–`66`, `85`, `86`, `89` |
| Third model (Falcon-H1) | `67`, `68`, `71`, `72` |
| Token and order studies (closed: order carries nothing) | `69`, `70`, `73`–`75`, `79`–`84` |
| GSM8K | `76`–`78`, `84` |
| ICLR rebuttal printout | `90` |
| Split-protocol audit | `audit_split_protocols.py` |

**ACL 2027 evaluation audit**

| Wave | Script | What it answers |
|---|---|---|
| 1 | `91_within_question.py` | first within-question tests (untuned; superseded by 95/96) |
| 1 | `92_text_and_forest.py` | text-only readers; forest vs linear |
| 1 | `93_tuned_readers.py` | shared tuned readers (library) |
| 1 | `94_answer_nll.py` | per-answer likelihoods for short QA (GPU) |
| 1 | `95_tucker_gap.py` | why LR on Tucker-2 loses to flat PCA |
| 1 | `96_within_question_full.py` | full within-question experiment, joint text baseline, matched pairs |
| 2 | `97_provenance_check.py` | W2-E1: do the stored files describe the same answers; Table 1 label-free rows |
| 2 | `98_text_evidence.py`, `99_incremental_value.py`, `100_hidden_state_value.py` | text features, nested detectors and reader comparisons |
| 3 | `101_answer_probabilities.py` | score both sets of saved answers with one model on Newton |
| 3 | `102_probability_access.py` | compare probability and state sources on Stokes, then merge locally |
| 3 | `103_follow_probability_access.py` | verify the two Newton outputs locally and submit the approved Stokes wave once |
| 3 | `104_matched_readers.py` | extract the missing LLaMA layers and Instruct probabilities on the original answers |
| 3 | `105_matched_reader_value.py` | compare readers at matched layer depth with all three sets of confidence features |
| 3 | `106_reader_grid.py` | score existing answers and extract missing matched layers on Newton |
| 3 | `107_reader_grid_fit.py` | fit the shared baseline and three readers and aggregate held-out scores |
| 3 | `108_reader_grid_control.py` | validate each dataset, release its Stokes fits and merge the full grid |

## Cluster

- **Where things run.** Newton (GPU, `normal` for single H100s) and Stokes (CPU) share one filesystem. Data lives outside the repo in `../data`, `../data-math` and similar folders (see `config.yaml`).
- **Submit scripts.** `submit_<topic>.sh` runs no Python. Run it from a plain login shell, with no conda env active and not inside `srun`. `DRY=1` checks inputs without queuing.
- **Job stages.** `slurm/` holds the job stages; `analysis_stage.slurm` (CPU) and `rebuttal_stage.slurm` (GPU or CPU) run any script.
- **Local checks.** Use the conda env `hal-det`.

## Layout

```
*.py            numbered scripts (above); audit_split_protocols.py
submit_*.sh     cluster submitters, one per script or batch
slurm/          job stages
methods/        baseline methods for 56
docs/           project log, onboarding, method notes, wave2/ design documents
results/        small result files tracked in git (large outputs stay on the cluster)
archive/        retired scripts and old reports, kept for provenance
config.yaml     models, datasets, paths
```
