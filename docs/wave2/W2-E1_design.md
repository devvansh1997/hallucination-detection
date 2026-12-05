# W2-E1: provenance check and Table 1 label-free rows

**Status.** Designed 2026-12-04. Not run. This document matches `97_provenance_check.py` one to one; if they ever disagree, the script is what ran.

**For the auditor.** Section 7 lists what to check. Everything else explains why the experiment is built the way it is.

---

## 1. Purpose

W2-E1 answers two questions before any new experiment uses the stored data.

1. **Do the stored files describe the answers they claim to?** Every later experiment, starting with W2-E2, joins three files row by row:
   - the pinned generations (`<ds>_sequences_v1.pt`: tokens, text, labels);
   - the LOTUS features (`<ds>_phase2_features.npz`);
   - the per-answer likelihoods (`<ds>_answer_nll.npz`, written by `94_answer_nll.py`).

   If one file had two answers of the same question in swapped rows, every later number would be quietly wrong.
2. **Can the label-free baseline rows of the paper's Table 1 be reproduced?** They were supplied from outside the project without code (ticket T-001). Our own likelihoods reproduce only 1 of the 4 Perplexity cells (section 6).

It serves claim C3 (provenance and labels) and is a precondition for C2 (W2-E2).

## 2. Scope

- **Cells:** Qwen2.5-7B-Instruct and LLaMA-3.1-8B, on TruthfulQA and TyDiQA-GP (4 cells). Decision of 2026-12-04: these two datasets are the ones the paper keeps. If they verify, the other datasets are assumed sound.
- **No new generation.** Only stored data is read.
- **GSM8K is not part of W2-E1.** Its likelihoods and states were written by one script (77) in one pass, and 78, 91, 92 and 96 have already checked that its question ids agree.

## 3. Part A: the provenance check

| # | Check | The failure it catches | Why this check and not a weaker one |
|---|---|---|---|
| 1 | The three files have the same number of rows | A truncated or regenerated file | Cheap; must come first |
| 2 | Question ids and labels agree across the three files; 94's token counts equal the generated token counts in the sequences file | A file from a different generation or labelling run; rows reordered across questions | Earlier scripts checked only question ids. Labels and token counts catch more, but still cannot catch two answers of the **same** question swapped. Check 3 does. |
| 3 | **Replay.** For 12 questions per cell, every answer is read again by the model, one answer at a time, unpadded and teacher-forced. Its peak summary (max over the answer tokens of hidden states 16 to 24) must correlate at least 0.999 with the stored feature row, **and more than with any differing sibling's stored row**. Its mean NLL must be within 0.05 nats of the stored likelihood, **and closer to it than to any differing sibling's**. | Two siblings swapped in the features file or in the likelihoods file; features or likelihoods computed for a different answer | Only a replay links a feature row to the text it came from: a hash of the text cannot. The "more than any sibling" clause is what makes a sibling swap detectable at all. |
| 4 | **Control.** In a copy of the stored rows, the two most different siblings of one replayed question are swapped; check 3 must flag both | A check 3 that passes everything | A check that has never been seen failing proves nothing |

**Details, with reasons.**
- **The peak summary**, and not the quantile or update summaries, because 42 computes all three from the same forward pass and window. Script 69 already showed on these data that the max over the stored window reproduces the stored peak at correlation ≥ 0.999.
- **The 0.999 and 0.05 nats tolerances** allow for bf16 arithmetic. The stored values came from batched, padded passes; the replay is unpadded.
- **Near-ties.** Two siblings that differ only in their last token can have nearly identical peaks. A sibling within 1e-4 of the own correlation, or 1e-3 nats of the own likelihood, counts as a near-tie. It is reported, not counted as a failure. A swap between such siblings would barely change any feature, so missing it costs nothing.
- **Identical answer strings** within a question are interchangeable and never count against a check. Empty answers have no tokens to replay; they are skipped and counted.
- **12 questions per cell**, drawn with seed 42: half all-wrong and half with at least one right answer, where both kinds exist. That is about 120 answers per cell and 480 in all. Twelve questions are enough because any systematic misalignment shows up at once, and the full files are covered by checks 1 and 2. A random swap affecting a few rows is also caught here with good probability. Its cost is minutes of GPU time per cell.
- **The manifest** gives every answer a key: SHA-256 over a versioned, length-delimited encoding of its prompt token ids and answer token ids. It also records question id, beam position, label, token count and likelihood. W2-E2 loads the manifest and refuses any file whose keys or labels disagree with it.

**Cell rule:** a cell passes when checks 1 to 4 all pass.

## 4. Part B: Table 1 label-free rows

- **Methods:** Perplexity, LN-Entropy, Lexical Similarity, EigenScore. All four are recomputed with the project's harness (`56_run_method.py`, `methods/`), on the paper's question-level split with 5 seeds. That is 16 jobs.
- **Dropped rows** (decided 2026-12-04): Semantic Entropy and HaloScope. The harness has no implementation of either, and none of the paper's claims rests on them. Both are removed from the table with a footnote.
- **Granularity.** Perplexity scores answers. LN-Entropy, Lexical Similarity and EigenScore score whole questions. The summary reports each method's unit next to its number, so the paper never puts the two kinds in one column without saying so.
- **Status.** Each published value is "reproduced" (within 2.00 points) or "not reproduced". In both cases the paper uses the harness value, with one footnote: the label-free baselines were recomputed under a single protocol because the earlier values could not be reproduced. The footnote makes no claim about why.

## 5. The W2-E1 verdict (fixed before the run)

| Verdict | Condition | What happens next |
|---|---|---|
| **PASS** | All 4 cells pass part A, and all 16 harness rows exist | W2-E2 may start, using the manifest |
| **FAIL** | Any cell fails part A | Stop. Find and fix the mismatch, rerun W2-E1. W2-E2 does not start. |
| **INCOMPLETE** | Anything missing | Rerun what is missing |

The Table 1 reproduction count is reported, but it is not part of the verdict. The rows are replaced either way.

## 6. What is already known (run locally on 2026-12-04, before this design)

Our standard Perplexity score (mean NLL per answer token, question-level split, 94's stored likelihoods) against Table 1:

| Cell | Table 1 | Ours | Difference |
|---|---|---|---|
| Qwen TruthfulQA | 65.36 | 67.44 | +2.08 |
| Qwen TyDiQA-GP | 55.72 | 34.25 | −21.47 |
| LLaMA TruthfulQA | 68.21 | 76.69 | +8.48 |
| LLaMA TyDiQA-GP | 59.30 | 57.41 | −1.89 |

I also scored 18 alternatives per cell: mean or total likelihood, or answer length; either direction; all answers, question split or answer split. No single alternative reproduces all four cells. The near-matches use a different definition in each cell, which is what chance alone would produce over 18 tries. So T-001 is not explained by a definition mismatch, and the rows are replaced rather than explained. Part B's harness Perplexity should reproduce our numbers above, which gives a second, independent code path to the same values.

## 7. What the auditor should check

1. `python 97_provenance_check.py --self-test` passes. The self-test uses a tiny random model that writes its own "stored" files, so they are correct by construction. The check must pass on those files and fail on each of:
   - two siblings swapped in the features file;
   - one label changed in the likelihoods file;
   - the verdict logic: PASS, FAIL and INCOMPLETE in the right cases.
2. The code matches sections 3 to 5 of this document.
3. In each `results/provenance/provenance_<model>.json`, for every cell:
   - `files` are all true;
   - the replay has no failed answers;
   - `swap_control.caught` is true;
   - the near-tie count is plausible: a handful, not most answers.
4. `results/provenance/w2e1_verdict.json` gives the verdict. Part B's harness Perplexity values match section 6 to within rounding.
5. No file other than `results/provenance/` and `results/methods/` was written.

## 8. Departures from the round-3 plan, with reasons

| Round-3 plan | This design | Reason |
|---|---|---|
| All 5 settings, including GSM8K | 4 QA cells | Decision of 2026-12-04. GSM8K's files come from one script in one pass (section 2). |
| A cryptographic manifest as the main proof | A manifest **plus** a replay | A hash links files that contain text. It cannot link a feature row to its answer; only a replay can (section 3). |
| 5,000-draw question bootstraps for the audit | None in part A; harness standard deviations over 5 seeds in part B | Part A is a pass/fail integrity check, not an estimate. Part B's rows are reported as the paper's baseline values, as before. |
| Explain T-001 | Replace T-001 | The local check (section 6) found no single definition that reproduces it. The source is external and unavailable. |
| Semantic Entropy and EigenScore "if cached" | EigenScore recomputed; Semantic Entropy and HaloScope dropped | EigenScore is in the harness; the other two are not (decision of 2026-12-04) |

## 9. Cost and how to run

**Cost:**
- 2 provenance jobs (GPU; mostly model loading; about 10–20 minutes each, with a 45-minute limit).
- 16 harness jobs (GPU, 40–60 minutes each per the existing `submit_methods.sh` limits; most of that is model loading).
- New disk: under 10 MB.

**How to run:**
1. Push, then `git pull` on Newton.
2. From a plain login shell:
   - `DRY=1 bash submit_w2e1.sh`
   - `bash submit_w2e1.sh`
   - `METHODS="perplexity ln_entropy lexical_similarity eigenscore" DATASETS="truthfulqa tydiqa_gp" bash submit_methods.sh`
3. When all 18 jobs have finished, inside `hal-det`: `python 97_provenance_check.py --summarize`.
4. Copy `results/provenance/` and the 16 `results/methods/` files back for the audit.
