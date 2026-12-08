# W2-E1: provenance check and Table 1 label-free rows

**Status.** Check version 3, built 2026-12-05 after the three-agent audit of version 2 (section 12). Run 3 not yet run. Sections 1–9 describe version 3 and match `97_provenance_check.py` one to one; if they ever disagree, the script is what ran. Sections 10–11 record runs 1 and 2 as they happened, with corrections marked.

**For the auditor.** Section 7 lists what to check. Section 12 maps each audit finding to its change.

---

## 1. Purpose

W2-E1 answers two questions before any new experiment uses the stored data.

1. **Do the stored files describe the answers they claim to?** Every later experiment, starting with W2-E2, joins three files row by row:
   - the pinned generations (`<ds>_sequences_v1.pt`: token ids, prompt length, decoded text, labels);
   - the LOTUS features (`<ds>_phase2_features.npz`);
   - the per-answer likelihoods (`<ds>_answer_nll.npz`, written by `94_answer_nll.py`).

   If one file had two answers of the same question in swapped rows, every later number would be quietly wrong.
2. **Can the label-free baseline rows of the paper's Table 1 be reproduced?** They were supplied from outside the project without code (ticket T-001).

It serves claim C3 (provenance and labels) and is a precondition for C2 (W2-E2).

## 2. Scope

- **Cells:** Qwen2.5-7B-Instruct and LLaMA-3.1-8B, on TruthfulQA and TyDiQA-GP (4 cells). These are the cells the paper keeps (decision of 2026-12-04).
- **What W2-E1 certifies:** these 4 cells only.
  - For GSM8K and Falcon-H1, the only guarantee is the earlier question-id agreement (scripts 78, 91, 92, 96), which cannot catch a swap within a question. The paper states that as an assumption, not as a checked result.
  - Any later use of Falcon-H1 (W2-E5) runs this check on Falcon first.
- **What W2-E1 does not certify:** whether the labels are right. That is W2-E3.
- **No new generation.** Only stored data is read.

## 3. Part A: the provenance check

All checks run on **every row** of each cell.

| # | Check | The failure it catches | Why this check and not a weaker one |
|---|---|---|---|
| 1 | The three files have the same number of rows | A truncated or regenerated file | Cheap; must come first |
| 2 | **Metadata and payload.** Question ids and labels agree across the three files. 94's token counts equal the generated token counts. Features have shape (N, 9, D) and are finite for every non-empty answer. A likelihood is finite exactly when the answer has tokens. | A file from a different generation or labelling run; rows reordered across questions; a corrupted or partly written file | Question ids alone were checked before. Labels and token counts catch more, but no metadata check can catch two answers of the **same** question swapped; checks 3–5 do. |
| 3 | **Text.** The stored `decoded_text` of every row equals `tokenizer.decode(answer ids, skip_special_tokens=True).strip()`, the exact call script 39 used to write it. The ten answers of a question share one prompt (identical prompt token ids). | Text permuted, or taken from another run, while the token ids stay put; a wrong prompt/answer boundary in one row | W2-E2's text baseline (TF-IDF, MiniLM, passage checks) and Lexical Similarity read the text, not the tokens. A token check says nothing about the text column. |
| 4 | **Features.** Every non-empty answer is read again by the model, alone, unpadded and teacher-forced. Its peak summary (max over the answer tokens of hidden states 16–24, as script 42) must correlate with its own stored row **at least as well as with any differing sibling's stored row** (near-tie band 1e-4), and at least 0.98. | Two siblings swapped in the features file; features computed for a different answer | Only a replay links a feature row to the answer it came from; a hash cannot. The sibling comparison is the evidence. The 0.98 floor is a sanity bound only (section 12). |
| 5 | **Likelihoods.** Every question is read again through `methods/perplexity.nll_per_beam`, the function that wrote 94's file, with the same batches: one question per batch, rows in file order. Each answer's value must be within 1e-4 nats of the stored one. | Two siblings swapped in the likelihood file; one value changed | Same code, batches and weights give the same numbers. Run 2 matched to 0.0000 on every replayed answer, so 1e-4 is tight without being fragile. |
| 6 | **Controls, one per channel,** on copies of the stored rows. Each must flag every row it corrupted. (a) Features: the differing sibling pair with the smallest margin above the near-tie band is swapped. (b) Likelihoods: the differing sibling pair whose stored values are closest while more than 2e-4 nats apart is swapped, and separately one value is shifted by 5e-4 nats. (c) Text: two differing texts within one question are swapped. | A check that passes everything | A check that has never been seen failing proves nothing. Each channel gets its own control, on its hardest case, so no channel's pass can lean on another's. |

**Details, with reasons.**
- **The peak summary**, and not the quantile or update summaries, because 42 computes all three from the same forward pass and window. Script 69 already showed that the max over the stored window reproduces the stored peak.
- **Why the feature replay is unpadded:** it is a second, independent code path to the stored values. The likelihood replay deliberately uses the original path instead, because only an exact reproduction can tell siblings apart (section 10).
- **Near-ties.** Two siblings that differ only in their last token can have nearly identical peaks. If a differing sibling's correlation is within 1e-4 of the own row's, that row counts as a near-tie. It passes and is counted. For likelihoods, the report counts rows that have a differing sibling within 1e-4 nats. A swap between two such rows could not be seen in that channel, but it would change nothing that channel feeds downstream.
- **Identical answers** within a question (same token ids) are interchangeable and never count against a check.
- **Empty answers** have no tokens. They are checked by checks 2–3, skipped by checks 4–5, and never used as a sibling.
- **The manifest** records, per answer:
  - a key: SHA-256 over a versioned, length-delimited encoding of the prompt and answer token ids;
  - a text key: SHA-256 of the decoded text;
  - question id, beam position, label, token count and the stored likelihood.

  W2-E2 must load it and refuse any file whose keys, text keys or labels disagree. That is a requirement on W2-E2, not something W2-E1 tests.
- **Recorded for reproducibility:** the SHA-256 of each of the three input files, the SHA-256 of this script, the check version and the GPU name.

**Cell rule:** a cell passes when checks 1–6 all pass and every non-empty row was replayed in both checks 4 and 5.

## 4. Part B: Table 1 label-free rows

- **Methods:** Perplexity, LN-Entropy, Lexical Similarity, EigenScore. All four are recomputed with the project's harness (`56_run_method.py`, `methods/`), on the paper's question-level split with 5 seeds (16 jobs, unchanged since run 1).
- **Dropped rows** (decision of 2026-12-04): Semantic Entropy and HaloScope. The harness has no implementation of either, and none of the paper's claims rests on them.
- **Granularity.** Perplexity scores answers; the other three score whole questions. The summary prints each method's unit next to its number.
- **Direction,** fixed by each method's definition and printed per row (all three auditors confirmed it against `methods/*.py`):

  | Method | Score direction |
  |---|---|
  | Perplexity | higher mean answer NLL = hallucination |
  | LN-Entropy | higher mean length-normalised NLL over the K answers = hallucination |
  | Lexical Similarity | lower mean pairwise ROUGE-L = hallucination (the harness negates similarity) |
  | EigenScore | higher log-determinant of the answer-embedding covariance = hallucination |

- **Status per row:**
  - "reproduced" if within 2.00 points (fixed in version 1);
  - otherwise flagged if it matches only 100 minus the harness value (direction flipped);
  - otherwise flagged as a near miss if within 2.00 points plus one seed standard deviation.

  In every case the paper uses the harness value.
- **Each result file is validated:** its method, model and dataset fields must match its file name, and its row count must match the provenance report.

## 5. The W2-E1 verdict (fixed before the run)

| Verdict | Condition | What happens next |
|---|---|---|
| **PASS** | All 4 cells pass part A under check version 3, from this exact script (same SHA-256), with complete coverage; and all 16 harness rows exist and describe the files they are named after | Independent re-audit; if it passes, W2-E2 starts, using the manifest |
| **FAIL** | Any cell fails part A | Stop. Find and fix the mismatch, rerun W2-E1. W2-E2 does not start. |
| **INCOMPLETE** | Anything missing, or a report that is incomplete, from another check version or from another script | Rerun what is missing |

The Table 1 reproduction count is reported, but it is not part of the verdict.

## 6. What was known before the design (run locally on 2026-12-04)

Our standard Perplexity score (mean NLL per answer token, question-level split, 94's stored likelihoods) against Table 1:

| Cell | Table 1 | Ours | Difference |
|---|---|---|---|
| Qwen TruthfulQA | 65.36 | 67.44 | +2.08 |
| Qwen TyDiQA-GP | 55.72 | 34.25 | −21.47 |
| LLaMA TruthfulQA | 68.21 | 76.69 | +8.48 |
| LLaMA TyDiQA-GP | 59.30 | 57.41 | −1.89 |

I also scored 18 alternatives per cell: mean or total likelihood, or answer length; either direction; all answers, question split or answer split. No single alternative reproduces all four cells, so T-001 is not explained by a definition mismatch. Part B's harness Perplexity reproduced these four values exactly, a second, independent code path.

## 7. What the auditor should check

1. `python 97_provenance_check.py --self-test` passes. The self-test uses a tiny random model that writes its own "stored" files, so they are correct by construction. Every row passes on those files, including identical answers and an empty answer at beam 0, and all four in-run controls are caught. Each of these corruptions must make exactly the corrupted cell fail:
   - two siblings swapped in the features file;
   - two siblings swapped in the likelihood file;
   - one likelihood shifted by 5e-4 nats;
   - two siblings' texts swapped in the sequences file;
   - one answer with a different prompt;
   - one label changed in the likelihood file;
   - one non-finite feature value.

   The verdict logic must give PASS, FAIL and INCOMPLETE in the right cases. It must also reject a report from another check version, and a method file whose fields describe another cell.
2. The code matches sections 3–5 of this document.
3. In each `results/provenance_v3/provenance_<model>.json`:
   - `check_version` is 3, and `script_sha256` equals the SHA-256 of the audited script.
   - For every cell:
     - `files.pass`, `replay.text.pass`, `replay.likelihood.pass` and `replay.features.pass` are all true;
     - `coverage_complete` is true;
     - every control is caught.
   - The near-tie counts and the minimum sibling margin are plausible.
4. Per-row values are in `replay_<model>_<ds>.npz`: own correlation, best-sibling correlation and replayed likelihood.
5. `results/provenance_v3/w2e1_verdict.json` gives the verdict. Part B's harness Perplexity values match section 6.
6. Nothing was written outside `results/provenance_v3/`.

## 8. Departures from the round-3 plan, with reasons

| Round-3 plan | This design | Reason |
|---|---|---|
| All 5 settings, including GSM8K | 4 QA cells | Decision of 2026-12-04; the scope limit is stated in section 2 |
| A cryptographic manifest as the main proof | A manifest **plus** replays of every row | A hash links files that contain the same tokens or text. It cannot link a feature row or a likelihood to its answer; only a replay can. |
| 5,000-draw question bootstraps for the audit | None in part A; harness standard deviations over 5 seeds in part B | Part A is a pass/fail integrity check, not an estimate |
| Explain T-001 | Replace T-001 | No single definition reproduces it (section 6); part B shows 6 question-level cells match only with the direction flipped (section 10) |
| Semantic Entropy and EigenScore "if cached" | EigenScore recomputed; Semantic Entropy and HaloScope dropped | EigenScore is in the harness; the other two are not |

## 9. Cost and how to run

**Cost:**
- 2 provenance jobs (GPU, one per model). Estimated 20–40 minutes each: the likelihood pass is about 1 minute per cell, and the feature pass reads every answer alone. The limit is 90 minutes.
- The 16 harness jobs from run 1 are reused; they are not rerun.
- New disk: under 20 MB.

**How to run:**
1. Push, then `git pull` on Newton.
2. From a plain login shell: `DRY=1 bash submit_w2e1.sh`, then `bash submit_w2e1.sh`.
3. When both jobs have finished, on a compute node inside `hal-det`: `python 97_provenance_check.py --summarize`.
4. Copy `results/provenance_v3/` and the two job logs back for the audit.

**Pre-run check on real data (2026-12-05, CPU, the same `text_checks` code, transformers 5.13.0):** 0 text mismatches and 0 questions with differing prompts in all 4 cells. That covers 8,170 TruthfulQA and 4,400 TyDiQA-GP rows per model. Check 3 therefore passes on clean data, and the in-run text control shows it can fail.

---

## 10. Revision after run 1 (2026-12-04)

**Run 1** (commit `a4d0e65`; jobs 1292978 and 1292979; results kept unchanged in `results/provenance/`) gave **FAIL** in all 4 cells under the rule of section 5. The failures came from two of the check's own criteria, not from a misalignment in the data.

**What run 1 showed.**
- **Checks 1 and 2 pass in all 4 cells.** Row counts, question ids, labels and token counts all agree.
- **Every swap control was caught.**
- **The features replay identifies its own row.** All 480 replayed answers match their own stored feature row better than every sibling's. ~~The correlation is at least 0.9993 for 478 of them and 0.996 for two LLaMA TyDiQA-GP answers.~~ **[Corrected 2026-12-05]** The correlation is at least 0.99925 for 478 of them. The other two, LLaMA TyDiQA-GP rows 2131 and 2133, are at 0.99729 and 0.99607, and lead their best sibling by 0.042 and 0.059.
- ~~**All 143 failed answers failed the likelihood criterion, never the feature criterion.** The likelihoods of a question's ten siblings sit very close together: the median gap to the closest sibling is 0.003–0.007 nats.~~ **[Corrected 2026-12-05, found by all three auditors]** 141 of the 143 failed answers failed the likelihood criterion. The other two (rows 2131 and 2133 above) passed both likelihood clauses and failed only the 0.999 feature floor; none failed the sibling-identity test. The median gap from an answer's stored likelihood to its closest sibling's is 0.014–0.027 nats (section 11), not 0.003–0.007. The replay differed from the stored value by a median 0.01–0.03 nats and at most 0.18 nats on Qwen, because it read each answer alone and unpadded, while 94 read the ten siblings in one padded batch, in bf16. At that noise level, a rule asking the replay to be closer to its own row than to any sibling cannot pass, whatever the data.

**What changed in version 2** (decided after seeing run 1, and stated as such):

| Criterion | Version 1 | Version 2 | Reason |
|---|---|---|---|
| Likelihood replay | each answer alone, unpadded; tolerance 0.05 nats | `methods/perplexity.nll_per_beam`, the function that wrote the stored values, with each question's siblings as one batch in file order; tolerance 0.01 nats | Version 2 recomputes the stored values along the path that produced them. Agreement should then be near exact, which is what makes a sibling-level comparison meaningful. |
| Feature correlation floor | 0.999 | 0.99 | The floor was a guess about bf16 precision. It was lowered after seeing run 1, to admit exactly the two answers that failed it (0.997 and 0.996), which lead their siblings by 0.04–0.06. The identity test (own row ahead of every sibling) is unchanged and is what proves alignment. |
| Self-test | features-file swap; label change | adds a swap of two siblings inside the likelihood file | Run 1 showed the likelihood criterion needed its own test |

The pass rule of section 5 is otherwise unchanged. Version 2 writes to `results/provenance_v2/`; the auditor sees both runs.

**Part B finding from run 1.** It is independent of part A and stands as measured.

| | Matches the harness value | Matches only 100 minus the harness value | Matches neither |
|---|---|---|---|
| Question-level methods (LN-Entropy, Lexical Similarity, EigenScore; 12 cells) | 4 | 6 | 2 |
| Perplexity (4 cells) | 1 | 0 | 3 |

- **The question-level rows of Table 1 were almost certainly produced with this harness on these data.** Several cells match to 0.00–0.02 points.
- **But the score's direction is flipped in 6 cells.** This is not an optimistic choice: LLaMA TruthfulQA EigenScore is published at 47.60, the flipped and worse of the two values. It is consistent with reading the harness's `pooled_auroc_flipped` field instead of `pooled_auroc` in some cells. That is an explanation, not something shown.
- **The paper uses the harness values,** with each method's direction fixed by its definition and never chosen on test data.

## 11. Run 2 result (version 2; 2026-12-04)

Commit `a6da30e`; jobs 1293173 (Qwen) and 1293174 (LLaMA); results in `results/provenance_v2/`.

**Verdict: PASS.** Part A passes in all 4 cells; part B results are complete.

| Cell | Files (check 1–2) | Answers replayed | Lowest own-row feature correlation | Largest likelihood difference | Likelihood near-ties | Swap control |
|---|---|---|---|---|---|---|
| Qwen TruthfulQA | pass (8170 rows) | 120 | 0.99957 | 0.0000 | 13 | caught |
| Qwen TyDiQA-GP | pass (4400 rows) | 120 | 0.99970 | 0.0000 | 14 | caught |
| LLaMA TruthfulQA | pass (8170 rows) | 120 | 0.99925 | 0.0000 | 12 | caught |
| LLaMA TyDiQA-GP | pass (4400 rows) | 120 | 0.99607 | 0.0000 | 4 | caught |

- **The likelihood replay matches exactly.** `nll_per_beam` runs a fresh forward pass (no cache), so the exact match is expected: the same code, batches and weights give the same numbers deterministically. It does not mean the stored file was read back.
- **Closest-sibling likelihood gaps,** worked out from the stored values of the replayed questions: median 0.014–0.027 nats. Answers inside the 0.001 tie band are exactly the reported near-ties. For those, the likelihood cannot tell siblings apart and the feature identity test decides; it passed for every one.
- **Version 1's unpadded replay was off by 0.01–0.18 nats,** which is the size of these gaps. That is why version 1 could not pass.
- **No answer was empty and no question had duplicate answers.**

**Part B** is unchanged from run 1:
- 5 of 16 published values reproduce within 2 points;
- 6 more match only 100 minus the harness value;
- 5 match neither, of which 3 are perplexity.

See section 10.

## 12. Audit of version 2 and the changes in version 3 (2026-12-05)

Three independent agents audited version 2 (script SHA-256 `c12bdaa3…`; outputs in the review package, `<agent>/w2e1-audit/`):
- **Verdicts:** DeepSeek BLOCK; Gemini PASS; GPT PASS.
- **Part B:** all three recomputed it and confirmed 5 / 6 / 5.
- **Method directions:** all three confirmed each method's direction in the code.

| Finding | Raised by | Change in version 3 |
|---|---|---|
| **Blocker:** the check never reads `decoded_text`; text permuted between rows would pass, and W2-E2 reads the text | DeepSeek | Check 3: every row's text must equal its decoded tokens, and the answers of a question must share one prompt. Text key in the manifest; text-swap control. |
| Replay covers 12 questions (1.5% / 2.7% of answers); the "caught with good probability" sentence was wrong | all three | Features and likelihoods are replayed on every row; the sentence is gone |
| Section 10 misreported run 1 (2 answers failed only the feature floor) and contradicted section 11's gap figures | all three | Corrected in place, marked |
| The 0.999 → 0.99 floor was moved to admit exactly the two answers that failed it | DeepSeek, GPT | Stated in section 10. In version 3 the floor is a sanity bound of 0.98, set before run 3 because every-row coverage reaches further into the tail than run 2's lowest value (0.996). The sibling margin (min and median) is reported as the evidence. |
| NLL tolerance 0.01 is 100× the observed error; a 0.005 change would pass | DeepSeek | Tolerance 1e-4; a 5e-4 shift control |
| The swap control swapped features and likelihoods together, on the easiest (most different) pair | all three | One control per channel, each on its hardest case |
| An empty answer at beam 0 makes its siblings fail (NaN correlation) | Gemini | Empty answers are never siblings; the self-test covers an empty answer at beam 0 |
| No digests of the input files; no payload shape or finiteness checks | Gemini, GPT | SHA-256 of the three inputs per cell; check 2 adds payload checks |
| The verdict records no version or script hash; stale or mismatched files could be accepted | DeepSeek, GPT | The verdict requires check version 3, the same script SHA-256 and complete coverage, and validates each method file's fields and row count |
| Docstring and design sections 3/7/9 still described version 1 | all three | Rewritten for version 3 |
| The 2.08 Perplexity miss is within one seed s.d.; directions should be printed | DeepSeek, Gemini | Part B prints each method's direction and flags near misses; the 2.00-point rule is unchanged |
| Scope must be stated: GSM8K and Falcon-H1 are not certified | all three | Section 2 |

**Not changed:** the 2.00-point reproduction rule and the 16 harness results. Both are unaffected by any finding.

**Before run 3:**
- The text check was run on the real files on CPU. All 4 cells had 0 mismatches (section 9).
- The extra handling of the tokenizer's space cleanup was dropped: with transformers 5.13.0, every setting decodes to the same text.

## 13. Run 3 result (version 3; 2026-12-06)

Commit `aa4fcfc` (script SHA-256 `afb01469…`); jobs 1297639 (Qwen) and 1297640 (LLaMA), both on an H100; results in `results/provenance_v3/`.

**Verdict under section 5: FAIL.** 3 of 4 cells pass. LLaMA TyDiQA-GP fails on one row of 4,400: row 4302's unpadded feature replay correlates 0.958 with its stored row, below the 0.98 floor.

| Cell | Text (check 3) | Likelihood, every row (check 5) | Features, every row (check 4) | Controls |
|---|---|---|---|---|
| Qwen TruthfulQA | 0 mismatches | max diff 0.0 | min own corr 0.9994; min sibling margin +0.00009; 4 near-ties | 4 of 4 caught |
| Qwen TyDiQA-GP | 0 | 0.0 | 0.9990; +0.00038; 0 | 4 of 4 |
| LLaMA TruthfulQA | 0 | 0.0 | 0.9928; +0.00037; 0 | 4 of 4 |
| LLaMA TyDiQA-GP | 0 | 0.0 | **0.9580** (row 4302); +0.00060; 0 | 4 of 4 |

- **No empty answers and no identical answers** in any cell.
- **Every one of the 25,140 rows** matches its own stored feature row better than any differing sibling's.
- **Row 4302 in detail:** own 0.958 against best sibling 0.902. Its text matches and its likelihood replay is exact. Its nine siblings are all at 0.9999.

**Diagnostic probe after the run** (2026-12-07; GPU; LLaMA; output kept with the audit material). It recomputed every LLaMA row below 0.995 (12 in TyDiQA-GP, 1 in TruthfulQA), plus 6 ordinary rows, along 42's own path:
- the same batch of 16 consecutive file rows;
- zero right-padding with an attention mask;
- bf16, the max over answer tokens of hidden states 16–24, then fp16.

**All 19 rows reproduce their stored feature rows bit for bit** (max abs diff 0), row 4302 included. The stored features are exactly 42's output for these answers. The low unpadded correlations come from batch composition, not misalignment: rows 2440–2444 sit in a batch with no padding at all (row length = batch max length) and still replay unpadded at 0.994. This is the same effect version 2 found for the likelihoods (section 10).

**Consequence:** the 0.98 floor on an unpadded replay was a wrong criterion, not evidence of a data problem.

## 14. Closing verdict (2026-12-07)

**W2-E1 is closed. The stored files are certified aligned for the 4 cells in scope.**

- **By the pre-registered rule of section 5, run 3 is FAIL:** one row of 25,140 is below the 0.98 feature floor. Section 13 shows the floor was the wrong criterion. The row reproduces its stored features bit for bit through script 42's own computation, as do all 19 rows probed.
- **The evidence for alignment is complete on every row:**
  - text matches its tokens;
  - likelihoods reproduce exactly;
  - features match their own row better than any differing sibling's;
  - all per-channel controls are caught.
- **No version 4 was run** (decision of 2026-12-07). It would only restate this result as a formal PASS, at about a day's cost before the Dec 18 evidence freeze.
- **Run 3's results and the probe output go to the next audit round** together with the W2-E2 design, not as a separate audit.
- **Carried into W2-E2:**
  - Its loader recomputes token keys and text keys from the sequences file and refuses any row that disagrees with `results/provenance_v3/manifest_<model>_<ds>.npz`.
  - Its likelihood feature uses 94's stored values with the direction fixed (higher = hallucination), never recomputed.
- **Part B stands as measured:**
  - 5 of 16 published Table 1 values reproduce;
  - 6 match only with the score direction flipped;
  - 5 match neither (the Qwen TruthfulQA Perplexity miss, +2.08, is within one seed s.d.).
  - The paper reports harness values with fixed directions.
