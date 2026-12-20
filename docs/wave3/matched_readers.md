# Does Qwen still help when both readers are instruction-tuned?

TruthfulQA follow-up approved on 2026-12-20. Plan recorded before the new fits.
The [probability pilot](probability_access.md) found Qwen ahead in 34 of 40
split-level comparisons. Once both confidence sources were included, its direct
mean advantage was 0.90 within-question ranking points (95% interval −0.11 to
+1.90, exploratory). Qwen was instruction-tuned, and the original LLaMA reader
was a base model reading at a shallower relative depth.

## What is already known?

**External readers have already been studied.** [Gupta and Buscaldi, October
2026](https://arxiv.org/abs/2610.02066) compare external observers for span
detection. [Rathmayr et al., October 2026](https://arxiv.org/abs/2610.04642)
use an observer for groundedness. [Panthee, December 2026](https://arxiv.org/abs/2612.01106)
separates writer and reader effects for code using base and instruction-tuned models.
We found no direct answer to the narrower question below. These data have already
informed the design, so this is an exploratory control on a familiar benchmark.

## Primary test

On the 8,170 **LLaMA-Base answers** to 817 questions, compare Qwen2.5-7B-Instruct
and LLaMA-3.1-8B-Instruct. Both read the same answers from a third checkpoint.
Give both detectors the same text, form, sibling agreement and confidence features
from **all three** models. Add one reader's states at a time. Measure the difference
in within-question AUROC points, Qwen minus LLaMA-Instruct, at matched window centers.

* Report each reader's gain over this common baseline. A higher score than another
  reader can still fall below the baseline.
* Show how often the detector's first choice is correct on mixed questions and report
  its paired change. A ranking win alone is insufficient evidence of better selection.
* A 95% interval above +1 point favors a material Qwen advantage. Below −1 favors
  LLaMA-Instruct. An interval within ±1 bounds the difference on these fits. Otherwise
  its magnitude remains uncertain. Report direction separately when zero is excluded.
* A remaining gap can reflect family, pretraining, scale, or other checkpoint differences.
  The LLaMA reader belongs to the writer's family. No inference about privileged knowledge
  or instruction tuning in general follows from these three models.

## Controls and reuse

Repeat the design on Qwen's 8,170 answers as a separate secondary analysis. Here Qwen
reads its own answers. Keep this direction separate from the two outside readers in
the primary test. No change of labels, answer selection, prompt format or generation.

| Added states | Hidden indices | Purpose |
|---|---|---|
| None | — | Shared three-model confidence baseline |
| Qwen-Instruct | 16–24 | Fixed reference |
| LLaMA-Base | 16–24 | Original window under the shared baseline |
| LLaMA-Base | 19–27 | Change depth alone |
| LLaMA-Instruct | 16–24 | Change checkpoint alone at the old window |
| LLaMA-Instruct | 19–27 | Change checkpoint at matched depth |

The center rule in script 64 puts Qwen at 19.5/28 (69.6% through the blocks),
LLaMA's old center at 19.5/32 (60.9%) and its matched center at 22.5/32 (70.3%).
Nine consecutive states preserve eight adjacent updates. The fractional span
still differs. No fitted layer search. Report the effect of depth within each
checkpoint, the effect of the checkpoint at each depth and their interaction.
For the original Qwen and LLaMA-Base arms, also retain the previous two-source
predictions as a bridge. The new baseline has extra columns and a different block
normalization, so interpret the depth and checkpoint contrasts on the shared baseline.

Use identical LLaMA token IDs for both checkpoints, including original stop IDs.
Their vocabularies agree. LLaMA-Instruct accepts the Base EOS even though its
default chat terminator differs. No chat template. Preserve Qwen's pinned streams
and the previous likelihood, entropy and length conventions. Add Instruct mean NLL,
total NLL, NLL per byte, mean predictive entropy and their sibling-centered values.
Instruct token lengths equal Base lengths. Each detector gets exactly the same features
before adding states. Repeat the evaluation excluding the 12 noncanonical writer rows
with fits held fixed.

Reuse both Qwen windows and both original Base windows. For Base reading its own
answers, use 57's existing all-layer file, restoring beam order and checking alignment
against the old window. For Base reading Qwen, add only states 25–27 and updates
24→25 through 26→27. Compare the replayed state at 24 per row and recheck likelihoods.
For Instruct, one forward pass per batch supplies probabilities and the union 16–27
of the two windows. Only pooled features and per-answer summaries are written.
No weights, raw token states or PCA bases are saved.

## Evaluation and execution

Reuse scripts 99–102 for question-grouped splits at seeds 42, 0, 1, 2, 3, nested
tuning and fitting, flat PCA and the zero-weight option. Each statistic gives half
credit for tied correct/incorrect pairs, or fractional credit for tied first choices.
Average splits equally. Use 5,000 shared question bootstrap draws (seed 0) across
every arm and split, with 95% percentile intervals conditional on the fitted models.
Automatic ROUGE-L/BLEURT judgments and reused questions limit external validity.

1. On Newton after a fast-forward pull, dry-run then run
   `bash submit_matched_readers.sh extract`. Base fills only the missing Qwen
   layers. Instruct reads both sets. Two H100 jobs with 45- and 75-minute limits.
   Estimated 1–2 GPU-hours. At most 8.77 GB of new uncompressed feature arrays
   in `../data-crossread/matched_truthfulqa/`.
2. Transfer the three small receipts from `results/matched_readers/` to the same
   local folder. Run `python 104_matched_readers.py --verify --data-dir ../data-local
   --prov-dir ../cluster_results/provenance_v3` locally. Require the old Base layer
   peak correlation above 0.98 on every answer and above 0.999 on average. Require
   replay NLL correlation above 0.999 and mean absolute error below 0.01.
3. On Stokes after a fast-forward pull, dry-run then run
   `bash submit_matched_readers.sh fit BASE_Q_SHA INSTRUCT_Q_SHA INSTRUCT_L_SHA`
   with the printed receipt hashes. Ten jobs, each 12 CPUs and 64 GB for up to
   3.5 hours. Estimated 240–420 core-hours. Each fit checks its feature digests.
4. After all ten jobs complete, copy `results/matched_readers/parts/*.npz` locally
   and run `python 105_matched_reader_value.py --merge --data-dir ../data-local
   --prov-dir ../cluster_results/provenance_v3`. Keep outputs out of Git.

For an approved run, `python 103_follow_probability_access.py --matched-jobs
BASE_JOB_ID INSTRUCT_JOB_ID` on the workstation handles steps 2 and 3 using the
existing SSH sessions. It records the ten Stokes job IDs in
`results/matched_readers/stokes.txt` and exits. Check the queue before retrying a
partial submission. Step 4 remains a separate local operation.
