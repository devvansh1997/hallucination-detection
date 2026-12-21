# Does LOTUS benefit more than flattened PCA from access to all layers?

Frozen on 2026-12-21 before fitting this comparison. The original nine-block results and prior exploratory work on these datasets are already known.

## Design

Use the saved answers of Qwen2.5-7B-Instruct, LLaMA-3.1-8B Base and Falcon-H1-7B Base on TruthfulQA and English TyDiQA-GP. These are three self-read comparisons. Because the checkpoints generate different answers and differ in tuning, a model difference alone cannot establish a causal effect of architecture.

Use all ten beams per question including repeats, the existing automatic hallucination labels, and the [pinned sequence hashes](wave3/reader_grid_inputs.sha256). Keep all 817 and 440 questions per model. For every model and dataset use the paper's grouped HARP split, seeds 42, 0, 1, 2 and 3. Train on 75% of questions having a correct beam. Evaluate on the remaining known questions and all unknown questions.

* Rebuild both depths from the same all-layer extraction. For the paper window use hidden indices 16 through 24 inclusive (zero-based blocks 15 through 23). For all blocks use indices 1 through the final returned hidden state. Exclude embeddings. Use only adjacent updates inside the selected window. Keep the extraction API's last hidden state, which may reflect final normalization.
* Compare the original Tucker-2 LOTUS representation with PCA on flattened layer-by-feature matrices separately for each of the same peak, range and update streams. Apply the same training-only robust scaling. Use the published layer ranks 5, 5 and 4. The main comparison has 64 feature directions, giving 896 coordinates total. For the compression check, retain 16 or 32 directions per layer factor and the corresponding leading PCs per stream for totals of 224 and 448. These are nested prefixes of the fitted full-size projections.
* Primary classifier is the original balanced 200-tree random forest. A second comparison uses standardized balanced logistic regression in both arms. Choose C by within-question AUROC on three grouped training folds over powers of ten from 1e-6 to 1e3. Refit scaling and bases inside each fold. No test selection or training on held-out questions.

## Decision

The primary contrast in each cell is the change in the LOTUS minus PCA gap from the paper window to all blocks, in pooled AUROC points with the 896-coordinate forest. Show both absolute method scores and both gaps. Equal-weight the six paired changes for the overall estimate. A positive change can just mean closing a deficit. Claim a win only where LOTUS actually beats the corresponding PCA baseline. Report within-question pair AUROC, mixed-question top-choice accuracy, the linear control, and both smaller widths separately. A gain confined to one reader or one benchmark narrows the claim. Treat model-specific findings as exploratory. A general benefit requires consistent evidence across datasets.

Use paired resampling of question IDs within each dataset, preserving all beams and the same question weights across models, arms and seeds. Average the five split estimates. The intervals describe evaluation-sample uncertainty conditional on these fits. They do not treat seeds as independent datasets. Separate pointwise intervals from the overall primary comparison. Preserve missing results explicitly. Keep all comparisons regardless of which method wins.

## Execution

The shared project uses Newton for missing Falcon summaries and Stokes for CPU fits. Reuse Qwen and LLaMA all-layer files. No model or data downloads. Run the extraction stage before submitting fits. The two Stokes wait jobs look for the corresponding Newton exit records. Seed 42 runs first in each cell, followed automatically by the other four seeds only on success. The report depends on termination of all scheduled fits. All raw features remain outside Git. Only keyed scores, fit metadata, job receipts and evaluation summaries go in the ignored results/lotus_depth directory.

```bash
# Newton
git pull --ff-only
bash submit_lotus_depth.sh extract
# Stokes
git pull --ff-only
bash submit_lotus_depth.sh fit
```

Set DRY=1 to preview either submission. The registry prevents repeat submission of recorded jobs on an ordinary rerun. Inspect failures before resubmitting any affected stage.
