# ACT-ViT on the same answers as LOTUS

## Scope and decision

This is a planned, matched evaluation of the **single-dataset ACT-ViT(s)** detector. The [released generation driver](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/create_raw_datasets.py) decodes one answer per query. Its original benchmark gives no correct-versus-incorrect pairs within a question. Reproducing the full 15-source joint benchmark would also change generators, data and labels.

Use this experiment only to compare detectors under a shared ten-answer protocol. Describe it as an adaptation. A claim of reproducing the published test numbers would be unsupported. The paired results of the new search have not been seen. The benchmark, earlier fixed ACT-ViT runs and LOTUS scores were already examined before this plan. A future comparison on these questions is exploratory.

## Design fixed for the comparison

* The four settings with HARP coverage are Qwen2.5-7B-Instruct and LLaMA-3.1-8B Base on TruthfulQA and English TyDiQA-GP. No questions or beams are added or removed. This does not evaluate Falcon, NQ-Open or TriviaQA. HARP has its own question draws and stays outside the paired analysis.
* Reuse the original 896-feature, 200-tree LOTUS fits. The primary contrast is nine-block LOTUS (zero-based 15 through 23) minus tuned ACT-ViT(s), in within-prompt AUROC points, equally weighted over those four settings. All-block LOTUS and highest-ranked answer accuracy on mixed questions are secondary. Keep both depths regardless of which wins.
* Five outer splits use seeds 42, 0, 1, 2, 3. Each holds out 25% of questions having at least one correct answer, plus all questions with no correct answer. The exact saved question, row, beam, answer key and label must match the LOTUS test file. Inside the training portion, the first fold of five-way shuffled StratifiedGroupKFold (random state 42) supplies validation. All beams of a prompt stay together. The original driver stratifies individual examples. Applying that split to ten answers would leak questions.
* The ACT-ViT implementation is pinned to [296e84e](https://github.com/BarSGuy/ACT-ViT/tree/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c). Use the [released grid](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/sweeps/1_15/ACT_ViT/Training_sweep_Qwen_TriviaQA.yaml) as the single-dataset recipe. It sets batch 128. The [NeurIPS paper, Appendix A](https://papers.nips.cc/paper_files/paper/2025/file/7b8694d58c34b9bec9c2f29735c3a250-Paper-Conference.pdf#page=23) specifies 64 for single-dataset training. This plan follows the released code, with its 24 settings and three initialization seeds. The software versions on this cluster differ from the authors' original environment.
* Run the frozen generator over each pinned token stream in bfloat16, with no resampling. Use the embedding and all block outputs at answer positions up to, but excluding, the final generated token. This follows the positions returned by the [generation helper](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/utils/generation_utils.py). Our replay can still differ numerically from incremental generation. The earlier cached inputs included the terminal token and are unsuitable for this search.
* Use the authors' zero padding, layer max pooling and 8 by 100 resolution. Store the non-padding token columns in float16 and restore zeros for every batch. The width is padded to 4096. The Qwen adapter is index 2. The 4096-wide LLaMA adapter is index 1 and is trained from scratch on our 3.1 Base model, which differs from their LLaMA-3 Instruct checkpoint. No pretrained classifier is transferred.
* The official model is trained with correctness as the positive class, binary cross entropy, AdamW, 0.001 learning rate, cosine decay, 10% step warmup, four heads, dropout 0.3 and 15 epochs. The grid varies depth (1 or 3), hidden width (128 or 1024), patch (1 by 1, 8 by 1 or 4 by 2) and weight decay (1 or 0.001). The software does not use a tracking service.
* Select by **validation AUROC across answers** to preserve the authors' training criterion. Following their [selection script](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/utils/results_scraper.py), use the configuration containing the highest validation run over all 72 fits. Break ties by first epoch and release grid order. Keep that configuration's best validation epoch for each of seeds 0, 1, 2. Score test answers only after all trials finish. The classifier risk is one minus predicted correctness. Report the mean of the three metrics, never a test-selected seed or a prediction ensemble.
* Within each split compare all incorrect-correct pairs of answers to the same question with half credit for ties. Average over splits. Resample question IDs 3,000 times per dataset, retaining the same weights for both generators, detectors and all splits. Intervals describe conditional evaluation uncertainty. Only the four-setting contrast is primary. A gain on one task or an interval covering zero does not support a general superiority claim.

## Execution

The repository sits beside the pinned ACT-ViT checkout and the existing data folder. The 20 original LOTUS files belong in results/lotus_depth/{qt,qy,lt,ly}/split_*.npz. No source models are downloaded. The ACT-ViT dependencies are vit-pytorch 1.8.9 and einops 0.8.0. Use the existing hal-det environment on Newton.

Local checks and submission previews make no Slurm calls.

```bash
python -m unittest test_actvit_matched test_lotus_depth
python 112_actvit_protocol.py preflight --data ../data-local
bash submit_actvit_matched.sh profile
bash submit_actvit_matched.sh study
```

The optional hardware check is a separate submission on Newton from a plain login shell after updating the checkout. It validates split identities, then trains on synthetic tensors only for a few steps per distinct shape. It never starts extraction or a search. Its 20-minute limit is a cap, not a predicted runtime.

```bash
bash submit_actvit_matched.sh profile --submit
```

Review results/actvit_matched/profile.json before deciding whether to run the study. Its time estimate includes training and validation steps with full-size synthetic batches. It omits extraction, queueing, checkpoint writes, startup and filesystem delays. Stop if a shape fails, if the estimate is outside budget, or if the adaptation does not answer the intended question. Changing batch size or shrinking the grid would require reporting a different configuration.

A separate study submission uses `bash submit_actvit_matched.sh study --submit`. It would queue four extractions and 20 dependent searches (1,440 fits), followed by one CPU report on success. The 19.3 GB activation estimate excludes checkpoints. The script records job IDs and refuses duplicate submissions. No laptop connection is needed after submission. A search saves the best three states and validation history at each completed configuration. If a job stops, inspect the logs, registry and remaining dependencies before replaying only the missing work on the same commit.

The final comparison.md and comparison.json under results/actvit_matched appear only after the complete sweep. Selected configuration, test scores, labels, split identities, code hashes and trial validation scores are stored under each setting. Do not combine the previous fixed configurations with the new tuned results.
