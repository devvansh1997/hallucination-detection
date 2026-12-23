# ACT-ViT on the same answers as LOTUS

## Scope and decision

This is a matched evaluation of the **single-dataset ACT-ViT(s)** detector. The [released generation driver](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/create_raw_datasets.py) decodes one answer per query. Its original benchmark gives no correct-versus-incorrect pairs within a question. Reproducing the full 15-source joint benchmark would also change generators, data and labels.

Use this experiment only to compare detectors under a shared ten-answer protocol. Describe it as an adaptation. A claim of reproducing the published test numbers would be unsupported. The paired results of the new search have not been seen. The benchmark, earlier fixed ACT-ViT runs and LOTUS scores were already examined before this plan. The paired comparison on these questions is exploratory.

## Design fixed for the comparison

* The four settings with HARP coverage are Qwen2.5-7B-Instruct and LLaMA-3.1-8B Base on TruthfulQA and English TyDiQA-GP. No questions or beams are added or removed. This does not evaluate Falcon, NQ-Open or TriviaQA. HARP has its own question draws and stays outside the paired analysis.
* Reuse the original 896-feature, 200-tree LOTUS fits. The primary contrast is nine-block LOTUS (zero-based 15 through 23) minus tuned ACT-ViT(s), in within-prompt AUROC points, equally weighted over those four settings. All-block LOTUS and highest-ranked answer accuracy on mixed questions are secondary. Keep both depths regardless of which wins.
* The matched comparison is nine-block LOTUS on ACT's fitting rows and answer span minus ACT-ViT(s) selected by within-prompt validation AUROC. Display it alongside the primary contrast even if conclusions differ. Additionally refit LOTUS on ACT's fitting rows using the original full-span features. Comparing this control with original LOTUS measures the effect of withholding validation questions. Comparing it with the matched control also reflects any numerical differences between the original and replayed features. Use both depths, fixed ranks and the same forest for each control. Fit scaling, factors and classifier only on fitting rows. The two new controls require 80 forest fits.
* Five outer splits use seeds 42, 0, 1, 2, 3. Each holds out 25% of questions having at least one correct answer, plus all questions with no correct answer. The exact saved question, row, beam, answer key and label must match the LOTUS test file. Inside the training portion, the first fold of five-way shuffled StratifiedGroupKFold (random state 42) supplies validation. All beams of a prompt stay together. The original driver stratifies individual examples. Applying that split to ten answers would leak questions.
* The ACT-ViT implementation is pinned to [296e84e](https://github.com/BarSGuy/ACT-ViT/tree/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c). Use the [released grid](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/sweeps/1_15/ACT_ViT/Training_sweep_Qwen_TriviaQA.yaml) as the single-dataset recipe. It sets batch 128. The [NeurIPS paper, Appendix A](https://papers.nips.cc/paper_files/paper/2025/file/7b8694d58c34b9bec9c2f29735c3a250-Paper-Conference.pdf#page=23) specifies 64 for single-dataset training. This plan follows the released code, with its 24 settings and three initialization seeds. The software versions on this cluster differ from the authors' original environment.
* Run the frozen generator over each pinned token stream in bfloat16, with no resampling. Use the embedding and all block outputs at answer positions up to, but excluding, the final generated token. This follows the positions returned by the [generation helper](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/utils/generation_utils.py). Our replay can still differ numerically from incremental generation. Apply the original LOTUS pooling to this same slice before ACT's layer pooling. The full-span control continues to use the original summaries, which include the final token. Of 25,140 answers, 140 reached the token limit without a configured stop token.
* In each setting check the first three distinct fitting questions in file order with at least three retained columns, restricting to the intersection of all five fitting sets. Feed the saved tokens one by one through the cache and use the authors' hidden-state helper. Require identical shapes and embeddings, finite cosine similarities and mean token-by-block cosine of at least 0.95 for each sampled answer, excluding embeddings. Log the minimum layer mean and maximum absolute difference as well. This is a gross alignment check chosen for bfloat16 replay. It cannot establish exact equivalence for the population.
* Use the authors' zero padding, layer max pooling and 8 by 100 resolution. Store the non-padding token columns in float16 and restore zeros for every batch. The width is padded to 4096. The Qwen adapter is index 2. The 4096-wide LLaMA adapter is index 1 and is trained from scratch on our 3.1 Base model, which differs from their LLaMA-3 Instruct checkpoint. No pretrained classifier is transferred.
* The official model is trained with correctness as the positive class, binary cross entropy, AdamW, 0.001 learning rate, cosine decay, 10% step warmup, four heads, dropout 0.3 and 15 epochs. The grid varies depth (1 or 3), hidden width (128 or 1024), patch (1 by 1, 8 by 1 or 4 by 2) and weight decay (1 or 0.001). The software does not use a tracking service.
* Select twice from the same training trajectories. Keep the best epoch for each initialization separately by pooled validation AUROC (the released training criterion) and within-prompt validation AUROC (the study endpoint). Use the same correctly oriented, pair-weighted metric with half credit for ties on validation and test. For each criterion use the configuration containing the highest validation result across 72 fits. Extending the authors' [joint selection script](https://github.com/BarSGuy/ACT-ViT/blob/296e84edc5b6fcc3e82961b1bd27a0cf415dfb6c/utils/results_scraper.py) to single-dataset training is our study choice. Break ties by first epoch and release grid order. Keep each selected configuration's three seed-specific checkpoints. Freeze both selections before test inference for that split. Risk is one minus predicted correctness. Average the three test metrics without ensembling predictions or selecting a test seed.
* Within each split compare all incorrect-correct pairs of answers to the same question with half credit for ties. Average over splits. Resample question IDs 3,000 times per dataset, retaining the same weights for both generators, detectors and all splits. Intervals describe conditional evaluation uncertainty. Only the four-setting contrast is primary. A gain on one task or an interval covering zero does not support a general superiority claim.

## Execution

The repository sits beside the pinned ACT-ViT checkout and the existing data folder. The 20 original LOTUS files belong in results/lotus_depth/{qt,qy,lt,ly}/split_*.npz. No source models are downloaded. The ACT-ViT dependencies are vit-pytorch 1.8.9 and einops 0.8.0. Both clusters must see the same checkout, all-block features and model cache. Use the existing hal-det environment.

Local checks and submission previews make no Slurm calls.

```bash
python -m unittest test_actvit_matched test_lotus_depth
python 112_actvit_protocol.py preflight --data ../data-local
bash submit_actvit_matched.sh profile
bash submit_actvit_matched.sh study
bash submit_actvit_matched.sh controls
```

The optional hardware check is a separate submission on Newton from a plain login shell after updating the checkout. It validates split identities, then trains on synthetic tensors only for a few steps per distinct shape. It never starts extraction or a search. Its 20-minute limit is a cap, not a predicted runtime.

```bash
bash submit_actvit_matched.sh profile --submit
```

Newton job 1326954 on commit c2551e5 measured all 12 shapes with a peak tensor allocation of 24.11 GB. Its 21.6 GPU-hour estimate covers the original study training, validation and one selected configuration's test inference. Extra test scoring, checkpointing, extraction, CPU controls, queueing and filesystem delays are excluded. For this revision the launcher checks the exact prior profile hash, ancestry, grid and GPU step code before reusing it.

Run `python 115_actvit_lotus.py --verify` in a Stokes compute allocation to check the training environment, frozen sequences, reference split identities, local model configurations and source file stamps. Run `git pull --ff-only` on the shared study branch before submitting. Use plain login shells for the two submissions.

1. On Newton, `bash submit_actvit_matched.sh study --submit` queues four H100 extractions. They write replay.json and publish checksummed ACT inputs and matched summaries. All four must succeed before the 20 H100 searches (1,440 fits) can start.
2. On Stokes, `bash submit_actvit_matched.sh controls --submit` verifies the 24 recorded Newton job IDs and commit. Two single-core jobs wait for atomic exit records in the shared jobs directory, first for extraction and then for training. The waits each have a six-day limit. A nonzero exit blocks dependents. A job killed before recording its status can leave the corresponding wait running until timeout. Four CPU control jobs start after the extraction checks. The CPU report requires successful completion of all controls and the training check.

No laptop connection is needed after both submissions.

The 19.3 GB compact activation estimate excludes about 29 GB of matched summaries and the search checkpoints. The study.tsv and controls.tsv registries in results/actvit_matched/jobs guard against duplicate submissions. Each completed grid setting saves validation history and the incumbent states for both criteria. If a job stops, inspect the logs, registry and dependencies before replaying missing work on the same commit.

The final comparison.md and comparison.json under results/actvit_matched appear only after the complete sweep. Selected configuration, test scores, labels, split identities, code hashes and trial validation scores are stored under each setting. Do not combine the previous fixed configurations with the new tuned results.
