#!/bin/bash
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -u
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA || true
cd "$HD_REPO" || exit 1
git diff --quiet "$AV_COMMIT" -- '*.py' config.yaml docs/wave3/reader_grid_inputs.sha256 \
    slurm/{actvit_matched,rebuttal_stage}.slurm submit_actvit_matched.sh || exit 1
export TF_FORCE_GPU_ALLOW_GROWTH=true HF_METRICS_CACHE=/tmp/rouge_cache_"$SLURM_JOB_ID"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0 ENV_NAME=hal-det
bash slurm/rebuttal_stage.slurm "$@" || exit 1
