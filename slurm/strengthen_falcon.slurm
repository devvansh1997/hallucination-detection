#!/bin/bash
#SBATCH --account=sibrahim
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=evc103,evc26
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -u
cd "$SLURM_SUBMIT_DIR" || exit 1
[ "$(git rev-parse HEAD)" = "$2" ] && git diff --quiet HEAD -- || exit 1
export HD_REPO="$PWD" ENV_NAME=hal-det-h1 ALLOW_DOWNLOAD=0
export TF_FORCE_GPU_ALLOW_GROWTH=true HF_METRICS_CACHE="/tmp/rouge_cache_${SLURM_JOB_ID}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONHOME PYTHONPATH || true
bash slurm/rebuttal_stage.slurm 132_falcon_evidence.py "$1" || exit 1
