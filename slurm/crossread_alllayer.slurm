#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=sibrahim
#SBATCH -p normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=evc103,evc26
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
# Low-CPU-minute Newton runner for all-layer cross-read extraction (65_extract_cross_read.py).
set -euo pipefail
READER="$1"
GEN="$2"
DS="$3"
ENV_NAME="${ENV_NAME:-hal-det}"
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA || true
module load anaconda/anaconda-2024.10 cuda/cuda-12.6.0
conda activate "$ENV_NAME"
if [ -s "$CONDA_PREFIX/.h1_modules" ]; then
    module load $(cat "$CONDA_PREFIX/.h1_modules") || exit 1
fi
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "${HD_REPO:-$PWD}"
JOBS=results/crossread_alllayer_jobs
mkdir -p "$JOBS" ../data-crossread-alllayers
STATUS="$JOBS/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.status"
trap 'rc=$?; echo "$rc" > "$STATUS.tmp" && mv "$STATUS.tmp" "$STATUS"; exit "$rc"' EXIT
echo "$(date +%F_%H-%M-%S) host=$(hostname) env=$ENV_NAME reader=$READER gen=$GEN ds=$DS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python 65_extract_cross_read.py \
    --all-layers \
    --reader "$READER" \
    --generator "$GEN" \
    --dataset "$DS" \
    --data-dir ../data \
    --out-dir ../data-crossread-alllayers \
    --alllayers-dirs ../data-alllayers,../data-lotus-depth
echo "$(date +%F_%H-%M-%S) done"
