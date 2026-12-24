#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=sibrahim
#SBATCH -p normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=evc103,evc26
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
# Low-CPU-minute Newton runner for matched 5%/10% 24-config ACT-ViT(s) scarcity sweep.
set -euo pipefail
CELL="$1"
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA || true
module load anaconda/anaconda-2024.10 cuda/cuda-12.6.0
conda activate hal-det
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
cd "${HD_REPO:-$PWD}"
echo "$(date +%F_%H-%M-%S) host=$(hostname) cell=$CELL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python 124_actvit_scarcity.py fit --cell "$CELL" --fracs 0.05,0.10
echo "$(date +%F_%H-%M-%S) done"
