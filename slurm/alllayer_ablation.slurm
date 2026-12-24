#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=sibrahim
#SBATCH -p normal
#SBATCH --cpus-per-task=6
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
# Pure CPU runner on Stokes for all-block LOTUS ablations (zero GPU, zero Newton CPU-mins).
set -euo pipefail
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA || true
module load anaconda/anaconda-2024.10
conda activate hal-det
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export LOKY_MAX_CPU_COUNT="${SLURM_CPUS_PER_TASK:-6}"
export HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0 WANDB_MODE=disabled
cd "${HD_REPO:-$PWD}"
echo "$(date +%F_%H-%M-%S) host=$(hostname) HEAD=$(git rev-parse --short HEAD) cmd=$*"
python 123_alllayer_ablations.py "$@"
echo "$(date +%F_%H-%M-%S) done $*"
