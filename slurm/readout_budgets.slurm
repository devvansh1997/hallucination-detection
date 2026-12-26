#!/bin/bash
#SBATCH --account=sibrahim
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -u
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA PYTHONPATH PYTHONHOME || true
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_FORCE_GPU_ALLOW_GROWTH=true HF_METRICS_CACHE="/tmp/rouge_cache_${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$SLURM_SUBMIT_DIR" || exit 1
head_sha=$(git rev-parse HEAD) || exit 1
[ "$head_sha" = "$2" ] && git diff --quiet HEAD -- || { echo "Checkout changed" >&2; exit 1; }
env_path="$HOME/.conda/envs/hal-det"
if [ -x "$env_path/bin/python" ]; then
    export PATH="$env_path/bin:$PATH"
    py="$env_path/bin/python"
else
    module load anaconda/anaconda-2024.10 || exit 1
    conda activate hal-det || exit 1
    py="$(command -v python)" || exit 1
fi
echo "$(date -Is) mode=$1 job=$SLURM_JOB_ID host=$(hostname) git=$head_sha python=$py"
case "$1" in
    pilot) "$py" -u 130_readout_budgets.py --task 0 || exit 1 ;;
    fit) "$py" -u 130_readout_budgets.py --task "$SLURM_ARRAY_TASK_ID" || exit 1 ;;
    report)
        "$py" -u 131_readout_report.py || exit 1
        (cd ../results_dec26_readout && sha256sum --check --quiet SHA256SUMS) || exit 1
        ;;
    *) exit 2 ;;
esac
echo "$(date -Is) DONE"
