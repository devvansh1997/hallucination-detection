#!/bin/bash
#SBATCH --account=sibrahim
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --error=slurm_logs/%x_%A_%a.err

set -u
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA PYTHONPATH PYTHONHOME || true
cd "$SLURM_SUBMIT_DIR" || exit 1
[ "$(git rev-parse HEAD)" = "$2" ] && git diff --quiet HEAD -- || exit 1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TF_FORCE_GPU_ALLOW_GROWTH=true HF_METRICS_CACHE="/tmp/rouge_cache_${SLURM_JOB_ID}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
env_path="$HOME/.conda/envs/hal-det"
if [ -x "$env_path/bin/python" ]; then
    export PATH="$env_path/bin:$PATH"
    py="$env_path/bin/python"
else
    module load anaconda/anaconda-2024.10 || exit 1
    conda activate hal-det || exit 1
    py="$(command -v python)" || exit 1
fi
task=${SLURM_ARRAY_TASK_ID:-0}
echo "$(date -Is) job=$SLURM_JOB_ID stage=$1 task=$task host=$(hostname) commit=$2"
case "$1" in
    wait)
        root=../results_dec26_strengthen
        id=$(awk -v cell="$3" '$1==cell{print $2}' "$root/newton.tsv") || exit 1
        [[ "$id" =~ ^[0-9]+$ ]] || exit 1
        echo "Waiting for the atomic Falcon feature file from Newton job $id"
        while [[ ! -s "$root/falcon/$3.npz" ]]; do
            err="../dec26-falcon/slurm_logs/sf_${3}_${id}.err"
            if [[ -s "$err" ]] && grep -qE '^Traceback|^slurmstepd: error:|^ValueError:|^RuntimeError:' "$err"; then
                tail -20 "$err" >&2
                exit 1
            fi
            sleep 60 || exit 1
        done
        ;;
    fusion) "$py" -u 133_strengthen_fusion.py "$task" || exit 1 ;;
    matched|original) "$py" -u 134_strengthen_refits.py "$1" "$task" || exit 1 ;;
    transfer) "$py" -u 135_strengthen_transfer.py "$task" || exit 1 ;;
    report) "$py" -u 136_strengthen_report.py "$3" || exit 1 ;;
    *) exit 2 ;;
esac
echo "$(date -Is) DONE"
