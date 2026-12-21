#!/bin/bash
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -u
for _v in $(compgen -v | grep '^CONDA' || true); do unset "$_v"; done
unset _CE_M _CE_CONDA || true
cd "$HD_REPO" || exit 1
status="results/lotus_depth/jobs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.status"
finish() {
    code=$?
    printf '%s\n' "$code" > "$status.tmp" && mv "$status.tmp" "$status" || exit 1
    exit "$code"
}
trap finish EXIT
export TF_FORCE_GPU_ALLOW_GROWTH=true HF_METRICS_CACHE=/tmp/rouge_cache_$SLURM_JOB_ID
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" LOKY_MAX_CPU_COUNT="$SLURM_CPUS_PER_TASK"
# Allow new phases to land while an earlier stage is queued. Pin its actual inputs.
git diff --quiet "$LD_COMMIT" -- "$1" 109_lotus_depth_inputs.py 57_extract_all_layers.py \
    config.yaml docs/wave3/reader_grid_inputs.sha256 slurm/{lotus_depth,rebuttal_stage}.slurm || exit 1
if [[ $1 != 109_lotus_depth_inputs.py ]]; then
    git diff --quiet "$LD_COMMIT" -- '*.py' || exit 1
fi
bash slurm/rebuttal_stage.slurm "$@" || exit 1
