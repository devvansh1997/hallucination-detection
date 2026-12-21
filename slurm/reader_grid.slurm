#!/bin/bash
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
# The two schedulers share Lustre. Only publish success after the entire Python stage exits cleanly.
set -u
cd "${HD_REPO:?}" || exit 1
export PYTHONUNBUFFERED=1 HF_METRICS_CACHE=/tmp/rouge_cache_$SLURM_JOB_ID
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
status="results/reader_grid/jobs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.status"
finish() {
    result=$?
    printf '%s\n' "$result" > "$status.tmp" && mv "$status.tmp" "$status" || exit 1
    exit "$result"
}
trap finish EXIT
git diff --quiet HEAD -- '*.py' config.yaml slurm/reader_grid.slurm slurm/rebuttal_stage.slurm || exit 1
bash slurm/rebuttal_stage.slurm "$@" || exit 1
