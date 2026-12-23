#!/bin/bash
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
set -u
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA || true
cd "$HD_REPO" || exit 1
jobs=results/actvit_matched/jobs
mkdir -p "$jobs" || exit 1
status="$jobs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.status"
record_exit() {
    code=$?
    printf '%s\t%s\n' "$code" "$AV_COMMIT" > "$status.tmp" && mv "$status.tmp" "$status" || exit 1
    exit "$code"
}
trap record_exit EXIT
git diff --quiet "$AV_COMMIT" -- '*.py' config.yaml docs/wave3/reader_grid_inputs.sha256 \
    slurm/{actvit_matched_ext,rebuttal_stage}.slurm submit_actvit_matched_ext.sh || exit 1
if [[ $1 == wait-newton ]]; then
    reg="$jobs/$2.tsv"
    pattern="$3"
    expected="$4"
    [[ -f $reg ]] || { echo "missing registry $reg" >&2; exit 1; }
    files=()
    while read -r name id commit; do
        [[ $commit == "$AV_COMMIT" && $id =~ ^[0-9]+$ ]] || exit 1
        if [[ $name =~ $pattern ]]; then files+=("$jobs/${name}_${id}.status"); fi
    done < "$reg"
    [[ ${#files[@]} == "$expected" ]] || { echo "expected $expected jobs, got ${#files[@]}" >&2; exit 1; }
    previous=-1
    while true; do
        completed=0
        for marker in "${files[@]}"; do
            [[ -f $marker ]] || continue
            read -r code commit < "$marker" || exit 1
            if [[ $commit != "$AV_COMMIT" || $code != 0 ]]; then
                echo "Failed or stale Newton completion at $marker" >&2
                exit 1
            fi
            completed=$((completed + 1))
        done
        if [[ $completed != "$previous" ]]; then echo "$(date) $2/$pattern $completed/$expected"; fi
        if [[ $completed == "$expected" ]]; then exit 0; fi
        previous=$completed
        sleep 60 || exit 1
    done
fi
export TF_FORCE_GPU_ALLOW_GROWTH=true HF_METRICS_CACHE=/tmp/rouge_cache_"$SLURM_JOB_ID"
export LOKY_MAX_CPU_COUNT="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0 ENV_NAME="${ENV_NAME:-hal-det}"
bash slurm/rebuttal_stage.slurm "$@" || exit 1
