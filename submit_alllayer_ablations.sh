#!/bin/bash
# Polite 2-lane per-cell launcher on Stokes (max ~12-15 concurrent jobs, zero deadlocks).
# Usage: bash submit_alllayer_ablations.sh [--dry-run|--submit]
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:---dry-run}
[[ $mode == --dry-run || $mode == --submit ]] || { echo "usage: $0 [--dry-run|--submit]" >&2; exit 1; }

export HD_REPO="$PWD"
reg=results/alllayer_ablations/jobs.tsv
if [[ $mode == --submit ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ${CONDA_DEFAULT_ENV:-base} == base ]] || { echo "use plain login shell" >&2; exit 1; }
    [[ $(scontrol show config | awk '$1=="ClusterName"{print $3}') == stokes ]] || { echo "run on stokes" >&2; exit 1; }
    [[ ! -s $reg ]] || { echo "jobs already submitted at $reg" >&2; exit 1; }
    mkdir -p slurm_logs results/alllayer_ablations
fi

job=""
next=9000
all_jobs=()
q() {
    local name=$1 cpus=$2 mem=$3 clk=$4 dep=$5
    shift 5
    local args=(--parsable --account=sibrahim -p normal --cpus-per-task="$cpus" --mem="$mem"
                --time="$clk" --job-name="$name")
    if [[ -n $dep ]]; then args+=(--dependency="afterany:$dep"); fi
    args+=(slurm/alllayer_ablation.slurm "$@")
    if [[ $mode == --dry-run ]]; then
        next=$((next+1)); job=$next
        printf 'sbatch %s\n' "${args[*]}"
    else
        job=$(sbatch "${args[@]}")
        job=${job%%;*}
        printf '%s\t%s\n' "$name" "$job" | tee -a "$reg"
    fi
    all_jobs+=("$job")
}

# Instant exact parameter / MAC counts
q "al-params" 2 16G 00:15:00 "" params

# 6 core cells (TQA + TyDi across Qwen, LLaMA, Falcon) in 2 chained lanes per cell
for cell in qt qy lt ly ft fy; do
    q "al-scar-$cell" 6 64G 04:00:00 "" scarcity --cell "$cell"
    dep_a=$job
    q "al-strm-$cell" 6 64G 06:00:00 "$dep_a" streams --cell "$cell"

    q "al-res-$cell"  6 64G 04:00:00 "" residual --cell "$cell"
    dep_b=$job
    q "al-leak-$cell" 6 64G 04:00:00 "$dep_b" leakage --cell "$cell"
done

# 3 NQ-Open cells: split leakage only (140G matches av-lotus-{qn,ln,fn})
for cell in qn ln fn; do
    q "al-leak-$cell" 6 140G 10:00:00 "" leakage --cell "$cell"
done

deps=$(IFS=:; echo "${all_jobs[*]}")
q "al-summary" 2 8G 00:15:00 "$deps" summarize
