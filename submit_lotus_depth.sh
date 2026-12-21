#!/bin/bash
# Run extract on Newton and fit on Stokes. Both use the shared project checkout.
set -euo pipefail
cd "$(dirname "$0")"
die() { echo "$*" >&2; exit 1; }
stage=${1:-}
case "$stage" in
    extract) cluster=newton ;;
    fit) cluster=stokes ;;
    *) die "usage: $0 extract | fit" ;;
esac
dry=${DRY:-0}
[[ $dry == 0 || $dry == 1 ]] || die "bad DRY"
export HD_REPO=$PWD LD_COMMIT=$(git rev-parse HEAD) ENV_NAME=hal-det ALLOW_DOWNLOAD=0
dir=results/lotus_depth/jobs
if [[ $dry == 0 ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ${CONDA_DEFAULT_ENV:-base} == base ]] || die "use a plain login shell"
    [[ $(scontrol show config | awk '$1=="ClusterName"{print $3}') == "$cluster" ]] || die "run on $cluster"
    git diff --quiet HEAD -- '*.py' config.yaml 'slurm/*.slurm' submit_lotus_depth.sh || die "uncommitted code"
    mkdir -p "$dir" slurm_logs
    exec 9>"$dir/lock"
    flock -n 9 || die "another submission in progress"
    active=$(squeue -h -u "$USER" -o %j)
fi
registry="$dir/$stage.tsv"
job=""
fake=1000
lookup() {
    if [[ -s $1 ]]; then awk -v n="$2" '$1==n{print $2}' "$1"; fi
}
queue() {
    local name=$1 cpus=$2 mem=$3 tm=$4 dep=$5
    shift 5
    local opts=(--parsable --account=sibrahim -p normal --mem="$mem" --cpus-per-task="$cpus"
                --time="$tm" --job-name="$name" --export=ALL)
    if [[ $stage == extract ]]; then opts+=(--gres=gpu:1 --constraint=h100 --exclude=evc103,evc26); fi
    if [[ -n $dep ]]; then opts+=(--dependency="$dep" --kill-on-invalid-dep=yes); fi
    opts+=(slurm/lotus_depth.slurm "$@")
    if [[ $dry == 1 ]]; then
        fake=$((fake+1)); job=$fake; printf 'sbatch %s\n' "${opts[*]}"; return
    fi
    [[ -s $1 ]] || die "missing $1"
    job=$(lookup "$registry" "$name")
    if [[ -n $job ]]; then
        [[ $job =~ ^[0-9]+$ ]] || die "ambiguous job $name"
        echo "already queued $name $job"; return
    fi
    if grep -Fxq "$name" <<< "$active"; then die "unrecorded active $name"; fi
    job=$(sbatch "${opts[@]}")
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || die "unexpected job id"
    printf '%s\t%s\t%s\n' "$name" "$job" "$LD_COMMIT" | tee -a "$registry"
}
if [[ $stage == extract ]]; then
    export ENV_NAME=hal-det-h1
    for c in fy ft; do
        queue "ld-x-$c" 6 72G 02:30:00 "" 109_lotus_depth_inputs.py extract "$c"
    done
    exit 0
fi
[[ -s 110_lotus_depth_fit.py && -s 111_lotus_depth_report.py ]] || die "missing fit or report"
deps=""
for c in qy ly qt lt fy ft; do
    before=""
    if [[ $c == f* ]]; then
        upstream=$(lookup "$dir/extract.tsv" "ld-x-$c")
        if [[ $dry == 1 && -z $upstream ]]; then upstream=9000; fi
        [[ $upstream =~ ^[0-9]+$ ]] || die "missing Newton job $c"
        queue "ld-w-$c" 1 6G 2-00:00:00 "" 109_lotus_depth_inputs.py wait "$c" --job "$upstream"
        before="afterok:$job"
    fi
    mem=96G; tm=06:00:00
    if [[ $c == ?y ]]; then mem=64G; tm=04:00:00; fi
    for seed in 42 0 1 2 3; do
        queue "ld-$c-$seed" 12 "$mem" "$tm" "$before" 110_lotus_depth_fit.py "$c" "$seed"
        if [[ $seed == 42 ]]; then before="afterok:$job"; fi
        deps="$deps:$job"
    done
done
queue ld-report 2 12G 02:00:00 "afterany$deps" 111_lotus_depth_report.py
