#!/bin/bash
# No arguments prints the synthetic profile plan. A study is a separate invocation.
set -euo pipefail
cd "$(dirname "$0")"
die() { echo "$*" >&2; exit 1; }
stage=${1:-profile}
mode=${2:---dry-run}
[[ $# -le 2 && ( $stage == profile || $stage == study ) &&
   ( $mode == --dry-run || $mode == --submit ) ]] ||
    die "usage: bash submit_actvit_matched.sh [profile|study] [--dry-run|--submit]"
export HD_REPO="$PWD" AV_COMMIT=$(git rev-parse HEAD)
out=results/actvit_matched
reg=$out/jobs/$stage.tsv
if [[ $mode == --submit ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ${CONDA_DEFAULT_ENV:-base} == base ]] || die "use a plain login shell"
    [[ $(scontrol show config | awk '$1=="ClusterName"{print $3}') == newton ]] || die "run on Newton"
    git ls-files --error-unmatch 112_actvit_protocol.py 113_actvit_search.py 114_actvit_report.py \
        slurm/actvit_matched.slurm submit_actvit_matched.sh >/dev/null
    git diff --quiet HEAD -- '*.py' config.yaml slurm/'*.slurm' docs/wave3/reader_grid_inputs.sha256 \
        submit_actvit_matched.sh || die "uncommitted job code"
    mkdir -p "$out/jobs" slurm_logs
    exec 9>"$out/jobs/.lock"
    flock -n 9 || die "another submission is active"
    [[ ! -s $reg ]] || die "job IDs already recorded at $reg. Check those before retrying."
    if [[ $stage == study ]]; then
        [[ -s "$out/profile.json" && -s "$out/jobs/profile.tsv" ]] || die "profile has not finished"
        [[ $(cut -f3 "$out/jobs/profile.tsv") == "$AV_COMMIT" ]] || die "profile commit changed"
    else
        [[ ! -e $out/profile.json ]] || die "profile already exists"
    fi
fi

job=""
next=1000
queue() {
    local name=$1 gpu=$2 mem=$3 clock=$4 dep=$5
    shift 5
    local args=(--parsable --account=sibrahim -p normal --cpus-per-task=6 --mem="$mem"
                --time="$clock" --job-name="$name" --export=ALL)
    if [[ $gpu == 1 ]]; then args+=(--gres=gpu:1 --constraint=h100 --exclude=evc103,evc26); fi
    if [[ -n $dep ]]; then args+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes); fi
    args+=(slurm/actvit_matched.slurm "$@")
    if [[ $mode == --dry-run ]]; then
        next=$((next+1))
        job=$next
        printf 'sbatch %s\n' "${args[*]}"
        return
    fi
    job=$(sbatch "${args[@]}") || die "submission failed, see $reg for queued jobs"
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || die "unexpected Slurm response"
    printf '%s\t%s\t%s\n' "$name" "$job" "$AV_COMMIT" | tee -a "$reg"
}

if [[ $stage == profile ]]; then
    queue av-profile 1 48G 00:20:00 "" 113_actvit_search.py profile
    exit 0
fi
final=()
for cell in qt qy lt ly; do
    queue "av-ex-$cell" 1 96G 02:00:00 "" 112_actvit_protocol.py extract --cell "$cell"
    extract=$job
    for seed in 42 0 1 2 3; do
        queue "av-$cell-$seed" 1 64G 3-00:00:00 "$extract" 113_actvit_search.py fit --cell "$cell" --seed "$seed"
        final+=("$job")
    done
done
deps=$(IFS=:; echo "${final[*]}")
queue av-report 0 24G 00:45:00 "$deps" 114_actvit_report.py
