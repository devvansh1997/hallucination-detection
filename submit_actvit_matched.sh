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
    git ls-files --error-unmatch 112_actvit_protocol.py 113_actvit_search.py 114_actvit_report.py 115_actvit_lotus.py \
        slurm/actvit_matched.slurm submit_actvit_matched.sh >/dev/null
    git diff --quiet HEAD -- '*.py' config.yaml slurm/'*.slurm' docs/wave3/reader_grid_inputs.sha256 \
        submit_actvit_matched.sh || die "uncommitted job code"
    mkdir -p "$out/jobs" slurm_logs
    exec 9>"$out/jobs/.lock"
    flock -n 9 || die "another submission is active"
    [[ ! -s $reg ]] || die "job IDs already recorded at $reg. Check those before retrying."
    if [[ $stage == study ]]; then
        [[ -s "$out/profile.json" && -s "$out/jobs/profile.tsv" ]] || die "profile has not finished"
        measured=$(cut -f3 "$out/jobs/profile.tsv")
        if [[ $measured != "$AV_COMMIT" ]]; then
            # Reuse only the reviewed Newton run with identical grid, shapes and training kernels.
            [[ $measured == c2551e56cdb06edf5a4819a06b6dfcfdfb938512 ]] &&
                git merge-base --is-ancestor "$measured" "$AV_COMMIT" || die "unknown profile revision"
            digest=e14037b6baffcdf7a6e7f6c5c1d0f667e75230895eeef462332432de4196e8d4
            printf '%s  %s\n' "$digest" "$out/profile.json" | sha256sum --check --status ||
                die "profile checksum mismatch"
            cmp <(git show "$measured:112_actvit_protocol.py" | sed '/^def signature/,$d') \
                <(sed '/^def signature/,$d' 112_actvit_protocol.py) || die "measured recipe changed"
            cmp <(git show "$measured:113_actvit_search.py" | sed '/^def train_seed/,$d') \
                <(sed '/^CRITERIA = /,$d' 113_actvit_search.py) || die "measured GPU work changed"
        fi
        for cell in qt qy lt ly; do
            [[ ! -e "$out/$cell/states.npy" && ! -e "$out/$cell/matched.npz" ]] ||
                die "$cell already has extraction products"
        done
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
extractions=()
for cell in qy ly qt lt; do
    queue "av-ex-$cell" 1 96G 04:00:00 "" 112_actvit_protocol.py extract --cell "$cell"
    extractions+=("$job")
done
# Require the incremental checks and complete feature sets from both generators on both tasks.
ready=$(IFS=:; echo "${extractions[*]}")
for cell in qy ly qt lt; do
    queue "av-lotus-$cell" 0 96G 12:00:00 "$ready" 115_actvit_lotus.py --cell "$cell"
    final+=("$job")
    for seed in 42 0 1 2 3; do
        queue "av-$cell-$seed" 1 64G 08:00:00 "$ready" 113_actvit_search.py fit --cell "$cell" --seed "$seed"
        final+=("$job")
    done
done
deps=$(IFS=:; echo "${final[*]}")
queue av-report 0 24G 00:45:00 "$deps" 114_actvit_report.py
