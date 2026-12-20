#!/bin/bash
# TruthfulQA matched readers. Extract on Newton, verify locally with 104,
# pass the three printed digests to fit on Stokes. DRY=1 checks files only.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
stage=${1:-}
case "$stage" in
    extract) [[ $# == 1 ]] || die "usage: $0 extract"; cluster=newton ;;
    fit) [[ $# == 4 ]] || die "usage: $0 fit BASE_Q_SHA INSTRUCT_Q_SHA INSTRUCT_L_SHA"; cluster=stokes ;;
    *) die "usage: $0 extract | fit BASE_Q_SHA INSTRUCT_Q_SHA INSTRUCT_L_SHA" ;;
esac
dry=${DRY:-0}
[[ $dry == 0 || $dry == 1 ]] || die "use DRY=1 or DRY=0"
[[ -z ${SLURM_JOB_ID:-} ]] || die "submit from a login shell"
[[ ${CONDA_DEFAULT_ENV:-base} == base ]] || die "deactivate the conda environment before submitting"
cd "$(dirname "${BASH_SOURCE[0]}")"
export HD_REPO=$PWD ENV_NAME=hal-det ALLOW_DOWNLOAD=0
export TF_FORCE_GPU_ALLOW_GROWTH=true
out=results/matched_readers
prior=results/probability_access
features=../data-crossread/matched_truthfulqa
data=$(awk '/^output:/ {p=1;next} p && $1=="data_dir:" {gsub(/"/,"",$2); print $2; exit}' config.yaml)
[[ -n $data ]] || die "missing data directory"
q=qwen-2.5-7b-instruct
l=llama-3.1-8b
need() { [[ -s $1 ]] || die "missing or empty file $1"; }
for file in slurm/rebuttal_stage.slurm 104_matched_readers.py 102_probability_access.py 101_answer_probabilities.py; do need "$file"; done
need "../data-crossread/${l}_reads_${q}/truthfulqa_window.npz"
for m in "$q" "$l"; do
    need "$data/$m/truthfulqa_sequences_v1.pt"
    need "$prior/score_$m.npz"
    need "results/provenance_v3/manifest_${m}_truthfulqa.npz"
    need "results/provenance_v3/provenance_$m.json"
    if [[ $stage == fit ]]; then
        for file in answer_nll text_evidence phase2_features; do need "$data/$m/truthfulqa_$file.npz"; done
        for seed in 42 0 1 2 3; do need "$prior/parts/${m}_$seed.npz"; done
    fi
done
tags=("base_$q" "instruct_$q" "instruct_$l")
if [[ $stage == fit ]]; then
    need 105_matched_reader_value.py
    need "../data-alllayers/$l/truthfulqa_alllayers.npz"
    need "../data-crossread/${q}_reads_${l}/truthfulqa_window.npz"
    hashes=("$2" "$3" "$4")
    for i in 0 1 2; do
        name=${tags[i]}
        need "$features/$name.npz"
        need "$out/$name.npz"
        [[ ${hashes[i]} =~ ^[a-f0-9]{64}$ ]] || die "invalid receipt digest"
        printf '%s  %s\n' "${hashes[i]}" "$out/$name.npz" | sha256sum --check -
    done
else
    for name in "${tags[@]}"; do
        [[ -e $out/$name.npz ]] && need "$features/$name.npz"
        if [[ -e $features/$name.npz ]]; then need "$out/$name.npz"; fi
    done
    if [[ -e $out/instruct_$q.npz || -e $out/instruct_$l.npz ]]; then
        need "$out/instruct_$q.npz"
        need "$out/instruct_$l.npz"
    fi
fi
if [[ $dry == 0 ]]; then
    actual=$(scontrol show config | awk '$1=="ClusterName" {print $3}')
    [[ $actual == "$cluster" ]] || die "run $stage on $cluster"
    mkdir -p slurm_logs "$out/parts"
fi
n=0
queue() {
    local name=$1 target=$2 cpus=$3 time=$4 active jid
    shift 4
    if [[ -e $target ]]; then
        need "$target"
        echo "$name already on disk"
        return
    fi
    local args=(--parsable --account=sibrahim -p normal --mem=64G --cpus-per-task="$cpus"
                --time="$time" --job-name="$name" --export=ALL)
    # evc26 reported no GPU in a one-H100 allocation on Dec 20.
    if [[ $stage == extract ]]; then args+=(--gres=gpu:1 --constraint=h100 --exclude=evc103,evc26); fi
    args+=(slurm/rebuttal_stage.slurm "$@")
    if [[ $dry == 1 ]]; then
        printf 'sbatch %s\n' "${args[*]}"
        return
    fi
    active=$(squeue -h -u "$USER" -n "$name" -o %i)
    if [[ -n $active ]]; then echo "$name already queued as $active"; return; fi
    jid=$(sbatch "${args[@]}")
    echo "$name -> $jid"
    n=$((n+1))
}
if [[ $stage == extract ]]; then
    queue mr-base "$out/base_$q.npz" 4 00:45:00 104_matched_readers.py --role base
    queue mr-instruct "$out/instruct_$l.npz" 4 01:15:00 104_matched_readers.py --role instruct
else
    for m in "$l" "$q"; do
        for seed in 42 0 1 2 3; do
            queue "mr-fit-${m:0:4}-$seed" "$out/parts/${m}_$seed.npz" 12 03:30:00 \
                105_matched_reader_value.py --writer "$m" --part "$seed" --receipts "$2" "$3" "$4"
        done
    done
fi
echo "Queued $n job(s)."
