#!/bin/bash
# TruthfulQA only. Run score on Newton, check both NPZs locally with 101 --verify,
# then pass the two printed SHA-256 values to fit on Stokes. No Python at login.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
stage=${1:-}
case "$stage" in
    score) [[ $# == 1 ]] || die "usage: $0 score"; cluster=newton ;;
    fit) [[ $# == 3 ]] || die "usage: $0 fit QWEN_SCORE_SHA256 LLAMA_SCORE_SHA256"; cluster=stokes ;;
    *) die "usage: $0 score | fit QWEN_SCORE_SHA256 LLAMA_SCORE_SHA256" ;;
esac
dry=${DRY:-0}
[[ $dry == 0 || $dry == 1 ]] || die "use DRY=1 or DRY=0"
[[ -z ${SLURM_JOB_ID:-} ]] || die "submit from a login shell"
[[ ${CONDA_DEFAULT_ENV:-base} == base ]] || die "deactivate the conda environment before submitting"
cd "$(dirname "${BASH_SOURCE[0]}")"
export HD_REPO=$PWD ENV_NAME=hal-det ALLOW_DOWNLOAD=0
export TF_FORCE_GPU_ALLOW_GROWTH=true
out=results/probability_access
data=$(awk '/^output:/ {p=1;next} p && $1=="data_dir:" {gsub(/"/,"",$2); print $2; exit}' config.yaml)
[[ -n $data ]] || die "missing output.data_dir in config.yaml"
models=(qwen-2.5-7b-instruct llama-3.1-8b)
need() { [[ -s $1 ]] || die "missing or empty file $1"; }
need slurm/rebuttal_stage.slurm
need 101_answer_probabilities.py
if [[ $stage == fit ]]; then
    need 102_probability_access.py
    hashes=("$2" "$3")
fi

# Validate the entire wave before accepting the first job.
for i in 0 1; do
    m=${models[i]}
    other=${models[1-i]}
    base=$data/$m/truthfulqa
    need "${base}_sequences_v1.pt"
    need "results/provenance_v3/manifest_${m}_truthfulqa.npz"
    need "results/provenance_v3/provenance_${m}.json"
    if [[ $stage == fit ]]; then
        for file in answer_nll text_evidence phase2_features; do need "${base}_${file}.npz"; done
        for ext in json npz; do need "../data-crossread/${other}_reads_${m}/truthfulqa_window.$ext"; done
        need "results/incremental_value/iv_${m}_truthfulqa_predictions.npz"
        path="$out/score_$m.npz"
        need "$path"
        [[ ${hashes[i]} =~ ^[0-9a-f]{64}$ ]] || die "invalid digest for $m"
        printf '%s  %s\n' "${hashes[i]}" "$path" | sha256sum --check - || die "score file changed"
    fi
done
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
    if [[ $stage == score ]]; then args+=(--gres=gpu:1 --constraint=h100 --exclude=evc103,evc26); fi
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
for m in "${models[@]}"; do
    if [[ $stage == score ]]; then
        queue "pa-score-${m:0:4}" "$out/score_$m.npz" 4 01:50:00 101_answer_probabilities.py --scorer "$m"
    else
        for seed in 42 0 1 2 3; do
            queue "pa-fit-${m:0:4}-$seed" "$out/parts/${m}_$seed.npz" 12 12:00:00 \
                102_probability_access.py --writer "$m" --part "$seed" --scores "$2" "$3"
        done
    fi
done
echo "Queued $n job(s)."
