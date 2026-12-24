#!/bin/bash
# Unified launcher for Dec 24 wave (all-block focus, low Newton CPU-min footprint).
# Usage: bash submit_dec24_wave.sh [newton|stokes] [--dry-run|--submit]
set -euo pipefail
cd "$(dirname "$0")"
target=${1:-newton}
mode=${2:---dry-run}
[[ ( $target == newton || $target == stokes ) && ( $mode == --dry-run || $mode == --submit ) ]] ||
    { echo "usage: $0 [newton|stokes] [--dry-run|--submit]" >&2; exit 1; }

export HD_REPO="$PWD"
MODELS=(qwen-2.5-7b-instruct llama-3.1-8b falcon-h1-7b-base)
DATASETS=(truthfulqa tydiqa_gp)
REG=results/crossread_alllayer_jobs/newton.tsv

if [[ $mode == --submit ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ${CONDA_DEFAULT_ENV:-base} == base ]] || { echo "use plain login shell" >&2; exit 1; }
    [[ $(scontrol show config | awk '$1=="ClusterName"{print $3}') == "$target" ]] || { echo "run on $target" >&2; exit 1; }
    mkdir -p slurm_logs results/crossread_alllayer_jobs results/actvit_scarcity results/alllayer_cost results/cross_model_alllayers
fi

sub() {
    local out
    if [[ $mode == --dry-run ]]; then
        printf '[dry-run] sbatch %s\n' "$*" >&2
        echo "9999"
    else
        out=$(sbatch --parsable "$@")
        echo "${out%%;*}"
    fi
}

case "$target" in
    newton)
        [[ $mode == --dry-run || ! -s $REG ]] || { echo "already submitted: $REG" >&2; exit 1; }
        # 1) All-block 12-pair cross-read extraction (TQA + TyDi), 2 CPUs x 1.5h max = 36 CPU-hrs cap
        for ds in "${DATASETS[@]}"; do
            for reader in "${MODELS[@]}"; do
                for gen in "${MODELS[@]}"; do
                    [[ $reader == "$gen" ]] && continue
                    ev=hal-det
                    if [[ $reader == falcon-h1-7b-base ]]; then ev=hal-det-h1; fi
                    name="xr-${reader:0:1}${gen:0:1}-${ds:0:2}"
                    jid=$(sub --job-name="$name" --export="ALL,HD_REPO=$PWD,ENV_NAME=$ev" \
                        slurm/crossread_alllayer.slurm "$reader" "$gen" "$ds")
                    if [[ $mode == --submit ]]; then printf '%s\t%s\n' "$name" "$jid" | tee -a "$REG"; fi
                done
            done
        done
        # 2) Matched 5% & 10% 24-config ACT-ViT(s) scarcity sweep (6 cells), 2 CPUs x 3h max = 36 CPU-hrs cap
        for cell in qt qy lt ly ft fy; do
            jid=$(sub --job-name="avsc-$cell" --export="ALL,HD_REPO=$PWD" \
                slurm/actvit_scarcity.slurm "$cell")
            if [[ $mode == --submit ]]; then
                printf 'avsc-%s\t%s\n' "$cell" "$jid" | tee -a results/actvit_scarcity/jobs.tsv
            fi
        done
        ;;
    stokes)
        # 1) All-block LOTUS peak-RAM / timing profiler (TruthfulQA across all 3 architectures)
        for cell in qt lt ft; do
            jid=$(sub --job-name="alcost-$cell" --export="ALL,HD_REPO=$PWD" \
                slurm/stokes_dec24.slurm 125_alllayer_cost.py --cell "$cell")
            if [[ $mode == --submit ]]; then printf 'alcost-%s\t%s\n' "$cell" "$jid" | tee -a results/alllayer_cost/jobs.tsv; fi
        done
        # 2) Wait for the 12 Newton cross-read extractions, then fit all 12 all-block transfer directions on Stokes CPU
        wj=$(sub --job-name=xr-wait --cpus-per-task=1 --mem=1G --time=12:00:00 \
            --export="ALL,HD_REPO=$PWD" slurm/stokes_dec24.slurm wait-crossread 12)
        for ds in "${DATASETS[@]}"; do
            for src in "${MODELS[@]}"; do
                for tgt in "${MODELS[@]}"; do
                    [[ $src == "$tgt" ]] && continue
                    name="xm-${src:0:1}${tgt:0:1}-${ds:0:2}"
                    jid=$(sub --job-name="$name" --cpus-per-task=6 --mem=64G --time=02:00:00 \
                        --dependency="afterok:$wj" --kill-on-invalid-dep=yes \
                        --export="ALL,HD_REPO=$PWD" slurm/stokes_dec24.slurm \
                        66_cross_model.py --all-layers \
                        --source "$src" --target "$tgt" --dataset "$ds" \
                        --data-dir ../data \
                        --cross-dir ../data-crossread-alllayers \
                        --alllayers-dirs ../data-alllayers,../data-lotus-depth \
                        --out-dir results/cross_model_alllayers \
                        --readout RF)
                    if [[ $mode == --submit ]]; then printf '%s\t%s\n' "$name" "$jid" | tee -a results/cross_model_alllayers/jobs.tsv; fi
                done
            done
        done
        ;;
esac
