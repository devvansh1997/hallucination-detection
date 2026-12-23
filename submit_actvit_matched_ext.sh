#!/bin/bash
# Batched launcher for matched ACT-ViT(s) extensions (ft/fy, qn/ln/fn) + missing Table 1 label-free rows.
set -euo pipefail
cd "$(dirname "$0")"
die() { echo "$*" >&2; exit 1; }
stage=${1:-batch1-gpu}
mode=${2:---dry-run}
[[ $# -le 2 && ( $stage == batch1-gpu || $stage == batch1-cpu || $stage == batch2-gpu || $stage == batch2-cpu || $stage == table1-lf ) &&
   ( $mode == --dry-run || $mode == --submit ) ]] ||
    die "usage: bash submit_actvit_matched_ext.sh [batch1-gpu|batch1-cpu|batch2-gpu|batch2-cpu|table1-lf] [--dry-run|--submit]"

export HD_REPO="$PWD"
export HD_DATA="${HD_DATA:-$PWD/../data}"
export AV_COMMIT=$(git rev-parse HEAD)
out=results/actvit_matched
reg=$out/jobs/$stage.tsv

if [[ $mode == --submit ]]; then
    [[ -z ${SLURM_JOB_ID:-} && ${CONDA_DEFAULT_ENV:-base} == base ]] || die "use a plain login shell"
    cluster=newton
    if [[ $stage == *-cpu ]]; then cluster=stokes; fi
    [[ $(scontrol show config | awk '$1=="ClusterName"{print $3}') == "$cluster" ]] || die "run on $cluster"
    git ls-files --error-unmatch 109_lotus_depth_inputs.py 112_actvit_protocol.py 113_actvit_search.py \
        114_actvit_report.py 115_actvit_lotus.py slurm/actvit_matched_ext.slurm \
        slurm/method_stage_ext.slurm submit_actvit_matched_ext.sh >/dev/null
    git diff --quiet HEAD -- '*.py' config.yaml slurm/'*.slurm' docs/wave3/reader_grid_inputs.sha256 \
        submit_actvit_matched_ext.sh || die "uncommitted job code"
    mkdir -p "$out/jobs" slurm_logs results/methods
    exec 9>"$out/jobs/.lock"
    flock -n 9 || die "another submission is active"
    [[ ! -s $reg ]] || die "job IDs already recorded at $reg. Check those before retrying."
fi

job=""
next=3000
queue() {
    local script=$1 env_name=$2 name=$3 gpu=$4 mem=$5 clock=$6 dep=$7
    shift 7
    local cpus=6
    if [[ $name == av-wait-* ]]; then cpus=1; fi
    local args=(--parsable --account=sibrahim -p normal --cpus-per-task="$cpus" --mem="$mem"
                --time="$clock" --job-name="$name" --export="ALL,ENV_NAME=$env_name")
    if [[ $gpu == 1 ]]; then args+=(--gres=gpu:1 --constraint=h100 --exclude=evc103,evc26); fi
    if [[ -n $dep ]]; then args+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes); fi
    args+=("$script" "$@")
    if [[ $mode == --dry-run ]]; then
        next=$((next+1))
        job=$next
        printf 'sbatch %s\n' "${args[*]}"
        return
    fi
    job=$(sbatch "${args[@]}") || die "submission failed, see $reg"
    job=${job%%;*}
    [[ $job =~ ^[0-9]+$ ]] || die "unexpected Slurm response"
    printf '%s\t%s\t%s\n' "$name" "$job" "$AV_COMMIT" | tee -a "$reg"
}

case "$stage" in
    batch1-gpu)
        ex=()
        for cell in ft fy; do
            queue slurm/actvit_matched_ext.slurm hal-det-h1 "av-ex-$cell" 1 80G 04:00:00 "" 112_actvit_protocol.py extract --cell "$cell"
            ex+=("$job")
        done
        ready=$(IFS=:; echo "${ex[*]}")
        for cell in ft fy; do
            for seed in 42 0 1 2 3; do
                queue slurm/actvit_matched_ext.slurm hal-det "av-$cell-$seed" 1 64G 08:00:00 "$ready" 113_actvit_search.py fit --cell "$cell" --seed "$seed"
            done
        done
        ;;
    batch1-cpu)
        queue slurm/actvit_matched_ext.slurm hal-det av-wait-b1-ex 0 1G 6-00:00:00 "" wait-newton batch1-gpu '^av-ex-f[ty]$' 2
        ready=$job
        queue slurm/actvit_matched_ext.slurm hal-det av-wait-b1-fit 0 1G 6-00:00:00 "$ready" wait-newton batch1-gpu '^av-f[ty]-(42|0|1|2|3)$' 10
        final=("$job")
        for cell in ft fy; do
            queue slurm/actvit_matched_ext.slurm hal-det "av-lotus-$cell" 0 96G 12:00:00 "$ready" 115_actvit_lotus.py --cell "$cell"
            final+=("$job")
        done
        deps=$(IFS=:; echo "${final[*]}")
        queue slurm/actvit_matched_ext.slurm hal-det av-report-b1 0 24G 00:45:00 "$deps" 114_actvit_report.py --cells ft fy --tag batch1_falcon
        ;;
    batch2-gpu)
        ex=()
        for cell in qn ln fn; do
            ev=hal-det
            if [[ $cell == fn ]]; then ev=hal-det-h1; fi
            queue slurm/actvit_matched_ext.slurm "$ev" "av-ex-$cell" 1 120G 06:00:00 "" 112_actvit_protocol.py extract --cell "$cell"
            ex+=("$job")
        done
        ready=$(IFS=:; echo "${ex[*]}")
        for cell in qn ln fn; do
            clk=12:00:00
            if [[ $cell == qn ]]; then clk=06:00:00; fi
            for seed in 42 0 1 2 3; do
                queue slurm/actvit_matched_ext.slurm hal-det "av-$cell-$seed" 1 96G "$clk" "$ready" 113_actvit_search.py fit --cell "$cell" --seed "$seed"
            done
        done
        ;;
    batch2-cpu)
        queue slurm/actvit_matched_ext.slurm hal-det av-wait-b2-ex 0 1G 6-00:00:00 "" wait-newton batch2-gpu '^av-ex-[qlf]n$' 3
        ready=$job
        queue slurm/actvit_matched_ext.slurm hal-det av-wait-b2-fit 0 1G 6-00:00:00 "$ready" wait-newton batch2-gpu '^av-[qlf]n-(42|0|1|2|3)$' 15
        final=("$job")
        for cell in qn ln fn; do
            queue slurm/actvit_matched_ext.slurm hal-det "av-lotus-$cell" 0 140G 18:00:00 "$ready" 115_actvit_lotus.py --cell "$cell"
            final+=("$job")
        done
        deps=$(IFS=:; echo "${final[*]}")
        queue slurm/actvit_matched_ext.slurm hal-det av-report-b2 0 32G 01:00:00 "$deps" 114_actvit_report.py --cells qn ln fn --tag batch2_nq
        ;;
    table1-lf)
        # Missing label-free Table 1 rows (Qwen/LLaMA TQA+TyDi already exist from Dec 4).
        for me in perplexity ln_entropy lexical_similarity eigenscore; do
            for ds in truthfulqa tydiqa_gp nq_open; do
                models="falcon-h1-7b-base"
                if [[ $ds == nq_open ]]; then models="qwen-2.5-7b-instruct llama-3.1-8b falcon-h1-7b-base"; fi
                clk=01:00:00
                if [[ $ds == nq_open ]]; then clk=03:00:00; fi
                for mo in $models; do
                    ev=hal-det
                    if [[ $mo == falcon-h1-7b-base ]]; then ev=hal-det-h1; fi
                    queue slurm/method_stage_ext.slurm "$ev" "t1-${me:0:4}-${mo:0:1}-${ds:0:2}" 1 80G "$clk" "" "$me" "$mo" "$ds"
                done
            done
        done
        ;;
esac
