#!/bin/bash
# Submit only from the corresponding login shell. All Stokes fits start on user hold.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
stage=${1:-}
retry=${2:-}
case "$stage" in
    extract) cluster=newton ;;
    fit|control) cluster=stokes ;;
    *) die "usage: $0 extract | fit | control [failed_job_id]" ;;
esac
[[ $# -le 2 && ( -z $retry || ( $stage != fit && $retry =~ ^[0-9]+$ ) ) ]] || die "invalid retry"
dry=${DRY:-0}
[[ $dry == 0 || $dry == 1 ]] || die "invalid DRY"
[[ -z ${SLURM_JOB_ID:-} && ${CONDA_DEFAULT_ENV:-base} == base ]] || die "submit from a plain login shell"
cd "$(dirname "${BASH_SOURCE[0]}")"
export HD_REPO=$PWD ENV_NAME=hal-det ALLOW_DOWNLOAD=0 TF_FORCE_GPU_ALLOW_GROWTH=true
out=results/reader_grid/jobs
data=$(awk '/^output:/ {p=1;next} p && $1=="data_dir:" {gsub(/"/,"",$2); print $2; exit}' config.yaml)
[[ -n $data ]] || die "missing data path"
q=qwen-2.5-7b-instruct
l=llama-3.1-8b
i=llama-3.1-8b-instruct
f=falcon-h1-7b-base
need() { [[ -s $1 ]] || die "missing or empty $1"; }
for file in 106_reader_grid.py docs/wave3/reader_grid_inputs.sha256 slurm/{reader_grid,rebuttal_stage}.slurm; do need "$file"; done
if [[ $stage != extract ]]; then need 107_reader_grid_fit.py; fi
if [[ $stage == control ]]; then
    need 108_reader_grid_control.py
    need "$out/extract.tsv"
    need "$out/fit.tsv"
    [[ $(wc -l < "$out/extract.tsv") == 12 && $(wc -l < "$out/fit.tsv") == 50 ]] || die "incomplete submission"
fi
datasets=(truthfulqa tydiqa_gp nq_open triviaqa)
for ds in "${datasets[@]}"; do
    for w in "$q" "$l" "$f"; do need "$data/$w/${ds}_sequences_v1.pt"; done
    if [[ $ds != truthfulqa ]]; then
        for w in "$q" "$l"; do
            if [[ $ds != triviaqa || $w != "$l" ]]; then need "$data/$w/${ds}_phase2_features.npz"; fi
            if [[ $ds != triviaqa ]]; then
                need "$data/$w/${ds}_text_evidence.npz"
                need "$data/$w/${ds}_answer_nll.npz"
            fi
        done
    fi
    for r in "$q" "$l"; do
        if [[ $ds == truthfulqa || $ds == tydiqa_gp ]]; then need "../data-crossread/${r}_reads_${f}/${ds}_window.npz"; fi
        if [[ $ds == nq_open || $ds == tydiqa_gp ]]; then
            other=$q; if [[ $r == "$q" ]]; then other=$l; fi
            need "../data-crossread/${r}_reads_${other}/${ds}_window.npz"
        fi
    done
done
need "../data-alllayers/$l/tydiqa_gp_alllayers.npz"
if [[ $dry == 0 ]]; then
    actual=$(scontrol show config | awk '$1=="ClusterName" {print $3}')
    [[ $actual == "$cluster" ]] || die "run $stage on $cluster"
    mkdir -p slurm_logs "$out"
    exec 9>"$out/$stage.lock"
    flock -n 9 || die "another submission in progress"
    touch "$out/$stage.tsv"
    active=$(squeue -h -u "$USER" -o %j)
fi
registry="$out/$stage.tsv"
if [[ -n $retry ]]; then
    need "$registry"
    retry_name=$(awk -F '\t' -v jid="$retry" '$2 == jid {print $1}' "$registry")
    [[ $retry_name == rg-control && $stage == control ||
       $retry_name =~ ^rg-x-(triv|tqa|nq|tydi)-[qli]$ && $stage == extract ]] || die "unknown job $retry"
    marker="$out/${retry_name}_$retry.status"
    need "$marker"
    [[ $(< "$marker") =~ ^[1-9][0-9]*$ ]] || die "refusing retry without a recorded failure"
fi
n=0
queue() {
    local name=$1 cpus=$2 mem=$3 tm=$4 jid
    if [[ -n $retry && $name != "$retry_name" ]]; then return; fi
    shift 4
    local args=(--parsable --account=sibrahim -p normal --mem="$mem" --cpus-per-task="$cpus"
                --time="$tm" --job-name="$name" --export=ALL)
    if [[ $stage == extract ]]; then args+=(--gres=gpu:1 --constraint=h100 --exclude=evc103,evc26); fi
    if [[ $stage == fit ]]; then args+=(--hold); fi
    args+=(slurm/reader_grid.slurm "$@")
    if [[ $dry == 1 ]]; then printf 'sbatch %s\n' "${args[*]}"; return; fi
    if [[ -z $retry ]] && grep -q "^$name[[:space:]]" "$registry"; then echo "already submitted $name"; return; fi
    if grep -Fxq "$name" <<< "$active"; then die "unrecorded active job $name"; fi
    if [[ -n $retry ]]; then
        mkdir -p "$out/history"
        local prior="$out/history/${stage}_$retry.tsv"
        if [[ -e $prior ]]; then cmp "$registry" "$prior"; else cp -p "$registry" "$prior"; fi
    fi
    jid=$(sbatch "${args[@]}")
    jid=${jid%%;*}
    [[ $jid =~ ^[0-9]+$ ]] || die "unexpected job ID for $name"
    if [[ -n $retry ]]; then
        printf '%s\t%s\n' "$name" "$jid"
        awk -F '\t' -v old="$retry" -v new="$jid" 'BEGIN {OFS=FS} $2==old {$2=new} {print}' "$registry" > "$registry.tmp"
        mv "$registry.tmp" "$registry"
    else
        printf '%s\t%s\n' "$name" "$jid" | tee -a "$registry"
    fi
    n=$((n+1))
}
if [[ $stage == control ]]; then
    queue rg-control 1 16G 6-00:00:00 108_reader_grid_control.py --run
else
    for ds in "${datasets[@]}"; do
        cpus=12; mem=64G; tm=03:30:00; writers=("$l" "$f" "$q")
        case "$ds" in
          truthfulqa) short=tqa; gpu=00:40:00; writers=("$f") ;;
          tydiqa_gp) short=tydi; gpu=01:20:00 ;;
          nq_open) short=nq; gpu=02:30:00; cpus=20; mem=160G; tm=08:00:00 ;;
          triviaqa) short=triv; gpu=02:00:00; cpus=20; mem=160G; tm=10:00:00 ;;
        esac
        if [[ $stage == extract ]]; then
            for r in "$q" "$l" "$i"; do
                case "$r" in "$q") key=q ;; "$l") key=l ;; "$i") key=i ;; esac
                queue "rg-x-$short-$key" 6 80G "$gpu" 106_reader_grid.py --dataset "$ds" --reader "$r"
            done
        else
            for w in "${writers[@]}"; do
                for seed in 42 0 1 2 3; do
                    queue "rg-f-$short-${w:0:1}-$seed" "$cpus" "$mem" "$tm" 107_reader_grid_fit.py \
                        --dataset "$ds" --writer "$w" --part "$seed"
                done
            done
        fi
    done
fi
echo "Queued $n job(s)."
