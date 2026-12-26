#!/bin/bash
# Each search has a real pilot and independent dependencies. No duplicate pilots.
set -u
cd "$(dirname "$0")" || exit 1
root=../results_dec26_strengthen
mode=${1:---dry-run}
rev=$(git rev-parse HEAD) || exit 1
ledger="$root/fits.tsv"
if [[ $mode == --submit ]]; then
    git diff --quiet HEAD -- || exit 1
    mkdir -p slurm_logs || exit 1
    [[ $(wc -l < "$root/newton.tsv") == 3 ]] || exit 1
    for c in qy qt ly lt qn ln fy ft fn; do
        d=../results_dec26_mandatory/package_c/"$c"
        for seed in 42 0 1 2 3; do
            [[ -s "$d/e12_avg_${c}_seed${seed}.npz" ]] || exit 1
        done
    done
    (set -C; : > "$ledger") || exit 1
elif [[ $mode != --dry-run ]]; then exit 2; fi
queue() {
    local name=$1 stage=$2 range=$3 mem=$4 dep=$5 extra=${6:-} id cpu=8 dur=06:00:00
    if [[ $stage == wait ]]; then cpu=1; dur=2-00:00:00; fi
    if [[ $mem == 178G ]]; then dur=12:00:00; fi
    local args=(sbatch --parsable --job-name="sx_$name" --mem="$mem" --cpus-per-task="$cpu" --time="$dur")
    if [[ -n $range ]]; then args+=(--array="$range"); fi
    if [[ -n $dep ]]; then args+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes); fi
    args+=(slurm/strengthen.slurm "$stage" "$rev" "$extra")
    if [[ $mode == --dry-run ]]; then echo "${args[*]}" >&2; echo "<$name>"; return; fi
    id=$("${args[@]}") || return 1
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\t%s\n' "$name" "$id" "$rev" >> "$ledger" || return 1
    echo "$id"
}
fusion=$(queue f0 fusion '' 72G '') || exit 1
queue f1 fusion '1-19%6' 96G "$fusion" || exit 1
queue f2 fusion '20-29%3' 178G "$fusion" || exit 1
for c in fy ft fn; do
    case $c in
        fy) index='30-34%3'; mem=96G ;;
        ft) index='35-39%3'; mem=96G ;;
        fn) index='40-44%2'; mem=178G ;;
    esac
    ok=$(queue "wait_$c" wait '' 1G '' "$c") || exit 1
    queue "f_$c" fusion "$index" "$mem" "$ok:$fusion" || exit 1
done
for stage in matched original; do
    start=$(queue "${stage}0" "$stage" '' 72G '') || exit 1
    queue "${stage}1" "$stage" '1-19,30-39%5' 96G "$start" || exit 1
    queue "${stage}2" "$stage" '20-29,40-44%3' 178G "$start" || exit 1
done
if [[ $mode == --submit ]]; then cat "$ledger"; fi
