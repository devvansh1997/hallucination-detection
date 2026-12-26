#!/bin/bash
# Invoke from an isolated worktree on Stokes. The output directory reserves this batch.
set -u
cd "$(dirname "$0")" || exit 1
mode="${1:---dry-run}"
case "$mode" in
    --dry-run|--submit) ;;
    *) echo 'Use --dry-run or --submit' >&2; exit 2 ;;
esac
rev=$(git rev-parse HEAD) || exit 1
out=../results_dec26_readout
script=slurm/readout_budgets.slurm
if [ "$mode" = --submit ]; then
    git diff --quiet HEAD -- || { echo 'Uncommitted tracked changes' >&2; exit 1; }
    mkdir -p slurm_logs || exit 1
    for cell in qt qy lt ly ft fy; do
        checkout=actvit-check
        if [[ $cell == f* ]]; then checkout=actvit-ext; fi
        base="../$checkout/results/actvit_matched/$cell"
        for input in "$base"/{states.json,matched.npz} "$base"/{42,0,1,2,3}/{controls,scores}.npz \
            ../dec24-wave/results/actvit_scarcity/"$cell".json \
            ../results_dec26_mandatory/package_d/"$cell"/e14_"$cell"{.json,_preds.npz}; do
            [ -s "$input" ] || { echo "missing $input" >&2; exit 1; }
        done
    done
    mkdir "$out" || { echo "Check existing batch in $out before submitting" >&2; exit 1; }
    printf 'stage\tjob_id\tcommit\n' > "$out/jobs.tsv" || exit 1
fi
submit_stage() {
    local stage="$1" jid
    shift
    local args=(sbatch --parsable "--job-name=rb_$stage" "$@" "$script" "$stage" "$rev")
    if [ "$mode" = --dry-run ]; then
        echo "${args[*]}" >&2
        echo "<$stage>"
        return
    fi
    jid=$("${args[@]}") || return 1
    jid=${jid%%;*}
    [[ "$jid" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\t%s\n' "$stage" "$jid" "$rev" >> "$out/jobs.tsv" || return 1
    echo "$jid"
}
pilot=$(submit_stage pilot) || exit 1
echo "Pilot $pilot"
array=$(submit_stage fit --dependency="afterok:$pilot" --kill-on-invalid-dep=yes --array=1-29%8) || exit 1
echo "Fit array $array"
report=$(submit_stage report --dependency="afterok:$array" --kill-on-invalid-dep=yes \
                      --cpus-per-task=2 --mem=16G --time=00:40:00) || exit 1
echo "Report $report"
