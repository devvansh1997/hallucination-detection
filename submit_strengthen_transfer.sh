#!/bin/bash
set -u
cd "$(dirname "$0")" || exit 1
root=../results_dec26_strengthen
rev=$(git rev-parse HEAD) || exit 1
mode=${1:---dry-run}
ledger="$root/transfer.tsv"
if [[ $mode == --submit ]]; then
    git diff --quiet HEAD -- || exit 1
    mkdir -p slurm_logs "$root" || exit 1
    (set -C; : > "$ledger") || exit 1
elif [[ $mode != --dry-run ]]; then exit 2; fi
for stage in pilot rest; do
    cmd=(sbatch --parsable --job-name="sx_tr_$stage" --mem=150G --cpus-per-task=8 --time=08:00:00)
    if [[ $stage == rest ]]; then
        cmd+=(--array=1-59%8 --dependency="afterok:$pilot" --kill-on-invalid-dep=yes)
    fi
    cmd+=(slurm/strengthen.slurm transfer "$rev")
    if [[ $mode == --dry-run ]]; then echo "${cmd[*]}"; pilot=PREVIEW; continue; fi
    id=$("${cmd[@]}") || exit 1
    id=${id%%;*}
    [[ $id =~ ^[0-9]+$ ]] || exit 1
    printf '%s\t%s\t%s\n' "$stage" "$id" "$rev" | tee -a "$ledger" || exit 1
    if [[ $stage == pilot ]]; then pilot=$id; fi
done
