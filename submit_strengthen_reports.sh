#!/bin/bash
set -u
cd "$(dirname "$0")" || exit 1
root=../results_dec26_strengthen
mode=${1:---dry-run}
rev=$(git rev-parse HEAD) || exit 1
ledger="$root/reports.tsv"
if [[ $mode == --submit ]]; then
    git diff --quiet HEAD -- || exit 1
    mkdir -p slurm_logs || exit 1
    [[ -s $root/fits.tsv && -s $root/transfer.tsv ]] || exit 1
    (set -C; : > "$ledger") || exit 1
elif [[ $mode != --dry-run ]]; then exit 2; fi
report() {
    local stage=$1 file=$2 deps="" key id
    shift 2
    for key in "$@"; do
        if [[ $mode == --submit ]]; then
            id=$(awk -v key="$key" '$1==key{print $2}' "$root/$file.tsv") || return 1
            [[ $id =~ ^[0-9]+$ ]] || return 1
            # Completed arrays may have already aged out of Slurm's active dependency table.
            if ! squeue -h -j "$id" -o "%T" 2>/dev/null | grep -q .; then
                states=$(sacct -X -n -j "$id" -o State -P) || return 1
                if [[ -n "$states" ]] && ! grep -qv '^COMPLETED$' <<< "$states"; then continue; fi
            fi
        else id="<$key>"; fi
        deps="${deps:+$deps:}$id"
    done
    local cmd=(sbatch --parsable --job-name="sx_r_$stage" --mem=20G --time=01:30:00 --cpus-per-task=2)
    if [[ -n $deps ]]; then cmd+=("--dependency=afterok:$deps" --kill-on-invalid-dep=yes); fi
    cmd+=(slurm/strengthen.slurm report "$rev" "$stage")
    if [[ $mode == --dry-run ]]; then echo "${cmd[*]}"; return; fi
    id=$("${cmd[@]}") || return 1
    printf '%s\t%s\t%s\n' "$stage" "${id%%;*}" "$rev" | tee -a "$ledger" || return 1
}
report common fits f1 f2 || exit 1
report fusion fits f1 f2 f_fy f_ft f_fn || exit 1
report matched fits matched1 matched2 || exit 1
report original fits original1 original2 || exit 1
report blind transfer rest || exit 1
report historical transfer rest || exit 1
