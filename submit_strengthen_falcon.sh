#!/bin/bash
set -u
cd "$(dirname "$0")" || exit 1
root=../results_dec26_strengthen
rev=$(git rev-parse HEAD) || exit 1
mode=${1:---dry-run}
if [[ $mode == --submit ]]; then
    git diff --quiet HEAD -- || exit 1
    mkdir -p slurm_logs "$root" || exit 1
    mkdir "$root/falcon" || exit 1
elif [[ $mode != --dry-run ]]; then exit 2; fi
for c in ft fy fn; do
    cmd=(sbatch --parsable "--job-name=sf_$c" slurm/strengthen_falcon.slurm "$c" "$rev")
    if [[ $mode == --dry-run ]]; then echo "${cmd[*]}"; continue; fi
    id=$("${cmd[@]}") || exit 1
    printf '%s\t%s\t%s\n' "$c" "${id%%;*}" "$rev" | tee -a "$root/newton.tsv" || exit 1
done
