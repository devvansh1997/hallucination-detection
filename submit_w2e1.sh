#!/bin/bash
# submit_w2e1.sh -- W2-E1 (provenance check and Table 1 label-free rows). No Slurm dependencies.
#
#   DRY=1 bash submit_w2e1.sh     check inputs, queue nothing
#   bash submit_w2e1.sh           queue the 2 provenance jobs (check version 3, every row; versions 1-2 stay in results/provenance{,_v2}/) (one per model, GPU, ~30 min each)
#
# The 16 label-free baseline jobs (part B) go through the existing harness, from the same shell:
#   METHODS="perplexity ln_entropy lexical_similarity eigenscore" DATASETS="truthfulqa tydiqa_gp" \
#       bash submit_methods.sh
# They skip any result that already exists and is complete.
#
# After all 18 jobs, inside hal-det:   python 97_provenance_check.py --summarize     (reads results/provenance_v3/)
#
# RUN FROM A PLAIN NEWTON LOGIN SHELL: no conda env active, not inside srun/salloc. This script runs no Python.

set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "REFUSING: this shell is inside a Slurm job ($SLURM_JOB_ID). Submit from a login shell." >&2; exit 1
fi
if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]; then
    echo "REFUSING: conda env '$CONDA_DEFAULT_ENV' is active. Run 'conda deactivate' first." >&2; exit 1
fi

HD_REPO="${HD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PART="${PART:-highgpu}"
EXCLUDE="${EXCLUDE:-evc103}"
OUTD="$HD_REPO/results/provenance_v3"
mkdir -p "$HD_REPO/slurm_logs" "$OUTD"
[ -f "$HD_REPO/97_provenance_check.py" ] || { echo "ERROR: 97_provenance_check.py missing -- git pull?" >&2; exit 1; }

DATA_DIR="$(grep -A3 '^output:' "$HD_REPO/config.yaml" | sed -n 's/^ *data_dir: *"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' | head -1)"
case "$DATA_DIR" in /*) ;; *) DATA_DIR="$HD_REPO/$DATA_DIR" ;; esac

N=0
for MO in qwen-2.5-7b-instruct llama-3.1-8b; do
    NAME="prov-${MO:0:4}"
    OUT="$OUTD/provenance_${MO}.json"
    missing=""
    for DS in truthfulqa tydiqa_gp; do
        for f in "${DS}_sequences_v1.pt" "${DS}_phase2_features.npz" "${DS}_answer_nll.npz"; do
            [ -f "$DATA_DIR/$MO/$f" ] || missing="$missing $DATA_DIR/$MO/$f"
        done
    done
    if [ -n "$missing" ]; then echo "  $NAME: NOT READY (missing$missing)"; continue; fi
    if [ "${FORCE:-0}" != "1" ] && [ -f "$OUT" ] && grep -q '"complete": true' "$OUT"; then
        echo "  $NAME: SKIP (complete: $OUT)"; continue
    fi
    if [ -n "$(squeue -h -u "$USER" -n "$NAME" -o %i 2>/dev/null | head -1 || true)" ]; then
        echo "  $NAME: already queued or running"; continue
    fi
    if [ "${DRY:-0}" = "1" ]; then
        echo "  $NAME: would queue (GPU, mem 64G, 01:30:00): 97_provenance_check.py --model_folder $MO"; continue
    fi
    if ! jid=$(sbatch --parsable -p "$PART" --gres=gpu:1 --mem=64G --cpus-per-task=4 --time=01:30:00 \
            --job-name="$NAME" ${EXCLUDE:+--exclude=$EXCLUDE} --export=ALL,HD_REPO="$HD_REPO",ENV_NAME=hal-det \
            "$HD_REPO/slurm/rebuttal_stage.slurm" 97_provenance_check.py --model_folder "$MO" 2>&1); then
        echo "ERROR: sbatch rejected $NAME:" >&2; printf '  %s\n' "$jid" >&2; exit 1
    fi
    echo "  $NAME -> $jid"
    N=$((N+1))
done
echo
echo "Queued $N job(s). Logs: slurm_logs/prov-*_<jobid>.out   Results: results/provenance_v3/"
