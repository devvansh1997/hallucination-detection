#!/bin/bash
# submit_within_question.sh -- 91_within_question.py, one wave, five CPU jobs, no dependencies.
#
#   DRY=1 bash submit_within_question.sh     # check inputs, queue nothing
#   bash submit_within_question.sh           # queue the five jobs
#   FORCE=1 bash submit_within_question.sh   # ignore finished results
#
# RUN FROM A PLAIN NEWTON LOGIN SHELL: no conda env active, not inside srun/salloc.
#
# WHAT IT ANSWERS (two questions, stored features only, nothing new on disk beyond small JSONs):
#   1. Why does logistic regression on the Tucker-2 core lose to flat PCA? (rank vs scaling)
#   2. Does training on answers to the same question beat pooled training, on the same features?
# Jobs: Qwen and LLaMA x TruthfulQA and TyDiQA-GP (QA cells), plus Qwen GSM8K (--math).
# Output: results/within_question/wq_*.json

set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "REFUSING: this shell is inside a Slurm job ($SLURM_JOB_ID). Submit from a login shell." >&2
    exit 1
fi
if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]; then
    echo "REFUSING: conda env '$CONDA_DEFAULT_ENV' is active. Run 'conda deactivate' first." >&2
    exit 1
fi

HD_REPO="${HD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
STAGE="$HD_REPO/slurm/analysis_stage.slurm"
[ -f "$STAGE" ] || { echo "ERROR: $STAGE not found" >&2; exit 1; }
[ -f "$HD_REPO/91_within_question.py" ] || { echo "ERROR: 91_within_question.py missing -- git pull?" >&2; exit 1; }
PART="${PART:-highgpu}"
EXCLUDE="${EXCLUDE:-evc103}"
OUTD="$HD_REPO/results/within_question"
mkdir -p "$HD_REPO/slurm_logs" "$OUTD"

DATA_DIR="$(grep -A3 '^output:' "$HD_REPO/config.yaml" | sed -n 's/^ *data_dir: *"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' | head -1)"
case "$DATA_DIR" in /*) ;; *) DATA_DIR="$HD_REPO/$DATA_DIR" ;; esac
MATH_DIR="$(cd "$HD_REPO/.." && pwd)/data-math"

N=0
queue() {   # name mem time out_json input_file -- args...
    local name="$1" mem="$2" tm="$3" out="$4" need="$5"; shift 5
    if [ ! -f "$need" ]; then echo "  $name: NOT READY (missing $need)"; return; fi
    if [ "${FORCE:-0}" != "1" ] && [ -f "$out" ] && grep -q '"complete": true' "$out"; then
        echo "  $name: SKIP (complete: $out)"; return
    fi
    if [ -n "$(squeue -h -u "$USER" -n "$name" -o %i 2>/dev/null | head -1 || true)" ]; then
        echo "  $name: already queued or running"; return
    fi
    if [ "${DRY:-0}" = "1" ]; then
        echo "  $name: would queue (CPU, mem $mem, $tm): 91_within_question.py $*"; return
    fi
    local jid
    if ! jid=$(sbatch --parsable -p "$PART" --mem="$mem" --cpus-per-task=8 --time="$tm" \
            --job-name="$name" ${EXCLUDE:+--exclude=$EXCLUDE} --export=ALL,HD_REPO="$HD_REPO" \
            "$STAGE" 91_within_question.py "$@" 2>&1); then
        echo "ERROR: sbatch rejected $name:" >&2; printf '  %s\n' "$jid" >&2; exit 1
    fi
    echo "  $name -> $jid"
    N=$((N+1))
}

for MO in qwen-2.5-7b-instruct llama-3.1-8b; do
  for DS in truthfulqa tydiqa_gp; do
    case "$DS" in truthfulqa) MEM=96G; TM=03:00:00 ;; *) MEM=64G; TM=02:00:00 ;; esac
    queue "wq-${MO:0:4}-${DS:0:4}" "$MEM" "$TM" "$OUTD/wq_${MO}_${DS}.json" \
          "$DATA_DIR/$MO/${DS}_phase2_features.npz" --dataset "$DS" --model_folder "$MO"
  done
done
queue "wq-qwen-gsm8k" 64G 02:00:00 "$OUTD/wq_math_qwen-2.5-7b-instruct_gsm8k.json" \
      "$MATH_DIR/qwen-2.5-7b-instruct/gsm8k_states/meta.json" --math --model_folder qwen-2.5-7b-instruct

echo
echo "Queued $N job(s). Watch: squeue -u \$USER   Logs: slurm_logs/wq-*_<jobid>.out"
echo "Each log ends with a SUMMARY block. Results: results/within_question/wq_*.json"
