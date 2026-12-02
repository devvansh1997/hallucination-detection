#!/bin/bash
# submit_text_and_forest.sh -- 92_text_and_forest.py, one wave, five CPU jobs, no dependencies.
#
#   DRY=1 bash submit_text_and_forest.sh     # check inputs, queue nothing
#   bash submit_text_and_forest.sh           # queue the five jobs
#   FORCE=1 bash submit_text_and_forest.sh   # ignore finished results
#
# RUN FROM A PLAIN NEWTON LOGIN SHELL: no conda env active, not inside srun/salloc.
#
# WHAT IT ANSWERS (the last two Wave 1 controls; stored features and answer texts only):
#   1. Text only: how much of the detectors' score could the wording of the answer alone give?
#   2. Forest against linear: do the pooled and within-question scores pick different winners?
# Jobs: Qwen and LLaMA x TruthfulQA and TyDiQA-GP (QA cells), plus Qwen GSM8K (--math).
#
# First use downloads sentence-transformers/all-MiniLM-L6-v2 (about 90 MB) into the Hugging Face
# cache. Each job loads it before anything else, so a node without internet fails within a minute.
# If that happens, fetch it once from a login node inside hal-det, deactivate, and resubmit:
#   python 92_text_and_forest.py --fetch-encoder
# Output: results/text_and_forest/tf_*.json and tf_*_scores.npz (a few MB in all)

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
[ -f "$HD_REPO/92_text_and_forest.py" ] || { echo "ERROR: 92_text_and_forest.py missing -- git pull?" >&2; exit 1; }
PART="${PART:-highgpu}"
EXCLUDE="${EXCLUDE:-evc103}"
OUTD="$HD_REPO/results/text_and_forest"
mkdir -p "$HD_REPO/slurm_logs" "$OUTD"

DATA_DIR="$(grep -A3 '^output:' "$HD_REPO/config.yaml" | sed -n 's/^ *data_dir: *"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' | head -1)"
case "$DATA_DIR" in /*) ;; *) DATA_DIR="$HD_REPO/$DATA_DIR" ;; esac
MATH_DIR="$(cd "$HD_REPO/.." && pwd)/data-math"

N=0
queue() {   # name mem time out_json input_1 input_2 -- args...
    local name="$1" mem="$2" tm="$3" out="$4" need1="$5" need2="$6"; shift 6
    local f
    for f in "$need1" "$need2"; do
        if [ ! -f "$f" ]; then echo "  $name: NOT READY (missing $f)"; return; fi
    done
    if [ "${FORCE:-0}" != "1" ] && [ -f "$out" ] && grep -q '"complete": true' "$out"; then
        echo "  $name: SKIP (complete: $out)"; return
    fi
    if [ -n "$(squeue -h -u "$USER" -n "$name" -o %i 2>/dev/null | head -1 || true)" ]; then
        echo "  $name: already queued or running"; return
    fi
    if [ "${DRY:-0}" = "1" ]; then
        echo "  $name: would queue (CPU, mem $mem, $tm): 92_text_and_forest.py $*"; return
    fi
    local jid
    if ! jid=$(sbatch --parsable -p "$PART" --mem="$mem" --cpus-per-task=8 --time="$tm" \
            --job-name="$name" ${EXCLUDE:+--exclude=$EXCLUDE} --export=ALL,HD_REPO="$HD_REPO" \
            "$STAGE" 92_text_and_forest.py "$@" 2>&1); then
        echo "ERROR: sbatch rejected $name:" >&2; printf '  %s\n' "$jid" >&2; exit 1
    fi
    echo "  $name -> $jid"
    N=$((N+1))
}

for MO in qwen-2.5-7b-instruct llama-3.1-8b; do
  for DS in truthfulqa tydiqa_gp; do
    case "$DS" in truthfulqa) MEM=96G; TM=03:00:00 ;; *) MEM=64G; TM=02:30:00 ;; esac
    queue "tf-${MO:0:4}-${DS:0:4}" "$MEM" "$TM" "$OUTD/tf_${MO}_${DS}.json" \
          "$DATA_DIR/$MO/${DS}_phase2_features.npz" "$DATA_DIR/$MO/${DS}_sequences_v1.pt" \
          --dataset "$DS" --model_folder "$MO"
  done
done
queue "tf-qwen-gsm8k" 96G 04:00:00 "$OUTD/tf_math_qwen-2.5-7b-instruct_gsm8k.json" \
      "$MATH_DIR/qwen-2.5-7b-instruct/gsm8k_states/lotus_core.npy" \
      "$MATH_DIR/qwen-2.5-7b-instruct/gsm8k_sequences_v1.pt" \
      --math --model_folder qwen-2.5-7b-instruct

echo
echo "Queued $N job(s). Watch: squeue -u \$USER   Logs: slurm_logs/tf-*_<jobid>.out"
echo "Each log ends with a SUMMARY block. Results: results/text_and_forest/tf_*.json"
