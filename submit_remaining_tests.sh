#!/bin/bash
# submit_remaining_tests.sh -- the tests Wave 1 still owed the agreed round-2 plan. No Slurm dependencies.
#
#   bash submit_remaining_tests.sh nll       1. per-answer likelihoods, 4 short GPU jobs (94)
#   bash submit_remaining_tests.sh tucker    2. why Tucker-2 loses to flat PCA, 4 CPU jobs (95)
#   bash submit_remaining_tests.sh within    3. the full within-question experiment, 5 CPU jobs (96)
#   DRY=1   check inputs, queue nothing      FORCE=1   ignore finished results
#
# ORDER. nll and tucker can go together. "within" needs the nll files; it refuses until they exist. Check each wave's
# results before the next one.
#
# RUN FROM A PLAIN NEWTON LOGIN SHELL: no conda env active, not inside srun/salloc. The script runs no Python.
#
# AFTER THE JOBS, inside hal-det, read the pre-fixed rules applied to the finished cells:
#   python 95_tucker_gap.py --summarize          python 96_within_question_full.py --summarize

set -euo pipefail

STAGE_ARG="${1:-}"
case "$STAGE_ARG" in nll|tucker|within) ;; *)
    echo "usage: bash submit_remaining_tests.sh nll | tucker | within   (DRY=1 to check, FORCE=1 to redo)" >&2
    exit 2 ;;
esac
if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "REFUSING: this shell is inside a Slurm job ($SLURM_JOB_ID). Submit from a login shell." >&2
    exit 1
fi
if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]; then
    echo "REFUSING: conda env '$CONDA_DEFAULT_ENV' is active. Run 'conda deactivate' first." >&2
    exit 1
fi

HD_REPO="${HD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PART="${PART:-highgpu}"
EXCLUDE="${EXCLUDE:-evc103}"
mkdir -p "$HD_REPO/slurm_logs" "$HD_REPO/results/tucker_gap" "$HD_REPO/results/within_question_full"

DATA_DIR="$(grep -A3 '^output:' "$HD_REPO/config.yaml" | sed -n 's/^ *data_dir: *"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' | head -1)"
case "$DATA_DIR" in /*) ;; *) DATA_DIR="$HD_REPO/$DATA_DIR" ;; esac
MATH_DIR="$(cd "$HD_REPO/.." && pwd)/data-math"

N=0
queue() {   # name gpu(0|1) mem time out_json stage script need1 need2 -- args...
    local name="$1" gpu="$2" mem="$3" tm="$4" out="$5" stage="$6" script="$7" need1="$8" need2="$9"; shift 9
    local f
    for f in "$need1" "$need2"; do
        if [ -n "$f" ] && [ ! -e "$f" ]; then echo "  $name: NOT READY (missing $f)"; return; fi
    done
    if [ "${FORCE:-0}" != "1" ] && [ -n "$out" ] && [ -f "$out" ]; then
        if [ "${out##*.}" = "npz" ] || grep -q '"complete": true' "$out"; then
            echo "  $name: SKIP (exists: $out)"; return
        fi
    fi
    if [ -n "$(squeue -h -u "$USER" -n "$name" -o %i 2>/dev/null | head -1 || true)" ]; then
        echo "  $name: already queued or running"; return
    fi
    local gres="" kind="CPU"
    if [ "$gpu" = "1" ]; then gres="--gres=gpu:1"; kind="GPU"; fi
    if [ "${DRY:-0}" = "1" ]; then
        echo "  $name: would queue ($kind, mem $mem, $tm): $script $*"; return
    fi
    local jid
    if ! jid=$(sbatch --parsable -p "$PART" $gres --mem="$mem" --cpus-per-task=8 --time="$tm" \
            --job-name="$name" ${EXCLUDE:+--exclude=$EXCLUDE} --export=ALL,HD_REPO="$HD_REPO",ENV_NAME=hal-det \
            "$HD_REPO/slurm/$stage" "$script" "$@" 2>&1); then
        echo "ERROR: sbatch rejected $name:" >&2; printf '  %s\n' "$jid" >&2; exit 1
    fi
    echo "  $name -> $jid"
    N=$((N+1))
}

cells() { # calls "$1 MODEL DATASET" for the 4 short-QA cells
    local MO DS
    for MO in qwen-2.5-7b-instruct llama-3.1-8b; do
        for DS in truthfulqa tydiqa_gp; do "$1" "$MO" "$DS"; done
    done
}

nll_cell() {
    local MO="$1" DS="$2" TM=00:40:00
    [ "$DS" = "truthfulqa" ] && TM=01:00:00
    queue "nll-${MO:0:4}-${DS:0:4}" 1 80G "$TM" "$DATA_DIR/$MO/${DS}_answer_nll.npz" rebuttal_stage.slurm \
          94_answer_nll.py "$DATA_DIR/$MO/${DS}_sequences_v1.pt" "" --dataset "$DS" --model_folder "$MO"
}

tucker_cell() {
    local MO="$1" DS="$2" MEM=96G
    [ "$DS" = "truthfulqa" ] || MEM=64G
    queue "tg-${MO:0:4}-${DS:0:4}" 0 "$MEM" 05:00:00 "$HD_REPO/results/tucker_gap/tucker_gap_${MO}_${DS}.json" \
          analysis_stage.slurm 95_tucker_gap.py "$DATA_DIR/$MO/${DS}_phase2_features.npz" "" \
          --dataset "$DS" --model_folder "$MO"
}

within_cell() {
    local MO="$1" DS="$2" MEM=96G
    [ "$DS" = "truthfulqa" ] || MEM=64G
    local nll="$DATA_DIR/$MO/${DS}_answer_nll.npz"
    [ "${ALLOW_NO_NLL:-0}" = "1" ] && nll=""
    queue "wf-${MO:0:4}-${DS:0:4}" 0 "$MEM" 06:00:00 \
          "$HD_REPO/results/within_question_full/wqf_${MO}_${DS}.json" analysis_stage.slurm \
          96_within_question_full.py "$DATA_DIR/$MO/${DS}_phase2_features.npz" "$nll" \
          --dataset "$DS" --model_folder "$MO"
}

case "$STAGE_ARG" in
    nll)    cells nll_cell ;;
    tucker) cells tucker_cell ;;
    within)
        cells within_cell
        queue "wf-qwen-gsm8k" 0 96G 08:00:00 \
              "$HD_REPO/results/within_question_full/wqf_math_qwen-2.5-7b-instruct_gsm8k.json" analysis_stage.slurm \
              96_within_question_full.py "$MATH_DIR/qwen-2.5-7b-instruct/gsm8k_states/lotus_core.npy" \
              "$MATH_DIR/qwen-2.5-7b-instruct/gsm8k_sequences_v1.pt" --math --model_folder qwen-2.5-7b-instruct ;;
esac

echo
echo "Queued $N job(s). Watch: squeue -u \$USER   Logs: slurm_logs/"
