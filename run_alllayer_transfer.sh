#!/bin/bash
# Turnkey launcher for all-block cross-model transfer (12 TQA+TyDi pairs, optional +6 NQ-Open pairs).
# Works directly on Vast.ai (single or multi-GPU host) or on Newton/Stokes once CPU-minutes clear.
#
# Usage:
#   bash run_alllayer_transfer.sh --dry-run
#   bash run_alllayer_transfer.sh --extract-only [--include-nq] [--allow-no-pinned-preflight]
#   bash run_alllayer_transfer.sh --fit-only     [--include-nq]
#   bash run_alllayer_transfer.sh --all          [--include-nq] [--allow-no-pinned-preflight]
set -euo pipefail
cd "$(dirname "$0")"

MODE="--dry-run"
INCLUDE_NQ=0
ALLOW_NO_PRE=0
DATA_DIR="${HD_DATA:-../data}"
CROSS_DIR="${HD_CROSS:-../data-crossread-alllayers}"
AL_DIRS="${HD_AL_DIRS:-../data-alllayers,../data-lotus-depth}"
OUT_DIR="${HD_OUT:-results/cross_model_alllayers}"
PY="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|--extract-only|--fit-only|--all) MODE="$1" ;;
        --include-nq) INCLUDE_NQ=1 ;;
        --allow-no-pinned-preflight) ALLOW_NO_PRE=1 ;;
        --data-dir) DATA_DIR="$2"; shift ;;
        --cross-dir) CROSS_DIR="$2"; shift ;;
        --alllayers-dirs) AL_DIRS="$2"; shift ;;
        --out-dir) OUT_DIR="$2"; shift ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
    shift
done

MODELS=(qwen-2.5-7b-instruct llama-3.1-8b falcon-h1-7b-base)
DATASETS=(truthfulqa tydiqa_gp)
if [[ $INCLUDE_NQ == 1 ]]; then DATASETS+=(nq_open); fi

run_cmd() {
    if [[ $MODE == --dry-run ]]; then
        printf '[dry-run] %s\n' "$*"
    else
        printf '[run] %s\n' "$*"
        "$@"
    fi
}

if [[ $MODE == --dry-run || $MODE == --extract-only || $MODE == --all ]]; then
    extra=()
    if [[ $ALLOW_NO_PRE == 1 ]]; then extra+=(--allow-no-pinned-preflight); fi
    for ds in "${DATASETS[@]}"; do
        for reader in "${MODELS[@]}"; do
            for gen in "${MODELS[@]}"; do
                [[ $reader == "$gen" ]] && continue
                run_cmd "$PY" 65_extract_cross_read.py \
                    --all-layers \
                    --reader "$reader" \
                    --generator "$gen" \
                    --dataset "$ds" \
                    --data-dir "$DATA_DIR" \
                    --out-dir "$CROSS_DIR" \
                    --alllayers-dirs "$AL_DIRS" \
                    "${extra[@]}"
            done
        done
    done
fi

if [[ $MODE == --dry-run || $MODE == --fit-only || $MODE == --all ]]; then
    for ds in "${DATASETS[@]}"; do
        for src in "${MODELS[@]}"; do
            for tgt in "${MODELS[@]}"; do
                [[ $src == "$tgt" ]] && continue
                run_cmd "$PY" 66_cross_model.py \
                    --all-layers \
                    --source "$src" \
                    --target "$tgt" \
                    --dataset "$ds" \
                    --data-dir "$DATA_DIR" \
                    --cross-dir "$CROSS_DIR" \
                    --alllayers-dirs "$AL_DIRS" \
                    --out-dir "$OUT_DIR" \
                    --readout RF
            done
        done
    done
fi
