#!/bin/bash
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
# Label-free Table 1 baseline runner on Newton normal/h100 (supports hal-det-h1 for Falcon-H1).
set -u
METHOD="${1:?usage: method_stage_ext.slurm <method> <model_folder> <dataset>}"
MODEL="${2:?model_folder required}"
DS="${3:?dataset required}"
REPO="${HD_REPO:?set HD_REPO}"
DATA="${HD_DATA:-$REPO/../data}"
ENV_NAME="${ENV_NAME:-hal-det}"
export PYTHONUNBUFFERED=1
echo "$(date +%F_%H-%M-%S): method=$METHOD model=$MODEL dataset=$DS env=$ENV_NAME"
for _v in $(compgen -v | grep '^CONDA' || true); do unset "$_v"; done
unset _CE_M _CE_CONDA || true
module load anaconda/anaconda-2024.10 cuda/cuda-12.6.0
conda activate "$ENV_NAME"
if [ "${CONDA_DEFAULT_ENV:-}" != "$ENV_NAME" ]; then
    echo "FATAL: conda env is '${CONDA_DEFAULT_ENV:-<none>}', expected $ENV_NAME." >&2
    exit 1
fi
if [ -s "$CONDA_PREFIX/.h1_modules" ]; then
    module load $(cat "$CONDA_PREFIX/.h1_modules") || exit 1
fi
export MPLCONFIGDIR=/tmp/mpl_${SLURM_JOB_ID}
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0
mkdir -p "$MPLCONFIGDIR" "$REPO/results/methods"
cd "$REPO" || exit 1
OUT="$REPO/results/methods/${METHOD}_${MODEL}_${DS}.json"
if [ "${FORCE:-0}" != "1" ] && [ -f "$OUT" ]; then
    echo "SKIP: exists -> $OUT"
    exit 0
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
python 56_run_method.py --method "$METHOD" --dataset "$DS" --model_folder "$MODEL" --data-dir "$DATA" || exit 1
echo "$(date +%F_%H-%M-%S): done $METHOD $MODEL/$DS"
