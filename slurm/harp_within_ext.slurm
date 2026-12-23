#!/bin/bash
#SBATCH --job-name=harp-within-nq
#SBATCH --account=sibrahim
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --constraint=h100
#SBATCH --exclude=evc103,evc26
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#
# Missing HARP within-prompt AUROC for NQ-Open (Qwen2.5-7B-Instruct, Llama-3.1-8B).
# Uses pre-existing HARP-Code/hidden_state/*/[known|unknown]nq_open.pt and svd/*.pt
# without mutating HARP-Code/dataset/ (per-model symlinked view in /tmp).

set -euo pipefail
REPO="${HD_REPO:-$PWD}"
REPO_ORIG="$(cd "$REPO/../hallucination-detection" && pwd)"
HARP="$(cd "$REPO/../HARP-Code" && pwd)"
OUT="$REPO/results/harp_within_nq"

for _v in $(compgen -v | grep '^CONDA' || true); do unset "$_v"; done
unset _CE_M _CE_CONDA || true
module load anaconda/anaconda-2024.10 cuda/cuda-12.6.0
conda activate hal-det
source "$HOME/envs/harp-rerun/bin/activate"
python -c "import transformers,sys;sys.exit(0 if transformers.__version__.startswith('4.') else 1)" \
    || { echo "ERROR: transformers is not 4.x -- harp-rerun venv is not active"; exit 1; }

export MPLCONFIGDIR="/tmp/mpl_${SLURM_JOB_ID}"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$MPLCONFIGDIR" "$OUT"
cd "$REPO"
echo "repo HEAD: $(git -C "$REPO" log --oneline -1 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

status=0
MODELS="${MODELS:-Qwen2.5-7B-Instruct Llama-3.1-8B}"
DATASETS="${DATASETS:-nq_open}"
for MODEL in $MODELS; do
    case "$MODEL" in
        Qwen2.5-7B-Instruct) OURS=qwen-2.5-7b-instruct ;;
        Llama-3.1-8B)        OURS=llama-3.1-8b ;;
        *) echo "ERROR: no harp_input folder known for $MODEL"; exit 1 ;;
    esac
    TMP_HARP=$(mktemp -d "/tmp/harp_${SLURM_JOB_ID}_${OURS}_XXXX")
    for item in "$HARP"/*; do
        base=$(basename "$item")
        if [[ "$base" != "dataset" ]]; then
            ln -s "$item" "$TMP_HARP/$base"
        fi
    done
    ln -s "$REPO_ORIG/harp_input/$OURS" "$TMP_HARP/dataset"
    for DS in $DATASETS; do
        echo ""
        echo "### $MODEL / $DS ###"
        if ! python 50_harp_reeval_prompt_level.py \
            --dataset "$DS" \
            --model_name "$MODEL" \
            --harp-dir "$TMP_HARP" \
            --arms question \
            --within \
            --proj-dims 256 \
            --seeds 5 \
            --out-dir "$OUT"; then
            status=1
        fi
    done
    rm -rf "$TMP_HARP"
done

rm -rf "$MPLCONFIGDIR"
deactivate 2>/dev/null || true
conda deactivate
echo "done (exit $status). Results: $OUT"
exit "$status"
