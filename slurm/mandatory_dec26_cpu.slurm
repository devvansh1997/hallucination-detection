#!/bin/bash
#SBATCH --job-name=mand_dec26
#SBATCH --account=sibrahim
#SBATCH -p normal
#SBATCH --nodes=1
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=90G
#SBATCH --time=04:00:00

# Usage:
#   MODE=e11 CELL=qt SEED=42 sbatch slurm/mandatory_dec26_cpu.slurm
#   MODE=e12 CELL=qt SEED=42 sbatch slurm/mandatory_dec26_cpu.slurm
#   MODE=e14 CELL=qt sbatch slurm/mandatory_dec26_cpu.slurm

set -u

for _v in $(compgen -v | grep '^CONDA' || true); do unset "$_v"; done
unset _CE_M _CE_CONDA || true

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HDF5_USE_FILE_LOCKING=FALSE

if [ -x "$HOME/.conda/envs/hal-det/bin/python" ]; then
    PY="$HOME/.conda/envs/hal-det/bin/python"
elif [ -x "$HOME/miniconda3/envs/hal-det/bin/python" ]; then
    PY="$HOME/miniconda3/envs/hal-det/bin/python"
else
    module load anaconda/anaconda-2024.10 || exit 1
    conda activate hal-det || exit 1
    PY="$(command -v python)"
fi

cd "${SLURM_SUBMIT_DIR}" || exit 1
echo "[$(date -Is)] host=$(hostname) job=${SLURM_JOB_ID} mode=${MODE:-} cell=${CELL:-} seed=${SEED:-} mem=${SLURM_MEM_PER_NODE:-}"
echo "git_head=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" -V || exit 1

OUT_ROOT="${OUT_ROOT:-../results_dec26_mandatory}"
mkdir -p "$OUT_ROOT" || exit 1

if [ -z "${REF_ROOT:-}" ]; then
    if [[ "${CELL:-}" == *n ]]; then
        REF_ROOT="../hallucination-detection-nq/results/lotus_depth"
    else
        REF_ROOT="../hallucination-detection/results/lotus_depth"
    fi
fi
echo "ref_root=${REF_ROOT} out_root=${OUT_ROOT}"

case "${MODE:-}" in
    e11)
        "$PY" 128_e11_output_plus_lotus.py \
            --cell "${CELL}" --seed "${SEED}" \
            --iv-dir "${IV_DIR:-../hallucination-detection/results/incremental_value}" \
            --ref-root "${REF_ROOT}" \
            --out-dir "${OUT_ROOT}/package_b" || exit 1
        ;;
    e12)
        "$PY" 129_e12_notucker_control.py \
            --cell "${CELL}" --seed "${SEED}" \
            --ref-root "${REF_ROOT}" \
            --out-dir "${OUT_ROOT}/package_c" || exit 1
        ;;
    e14)
        "$PY" 127_package_d_scarcity.py \
            --cell "${CELL}" \
            --act-scarcity-dir "${ACT_SCAR_DIR:-../dec24-wave/results/actvit_scarcity}" \
            --lotus-scarcity-dir "${LOTUS_SCAR_DIR:-../stokes-alllayers/results/alllayer_ablations/scarcity}" \
            --out-dir "${OUT_ROOT}/package_d" || exit 1
        ;;
    *)
        echo "ERROR: unknown MODE=${MODE:-}" >&2
        exit 2
        ;;
esac

echo "[$(date -Is)] DONE job=${SLURM_JOB_ID}"
