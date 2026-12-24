#!/bin/bash
#SBATCH --nodes=1
#SBATCH --account=sibrahim
#SBATCH -p normal
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err
# Stokes CPU runner for all-block LOTUS peak-RAM/timing profile AND cross-model fitting.
set -euo pipefail
for v in $(compgen -v | grep '^CONDA' || true); do unset "$v"; done
unset _CE_M _CE_CONDA || true
module load anaconda/anaconda-2024.10
conda activate hal-det
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 ALLOW_DOWNLOAD=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export LOKY_MAX_CPU_COUNT="${SLURM_CPUS_PER_TASK:-6}"
cd "${HD_REPO:-$PWD}"
echo "$(date +%F_%H-%M-%S) host=$(hostname) cmd=$*"
if [[ $1 == wait-crossread ]]; then
    reg=results/crossread_alllayer_jobs/newton.tsv
    expected=$2
    prev=-1
    while true; do
        done_n=0
        while read -r name id; do
            st="results/crossread_alllayer_jobs/${name}_${id}.status"
            [[ -f $st ]] || continue
            code=$(cat "$st")
            if [[ $code != 0 ]]; then echo "FAILED $name ($id) exit=$code" >&2; exit 1; fi
            done_n=$((done_n + 1))
        done < "$reg"
        if [[ $done_n != $prev ]]; then echo "$(date) crossread $done_n/$expected"; prev=$done_n; fi
        if [[ $done_n == $expected ]]; then exit 0; fi
        sleep 45
    done
fi
python "$@"
echo "$(date +%F_%H-%M-%S) done $*"
