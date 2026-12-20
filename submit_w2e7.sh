#!/bin/bash
# submit_w2e7.sh -- follow-ups to W2-E2 (docs/wave2/W2-E7_design.md). CPU only, run from a Stokes login shell.
#
#   DRY=1 bash submit_w2e7.sh reader|falcon|labels     print the plan, queue nothing
#   bash submit_w2e7.sh reader|falcon|labels           one job per model, dataset and seed; finished parts are skipped
#   MODELS=... DATASETS=... SEEDS=...           restrict it
#
# "reader" needs ../data-crossread/<other>_reads_<model>/<dataset>_window.json (65; nq_open needs a Newton GPU first).
# Afterwards: python 100_hidden_state_value.py --exp reader|falcon|labels --merge   (light; runs anywhere the parts are)
set -euo pipefail
EXP="${1:-}"
case "$EXP" in reader|falcon|labels) ;; *) echo "usage: bash submit_w2e7.sh reader|falcon|labels" >&2; exit 1 ;; esac
[ -z "${SLURM_JOB_ID:-}" ] || { echo "REFUSING: inside a Slurm job. Submit from a login shell." >&2; exit 1; }
if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]; then
    echo "REFUSING: conda env '$CONDA_DEFAULT_ENV' is active. Run 'conda deactivate' first." >&2; exit 1
fi
HD_REPO="${HD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$HD_REPO"
Q=qwen-2.5-7b-instruct; L=llama-3.1-8b
OUT="$HD_REPO/results/hidden_state_value"
mkdir -p slurm_logs "$OUT/parts"
N=0
for MO in ${MODELS:-$Q $L}; do
  [ "$MO" = "$Q" ] && OTHER=$L || OTHER=$Q
  [ "$EXP" = falcon ] && OTHER=falcon-h1-7b-base
  for DS in ${DATASETS:-tydiqa_gp truthfulqa nq_open}; do
    mem=64G; cpus="${CPUS:-12}"
    [ "$DS" = nq_open ] && { mem=160G; cpus="${CPUS:-20}"; }
    if [ "$EXP" != labels ] && [ ! -f "../data-crossread/${OTHER}_reads_${MO}/${DS}_window.json" ]; then
      echo "  $MO $DS: NOT READY (no cross-read file)"; continue
    fi
    for SD in ${SEEDS:-42 0 1 2 3}; do
      name="hv-${EXP:0:3}-${MO:0:4}-${DS:0:4}-$SD"
      [ -f "$OUT/parts/${EXP}_${MO}_${DS}_seed${SD}.pkl" ] && { echo "  $name: SKIP (done)"; continue; }
      [ -n "$(squeue -h -u "$USER" -n "$name" -o %i)" ] && { echo "  $name: already queued"; continue; }
      [ "${DRY:-0}" = 1 ] && { echo "  $name: would queue ($cpus CPUs, $mem)"; continue; }
      jid=$(sbatch --parsable --account="${SBATCH_ACCOUNT:-sibrahim}" -p normal --mem="$mem" --cpus-per-task="$cpus" \
            --time="${TIME:-24:00:00}" --job-name="$name" --export=ALL,HD_REPO="$HD_REPO",ENV_NAME=hal-det,ALLOW_DOWNLOAD=0 \
            slurm/rebuttal_stage.slurm 100_hidden_state_value.py --exp "$EXP" --model_folder "$MO" --dataset "$DS" --part "$SD") \
        || { echo "ERROR: sbatch rejected $name" >&2; exit 1; }
      echo "  $name -> $jid"; N=$((N+1))
    done
  done
done
echo "Queued $N job(s)."
