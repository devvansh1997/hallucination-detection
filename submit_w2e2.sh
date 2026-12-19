#!/bin/bash
# submit_w2e2.sh -- W2-E2 (design docs/wave2/W2-E2_design.md, version 3). No Slurm dependencies: waves.
#
#   DRY=1 bash submit_w2e2.sh <stage>     check inputs, queue nothing
#   bash submit_w2e2.sh <stage>           queue the stage (FORCE=1 redoes finished outputs)
#
# Stages, in waves (check each wave's logs before the next):
#   wave 1  fetch      1 CPU job: download the SQuAD2 reader, the NLI model and MiniLM into the HF cache
#           survey     1 CPU job: mixed-question counts (NQ-Open gate-cell rule) and all-layer coverage
#           nll        2 GPU jobs: 94 likelihoods for nq_open (both models)
#   wave 2  evidence   6 GPU jobs: 98 text evidence, one per cell (needs fetch)
#           prov       2 GPU jobs: 97 check version 3 on nq_open -> results/provenance_v3_nq/ (needs nll)
#   wave 3  timing     1 CPU job: 99 --null on one seed of LLaMA TruthfulQA (sizes the time limits)
#           full       6 CPU jobs: 99, every reader + its own permutation control (nq_open once its prov report exists)
#           part       10 CPU jobs: 99 --part, one per seed (nq_open by default: IV_DATASETS, N_PERM=10)
#           merge      2 CPU jobs: 99 --merge, once a cell's 5 parts exist (same result as "full")
#   wave 4  summary    1 CPU job: 99 --summarize (every cell's contrasts in one table; no labels)
#   (parked) null / margin: the section 7.0 pilot and fixed m; not part of the current flow.
# 99 runs on Stokes: EXCLUDE= CPUS=32 bash submit_w2e2.sh full   (CPU only; Stokes has the larger CPU budget)
#
# Stokes (CPU stages: fetch, survey, and 99 later): same filesystem, separate scheduler. From a Stokes login
# shell: EXCLUDE= bash submit_w2e2.sh survey     (evidence on Stokes: EXCLUDE= EVID_CPU=1 CPUS=32 bash submit_w2e2.sh evidence)
# Newton jobs held by AssocGrpCPUMinutesLimit: CPUS=2 lowers the CPU-minutes each job requests.
#
# RUN FROM A PLAIN LOGIN SHELL (Newton or Stokes, as above): no conda env active, not inside srun/salloc. This script runs no Python.

set -euo pipefail

if [ -n "${SLURM_JOB_ID:-}" ]; then
    echo "REFUSING: this shell is inside a Slurm job ($SLURM_JOB_ID). Submit from a login shell." >&2; exit 1
fi
if [ -n "${CONDA_DEFAULT_ENV:-}" ] && [ "${CONDA_DEFAULT_ENV}" != "base" ]; then
    echo "REFUSING: conda env '$CONDA_DEFAULT_ENV' is active. Run 'conda deactivate' first." >&2; exit 1
fi

STAGE_ARG="${1:-}"
case "$STAGE_ARG" in fetch|survey|nll|evidence|prov|timing|null|margin|full|part|merge|summary) ;; *)
    echo "usage: bash submit_w2e2.sh fetch|survey|nll|evidence|prov|timing|null|margin|full|part|merge|summary   (DRY=1, FORCE=1)" >&2
    exit 1 ;;
esac

HD_REPO="${HD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PART="${PART:-normal}"        # Newton: highgpu now needs >= 4 GPUs per job; normal has 2 x H100 per node
CPU_PART="${CPU_PART:-normal}"
EXCLUDE="${EXCLUDE-evc103}"     # EXCLUDE= (empty) on Stokes: evc103 is a Newton node
CPUS="${CPUS:-8}"
case "$(scontrol show config 2>/dev/null | sed -n "s/^ClusterName *= *//p")" in newton) export SBATCH_ACCOUNT="${SBATCH_ACCOUNT:-sibrahim}" ;; esac   # Newton refuses jobs without --account
mkdir -p "$HD_REPO/slurm_logs" "$HD_REPO/results/incremental_value" "$HD_REPO/results/provenance_v3_nq"
for f in 94_answer_nll.py 97_provenance_check.py 98_text_evidence.py 99_incremental_value.py; do
    [ -f "$HD_REPO/$f" ] || { echo "ERROR: $f missing -- git pull?" >&2; exit 1; }
done

DATA_DIR="$(grep -A3 '^output:' "$HD_REPO/config.yaml" | sed -n 's/^ *data_dir: *"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' | head -1)"
case "$DATA_DIR" in /*) ;; *) DATA_DIR="$HD_REPO/$DATA_DIR" ;; esac
MODELS="qwen-2.5-7b-instruct llama-3.1-8b"

N=0
queue() {   # name gpu(0|1) mem time out need download(0|1) -- script args...
    local name="$1" gpu="$2" mem="$3" tm="$4" out="$5" need="$6" dl="$7"; shift 7
    if [ -n "$need" ] && [ ! -e "$need" ]; then echo "  $name: NOT READY (missing $need)"; return; fi
    if [ "${FORCE:-0}" != "1" ] && [ -n "$out" ] && [ -f "$out" ]; then
        if [ "${out##*.}" = "npz" ] || [ "${out##*.}" = "pkl" ] || grep -q '"complete": true' "$out"; then
            echo "  $name: SKIP (exists: $out)"; return
        fi
    fi
    if [ -n "$(squeue -h -u "$USER" -n "$name" -o %i 2>/dev/null | head -1 || true)" ]; then
        echo "  $name: already queued or running"; return
    fi
    local gres="" part="$CPU_PART" kind="CPU"
    if [ "$gpu" = "1" ]; then gres="--gres=gpu:1"; part="$PART"; kind="GPU"; fi
    if [ "${DRY:-0}" = "1" ]; then
        echo "  $name: would queue ($kind, mem $mem, $tm): $*"; return
    fi
    local jid
    if ! jid=$(sbatch --parsable -p "$part" $gres --mem="$mem" --cpus-per-task="$CPUS" --time="$tm" \
            --job-name="$name" ${EXCLUDE:+--exclude=$EXCLUDE} \
            --export=ALL,HD_REPO="$HD_REPO",ENV_NAME=hal-det,ALLOW_DOWNLOAD="$dl" \
            "$HD_REPO/slurm/rebuttal_stage.slurm" "$@" 2>&1); then
        echo "ERROR: sbatch rejected $name:" >&2; printf '  %s\n' "$jid" >&2; exit 1
    fi
    echo "  $name -> $jid"
    N=$((N+1))
}

case "$STAGE_ARG" in
fetch)
    queue "w2e2-fetch" 0 16G 01:00:00 "" "" 1 98_text_evidence.py --fetch-models ;;
survey)
    queue "w2e2-survey" 0 32G 00:30:00 "" "" 0 98_text_evidence.py --survey ;;
nll)
    for MO in $MODELS; do
        queue "nll-${MO:0:4}-nq" 1 80G 04:00:00 "$DATA_DIR/$MO/nq_open_answer_nll.npz" \
              "$DATA_DIR/$MO/nq_open_sequences_v1.pt" 0 \
              94_answer_nll.py --dataset nq_open --model_folder "$MO"
    done ;;
evidence)
    # EVID_CPU=1: run on CPU (Stokes has no GPUs). TyDiQA-GP's NLI dominates: hours on CPU, minutes on GPU.
    for MO in $MODELS; do
        for DS in truthfulqa nq_open tydiqa_gp; do
            if [ "${EVID_CPU:-0}" = "1" ]; then
                tm=03:00:00; [ "$DS" = "tydiqa_gp" ] && tm=12:00:00
                queue "ev-${MO:0:4}-${DS:0:4}" 0 64G "$tm" "$DATA_DIR/$MO/${DS}_text_evidence.npz" \
                      "$DATA_DIR/$MO/${DS}_sequences_v1.pt" 0 \
                      98_text_evidence.py --model_folder "$MO" --dataset "$DS" --device cpu
            else
                queue "ev-${MO:0:4}-${DS:0:4}" 1 64G 02:00:00 "$DATA_DIR/$MO/${DS}_text_evidence.npz" \
                      "$DATA_DIR/$MO/${DS}_sequences_v1.pt" 0 \
                      98_text_evidence.py --model_folder "$MO" --dataset "$DS"
            fi
        done
    done ;;
prov)
    for MO in $MODELS; do
        queue "prov-${MO:0:4}-nq" 1 80G 03:00:00 "$HD_REPO/results/provenance_v3_nq/provenance_${MO}.json" \
              "$DATA_DIR/$MO/nq_open_answer_nll.npz" 0 \
              97_provenance_check.py --model_folder "$MO" --datasets nq_open --out-dir results/provenance_v3_nq
    done ;;
timing)
    queue "iv-timing" 0 64G 12:00:00 "" "$DATA_DIR/llama-3.1-8b/truthfulqa_text_evidence.npz" 0 \
          99_incremental_value.py --null --model_folder llama-3.1-8b --dataset truthfulqa --seeds 42 \
          --out-dir results/incremental_value/timing ;;
null|full)
    IV="$HD_REPO/results/incremental_value"
    for MO in $MODELS; do
        for DS in truthfulqa nq_open tydiqa_gp; do
            mem=64G; [ "$DS" = "nq_open" ] && mem=160G
            need="$DATA_DIR/$MO/${DS}_text_evidence.npz"
            [ "$DS" = "nq_open" ] && [ ! -f "$HD_REPO/results/provenance_v3_nq/provenance_${MO}.json" ] && \
                need="$HD_REPO/results/provenance_v3_nq/provenance_${MO}.json"
            if [ "$STAGE_ARG" = "null" ]; then
                queue "ivn-${MO:0:4}-${DS:0:4}" 0 "$mem" "${IV_TIME:-48:00:00}" "$IV/null_${MO}_${DS}.json" "$need" 0 \
                      99_incremental_value.py --null --model_folder "$MO" --dataset "$DS"
            else
                queue "ivf-${MO:0:4}-${DS:0:4}" 0 "$mem" "${IV_TIME:-72:00:00}" "$IV/iv_${MO}_${DS}.json" "$need" 0 \
                      99_incremental_value.py --model_folder "$MO" --dataset "$DS"
            fi
        done
    done ;;
part|merge)
    # one job per seed (part), then one merge job per cell; identical results to "full", ~5x less wall clock.
    # IV_DATASETS (default nq_open) picks the cells; N_PERM (default 10) the control draws per seed.
    IV="$HD_REPO/results/incremental_value"
    for MO in $MODELS; do
        for DS in ${IV_DATASETS:-nq_open}; do
            mem=64G; [ "$DS" = "nq_open" ] && mem=160G
            need="$DATA_DIR/$MO/${DS}_text_evidence.npz"
            [ "$DS" = "nq_open" ] && [ ! -f "$HD_REPO/results/provenance_v3_nq/provenance_${MO}.json" ] && \
                need="$HD_REPO/results/provenance_v3_nq/provenance_${MO}.json"
            if [ "$STAGE_ARG" = "part" ]; then
                for SD in 42 0 1 2 3; do
                    queue "ivp-${MO:0:4}-${DS:0:4}-$SD" 0 "$mem" "${IV_TIME:-72:00:00}" "$IV/parts/${MO}_${DS}_seed${SD}.pkl" \
                          "$need" 0 99_incremental_value.py --model_folder "$MO" --dataset "$DS" --part "$SD" \
                          --n-perm "${N_PERM:-10}"
                done
            else
                for SD in 42 0 1 2 3; do
                    [ -f "$IV/parts/${MO}_${DS}_seed${SD}.pkl" ] || need="$IV/parts/${MO}_${DS}_seed${SD}.pkl"
                done
                queue "ivm-${MO:0:4}-${DS:0:4}" 0 "$mem" 04:00:00 "$IV/iv_${MO}_${DS}.json" "$need" 0 \
                      99_incremental_value.py --model_folder "$MO" --dataset "$DS" --merge
            fi
        done
    done ;;
margin)
    queue "iv-margin" 0 8G 00:20:00 "$HD_REPO/results/incremental_value/margin.json" "" 0 \
          99_incremental_value.py --fix-margin ;;
summary)
    queue "iv-summary" 0 8G 00:20:00 "" "" 0 99_incremental_value.py --summarize ;;
esac
echo
echo "Queued $N job(s). Logs: slurm_logs/<name>_<jobid>.out"
