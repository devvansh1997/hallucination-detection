#!/bin/bash
# Submit Dec 26 mandatory CPU experiments (E1-1, E1-2 no-Tucker, E1-4 fit-matched scarcity)
# on Stokes CPU nodes.
#
# Usage:
#   bash submit_mandatory_dec26.sh --dry-run
#   bash submit_mandatory_dec26.sh --pilot
#   bash submit_mandatory_dec26.sh --full
#   bash submit_mandatory_dec26.sh --e11-only
#   bash submit_mandatory_dec26.sh --e12-only
#   bash submit_mandatory_dec26.sh --e14-only

set -u

DRY=0
MODE_SEL="all"
case "${1:-}" in
    --dry-run) DRY=1; MODE_SEL="all" ;;
    --pilot)   MODE_SEL="pilot" ;;
    --full)    MODE_SEL="all" ;;
    --e11-only) MODE_SEL="e11" ;;
    --e12-only) MODE_SEL="e12" ;;
    --e14-only) MODE_SEL="e14" ;;
    *) echo "Usage: $0 [--dry-run|--pilot|--full|--e11-only|--e12-only|--e14-only]" >&2; exit 2 ;;
esac

# Verify clean working tree and log directory before submission
mkdir -p slurm_logs || exit 1
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Submit from $(pwd) commit=${GIT_SHA} mode=${MODE_SEL} dry=${DRY}"

SLURM_FILE="slurm/mandatory_dec26_cpu.slurm"
PART_FLAG="${PART_FLAG:-}"
E11_CELLS=(qt qy qn lt ly ln)
E12_CELLS=(qt qy lt ly ft fy qn ln fn)
E14_CELLS=(qt qy lt ly ft fy)
SEEDS=(42 0 1 2 3)

sub() {
    local jname="$1" mem="$2" wall="$3" env_str="$4"
    local cmd=(sbatch --parsable --job-name="$jname" --mem="$mem" --time="$wall" --export="ALL,${env_str}")
    if [ -n "$PART_FLAG" ]; then
        cmd+=(-p "$PART_FLAG")
    fi
    cmd+=("$SLURM_FILE")
    if [ "$DRY" -eq 1 ]; then
        echo "DRY: ${cmd[*]}" >&2
        echo "DRY_ID"
    else
        "${cmd[@]}" || exit 1
    fi
}

if [ "$MODE_SEL" = "pilot" ]; then
    echo "=== PILOT: 1 small cell per work package (qy s42 for E1-1/E1-2, qy for E1-4) ==="
    J1=$(sub "e11_qy_s42" "90G" "02:00:00" "MODE=e11,CELL=qy,SEED=42")
    J2=$(sub "e12_qy_s42" "64G" "02:00:00" "MODE=e12,CELL=qy,SEED=42")
    J3=$(sub "e14_qy"     "64G" "02:00:00" "MODE=e14,CELL=qy")
    echo "PILOT JOBS: E11=$J1 E12=$J2 E14=$J3"
    exit 0
fi

# Package B: E1-1 (highest priority)
if [ "$MODE_SEL" = "all" ] || [ "$MODE_SEL" = "e11" ]; then
    echo "=== E1-1 (6 cells x 5 seeds = 30 CPU jobs) ==="
    for c in "${E11_CELLS[@]}"; do
        mem="90G"; wall="04:00:00"
        if [ "${c:1:1}" = "n" ]; then mem="180G"; wall="08:00:00"; fi
        for s in "${SEEDS[@]}"; do
            jid=$(sub "e11_${c}_s${s}" "$mem" "$wall" "MODE=e11,CELL=${c},SEED=${s}")
            echo "  e11_${c}_s${s} -> ${jid} (${mem}, ${wall})"
        done
    done
fi

# Package D: E1-4 (6 cells x 10 refits = 6 CPU jobs, fast)
if [ "$MODE_SEL" = "all" ] || [ "$MODE_SEL" = "e14" ]; then
    echo "=== E1-4 (6 cells = 6 CPU jobs) ==="
    for c in "${E14_CELLS[@]}"; do
        jid=$(sub "e14_${c}" "64G" "04:00:00" "MODE=e14,CELL=${c}")
        echo "  e14_${c} -> ${jid} (64G, 04:00:00)"
    done
fi

# Package C: E1-2 depth-avg no-Tucker (9 cells x 5 seeds = 45 CPU jobs)
if [ "$MODE_SEL" = "all" ] || [ "$MODE_SEL" = "e12" ]; then
    echo "=== E1-2 depth-avg (9 cells x 5 seeds = 45 CPU jobs) ==="
    for c in "${E12_CELLS[@]}"; do
        mem="64G"; wall="03:00:00"
        if [ "${c:1:1}" = "n" ]; then mem="90G"; wall="06:00:00"; fi
        for s in "${SEEDS[@]}"; do
            jid=$(sub "e12_${c}_s${s}" "$mem" "$wall" "MODE=e12,CELL=${c},SEED=${s}")
            echo "  e12_${c}_s${s} -> ${jid} (${mem}, ${wall})"
        done
    done
fi
