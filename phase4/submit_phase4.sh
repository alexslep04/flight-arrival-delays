#!/bin/bash

#SBATCH --job-name=flight_phase4

#SBATCH --account=machine_learningii

#SBATCH --partition=normal_q

#SBATCH --nodes=1

#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=16

#SBATCH --mem=64G

#SBATCH --time=08:00:00

#SBATCH --output=phase4_%j.out

#SBATCH --error=phase4_%j.err



set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module reset

module load Spark/4.0.1-foss-2024a-Java-21

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1



RUN_ID="${1:-phase4_v1}"

PHASE1_RUN="${2:-phase1_v1}"

for value in "$RUN_ID" "$PHASE1_RUN"; do

    [[ "$value" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run ID'; exit 2; }

done

PROJECT_DIR="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

INPUT_ROOT="${PHASE1_RESULTS:-/scratch/$USER/flight_project/$PHASE1_RUN/results}"

if [[ ! -f "$INPUT_ROOT/PREPARE_DONE" ]]; then

    INPUT_ROOT="${PHASE1_RESULTS:-$PROJECT_DIR/phase1/results/$PHASE1_RUN}"

fi

[[ -f "$INPUT_ROOT/PREPARE_DONE" ]] || { echo "Phase I preparation not found at $INPUT_ROOT"; exit 1; }



WORK_ROOT="/scratch/$USER/flight_project/phase4/$RUN_ID"

ROOT="$WORK_ROOT/results"

ARCHIVE_ROOT="$SLURM_SUBMIT_DIR/results/$RUN_ID"

mkdir -p "$ROOT" "$ARCHIVE_ROOT"

if ! mkdir "$WORK_ROOT/run.lock" 2>/dev/null; then

    echo "Another job holds the run lock: $WORK_ROOT/run.lock"

    exit 1

fi

finish() {

    status=$?

    trap - EXIT

    cp -r "$ROOT/." "$ARCHIVE_ROOT/" || status=1

    rmdir "$WORK_ROOT/run.lock" || true

    echo "Finished: $(date); exit status: $status"

    exit "$status"

}

trap finish EXIT

trap 'exit 130' INT

trap 'exit 143' TERM



if [[ -f "$ARCHIVE_ROOT/MODELS_DONE" && ! -f "$ROOT/MODELS_DONE" ]]; then

    cp -r "$ARCHIVE_ROOT/." "$ROOT/"

fi

if [[ -f "$ROOT/DONE" ]]; then

    echo "$RUN_ID already completed; use a new run ID to change the analysis."

    exit 0

fi

mkdir -p "$ROOT/source"

if [[ ! -f "$ROOT/source/phase4.py" ]]; then

    cp phase4.py submit_phase4.sh "$ROOT/source/"

fi

export SPARK_LOCAL_DIRS="$WORK_ROOT/spark_tmp_$SLURM_JOB_ID"

mkdir -p "$SPARK_LOCAL_DIRS"

EXTRA_ARGS=()

if [[ -n "${SELECTED_K:-}" ]]; then

    [[ "$SELECTED_K" =~ ^[0-9]+$ ]] || { echo 'SELECTED_K must be an integer'; exit 2; }

    EXTRA_ARGS+=(--selected-k "$SELECTED_K")

fi

echo "Job ID: $SLURM_JOB_ID; node: $SLURMD_NODENAME; cores: $SLURM_CPUS_PER_TASK"

echo "Run: $RUN_ID; started: $(date)"

echo "Phase I input: $INPUT_ROOT"

echo "Results: $ARCHIVE_ROOT"

spark-submit --master "local[$SLURM_CPUS_PER_TASK]" --driver-memory 48g phase4.py --phase1 "$INPUT_ROOT" --output "$ROOT" "${EXTRA_ARGS[@]}"

