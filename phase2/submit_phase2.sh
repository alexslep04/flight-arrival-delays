#!/bin/bash

#SBATCH --job-name=flight_phase2

#SBATCH --account=machine_learningii

#SBATCH --partition=normal_q

#SBATCH --nodes=1

#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=4

#SBATCH --mem=64G

#SBATCH --time=04:00:00

#SBATCH --output=phase2_%j.out

#SBATCH --error=phase2_%j.err



set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module reset

module load Spark/4.0.1-foss-2024a-Java-21

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1



STEP="${1:-ols}"

RUN_ID="${2:-phase2_v1}"

PHASE1_RUN="${3:-phase1_v1}"

case "$STEP" in ols|lasso|plots|all) ;; *) echo 'Step must be ols, lasso, plots, or all'; exit 2;; esac

for value in "$RUN_ID" "$PHASE1_RUN"; do

    [[ "$value" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run ID'; exit 2; }

done

PROJECT_DIR="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

INPUT_ROOT="/scratch/$USER/flight_project/$PHASE1_RUN/results"

if [[ "$STEP" != plots && ! -f "$INPUT_ROOT/DIAGNOSTICS_DONE" ]]; then

    SOURCE_ROOT="${PHASE1_RESULTS:-$PROJECT_DIR/phase1/results/$PHASE1_RUN}"

    [[ -f "$SOURCE_ROOT/DIAGNOSTICS_DONE" ]] || { echo "Completed Phase I results not found at $SOURCE_ROOT"; exit 1; }

    mkdir -p "$INPUT_ROOT"

    cp -r "$SOURCE_ROOT/." "$INPUT_ROOT/"

fi



WORK_ROOT="/scratch/$USER/flight_project/phase2/$RUN_ID"

ARCHIVE_ROOT="$SLURM_SUBMIT_DIR/results/$RUN_ID"

mkdir -p "$WORK_ROOT/results" "$ARCHIVE_ROOT"

if [[ ! -f "$WORK_ROOT/results/OLS_DONE" && -f "$ARCHIVE_ROOT/OLS_DONE" ]]; then

    cp -r "$ARCHIVE_ROOT/." "$WORK_ROOT/results/"

fi

export SPARK_LOCAL_DIRS="$WORK_ROOT/spark_tmp"

mkdir -p "$SPARK_LOCAL_DIRS"

echo "Job ID: $SLURM_JOB_ID; node: $SLURMD_NODENAME; cores: $SLURM_CPUS_PER_TASK"

echo "Step: $STEP; run: $RUN_ID; started: $(date)"

echo "Phase I input: $INPUT_ROOT"

echo "Results: $ARCHIVE_ROOT"

finish() {

    status=$?

    trap - EXIT

    cp -r "$WORK_ROOT/results/." "$ARCHIVE_ROOT/" || { echo 'Result archive copy failed'; exit 1; }

    echo "Finished: $(date); exit status: $status"

    exit "$status"

}

trap finish EXIT

if [[ "$STEP" == plots ]]; then

    python3 phase2.py --step plots --phase1 "$INPUT_ROOT" --output "$WORK_ROOT/results"

else

    spark-submit --master "local[$SLURM_CPUS_PER_TASK]" --driver-memory 48g phase2.py --step "$STEP" --phase1 "$INPUT_ROOT" --output "$WORK_ROOT/results" --grid "${LASSO_GRID:-0.01,0.1,1,10}" --folds "${CV_FOLDS:-3}"

fi



