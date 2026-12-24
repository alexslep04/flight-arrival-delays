#!/bin/bash

#SBATCH --job-name=flight_phase1

#SBATCH --account=machine_learningii

#SBATCH --partition=normal_q

#SBATCH --nodes=1

#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=4

#SBATCH --mem=64G

#SBATCH --time=04:00:00

#SBATCH --output=phase1_%j.out

#SBATCH --error=phase1_%j.err



set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module reset

module load Spark/4.0.1-foss-2024a-Java-21



STEP="${1:-prepare}"

RUN_ID="${2:-phase1_v1}"

case "$STEP" in prepare|diagnostics|plots|all) ;; *) echo 'Step must be prepare, diagnostics, plots, or all'; exit 2;; esac

if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]]; then

    echo 'Run ID may contain letters, numbers, underscores, and hyphens only.'; exit 2

fi

export OMP_NUM_THREADS=1

export OPENBLAS_NUM_THREADS=1

export MKL_NUM_THREADS=1

WORK_ROOT="/scratch/$USER/flight_project/$RUN_ID"

ARCHIVE_ROOT="$SLURM_SUBMIT_DIR/results/$RUN_ID"

SOURCE_DATA="${FLIGHT_DATA:-$HOME/cs5644/flight_project/data/flights_weather_recent_24mo.parquet}"

export FLIGHT_SOURCE_PATH="$SOURCE_DATA"

mkdir -p "$WORK_ROOT" "$ARCHIVE_ROOT"

if [[ ! -d "$WORK_ROOT/results" && -d "$ARCHIVE_ROOT/prepared" ]]; then

    mkdir -p "$WORK_ROOT/results"

    cp -r "$ARCHIVE_ROOT/." "$WORK_ROOT/results/"

fi

mkdir -p "$WORK_ROOT/results"

if [[ "$STEP" == prepare || "$STEP" == all ]]; then

    cp "$SOURCE_DATA" "$WORK_ROOT/input.parquet"

fi

export SPARK_LOCAL_DIRS="$WORK_ROOT/spark_tmp"

mkdir -p "$SPARK_LOCAL_DIRS"

echo "Job ID: $SLURM_JOB_ID"

echo "Node: $SLURMD_NODENAME"

echo "Step: $STEP; run: $RUN_ID; cores: $SLURM_CPUS_PER_TASK"

echo "Started: $(date)"

echo "Scratch results: $WORK_ROOT/results"

echo "Archived results: $ARCHIVE_ROOT"

finish() {

    status=$?

    trap - EXIT

    # Copy once at the end for persistence; Spark computation stays on scratch.

    cp -r "$WORK_ROOT/results/." "$ARCHIVE_ROOT/" || { echo 'Result archive copy failed'; exit 1; }

    echo "Finished: $(date); exit status: $status"

    exit "$status"

}

trap finish EXIT

if [[ "$STEP" == plots ]]; then

    python3 phase1.py --step plots --output "$WORK_ROOT/results"

else

    spark-submit --master "local[$SLURM_CPUS_PER_TASK]" --driver-memory 48g phase1.py --step "$STEP" --data "$WORK_ROOT/input.parquet" --output "$WORK_ROOT/results"

fi

