#!/bin/bash

#SBATCH --job-name=flight_phase3

#SBATCH --account=machine_learningii

#SBATCH --partition=normal_q

#SBATCH --nodes=1

#SBATCH --ntasks-per-node=1

#SBATCH --cpus-per-task=16

#SBATCH --mem=64G

#SBATCH --time=12:00:00

#SBATCH --output=phase3_%j.out

#SBATCH --error=phase3_%j.err



set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module reset

module load Spark/4.0.1-foss-2024a-Java-21

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1



STEP="${1:-prepare}"

RUN_ID="${2:-phase3_v2}"

PHASE1_RUN="${3:-phase1_v1}"

case "$STEP" in prepare|lr|dt|rf|gbt|mlp|plots) ;; *) echo 'Step must be prepare, lr, dt, rf, gbt, mlp, or plots'; exit 2;; esac

for value in "$RUN_ID" "$PHASE1_RUN"; do

    [[ "$value" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Invalid run ID'; exit 2; }

done

PROJECT_DIR="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"

INPUT_ROOT="${PHASE1_RESULTS:-/scratch/$USER/flight_project/$PHASE1_RUN/results}"

if [[ ! -f "$INPUT_ROOT/DIAGNOSTICS_DONE" ]]; then

    INPUT_ROOT="${PHASE1_RESULTS:-$PROJECT_DIR/phase1/results/$PHASE1_RUN}"

fi

if [[ "$STEP" != plots && ! -f "$INPUT_ROOT/DIAGNOSTICS_DONE" ]]; then

    echo "Completed Phase I results not found at $INPUT_ROOT"

    exit 1

fi



WORK_ROOT="/scratch/$USER/flight_project/phase3/$RUN_ID"

ARCHIVE_ROOT="$SLURM_SUBMIT_DIR/results/$RUN_ID"

ROOT="$WORK_ROOT/results"

mkdir -p "$ROOT" "$ARCHIVE_ROOT" "$WORK_ROOT/locks"

# Models write separate folders, so different model jobs can run concurrently.

if ! mkdir "$WORK_ROOT/locks/$STEP" 2>/dev/null; then

    echo "Another $STEP job holds the run lock: $WORK_ROOT/locks/$STEP"

    exit 1

fi

finish() {

    status=$?

    trap - EXIT

    if [[ "$STEP" == prepare ]]; then

        for item in prepared tables preparation.json PREPARE_DONE; do

            if [[ -e "$ROOT/$item" ]]; then

                cp -r "$ROOT/$item" "$ARCHIVE_ROOT/" || status=1

            fi

        done

    elif [[ "$STEP" == plots ]]; then

        for item in tables figures comparison.json; do

            if [[ -e "$ROOT/$item" ]]; then

                cp -r "$ROOT/$item" "$ARCHIVE_ROOT/" || status=1

            fi

        done

    elif [[ -d "$ROOT/$STEP" ]]; then

        mkdir -p "$ARCHIVE_ROOT/$STEP"

        cp -r "$ROOT/$STEP/." "$ARCHIVE_ROOT/$STEP/" || status=1

    fi

    if [[ -d "$ROOT/runs" ]]; then

        mkdir -p "$ARCHIVE_ROOT/runs"

        cp "$ROOT/runs/${STEP}_${SLURM_JOB_ID}.json" "$ARCHIVE_ROOT/runs/" 2>/dev/null || true

    fi

    rmdir "$WORK_ROOT/locks/$STEP" || true

    echo "Finished: $(date); exit status: $status"

    exit "$status"

}

trap finish EXIT

trap 'exit 130' INT

trap 'exit 143' TERM



if [[ "$STEP" != prepare && ! -f "$ROOT/PREPARE_DONE" && -f "$ARCHIVE_ROOT/PREPARE_DONE" ]]; then

    cp -r "$ARCHIVE_ROOT/prepared" "$ROOT/"

    cp "$ARCHIVE_ROOT/preparation.json" "$ARCHIVE_ROOT/PREPARE_DONE" "$ROOT/"

    mkdir -p "$ROOT/tables"

    cp "$ARCHIVE_ROOT/tables/cv_fold_counts.csv" "$ROOT/tables/"

fi

if [[ "$STEP" == plots ]]; then

    for model in lr dt rf gbt mlp; do

        if [[ ! -f "$ROOT/$model/DONE" && -f "$ARCHIVE_ROOT/$model/DONE" ]]; then

            cp -r "$ARCHIVE_ROOT/$model" "$ROOT/"

        fi

    done

elif [[ "$STEP" != prepare && -f "$ARCHIVE_ROOT/$STEP/DONE" ]]; then

    echo "$STEP already completed for $RUN_ID; choose a new run ID to rerun."

    exit 1

elif [[ "$STEP" == prepare && -f "$ARCHIVE_ROOT/PREPARE_DONE" ]]; then

    echo "Preparation already completed for $RUN_ID."

    exit 1

fi



export SPARK_LOCAL_DIRS="$WORK_ROOT/spark_tmp_$SLURM_JOB_ID"

mkdir -p "$SPARK_LOCAL_DIRS"

echo "Job ID: $SLURM_JOB_ID; node: $SLURMD_NODENAME; cores: $SLURM_CPUS_PER_TASK"

echo "Step: $STEP; run: $RUN_ID; started: $(date)"

echo "Phase I input: $INPUT_ROOT"

echo "Results: $ARCHIVE_ROOT"

if [[ "$STEP" == plots ]]; then

    python3 phase3.py --step plots --phase1 "$INPUT_ROOT" --output "$ROOT"

else

    spark-submit --master "local[$SLURM_CPUS_PER_TASK]" --driver-memory 48g phase3.py --step "$STEP" --phase1 "$INPUT_ROOT" --output "$ROOT" --folds "${CV_FOLDS:-3}"

fi


