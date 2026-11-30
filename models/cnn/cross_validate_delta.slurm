#!/bin/bash
#SBATCH --job-name=cnn-dmr-folds
#SBATCH --partition=gpuA100x4
#SBATCH --array=0-9%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=cnn-folds-%A_%a.out
#SBATCH --error=cnn-folds-%A_%a.err
#SBATCH --export=ALL
set -euo pipefail
: "${IMPRINT_BASE:?Set IMPRINT_BASE to the directory containing processed/ and ref/}"
: "${SLURM_ARRAY_TASK_ID:?Submit this file with sbatch}"
# Activate the private environment prepared using pytorch-conda/2.8 before sbatch,
# just as for finetune_delta.slurm. No model download is needed for the CNN.
PYTHON_BIN="${PYTHON_BIN:-${IMPRINT_CONDA_ENV:-$IMPRINT_BASE/conda/dnabert2}/bin/python}"
cd "${SLURM_SUBMIT_DIR}"
export DEVICE=cuda PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
CV_OUT="${CV_OUT:-$IMPRINT_BASE/runs/cnn_cv_$SLURM_ARRAY_JOB_ID}"
fold=$((SLURM_ARRAY_TASK_ID % 5))
architecture=legacy
if (( SLURM_ARRAY_TASK_ID >= 5 )); then architecture=context; fi
srun --unbuffered "$PYTHON_BIN" -m models.cnn.cross_validate run \
    --out "$CV_OUT" --folds 5 --fold "$fold" --architecture "$architecture"
echo "Completed $architecture fold $fold in $CV_OUT"
