#!/bin/bash
#SBATCH --job-name=cnn-matched
#SBATCH --partition=gpuA100x4
#SBATCH --array=0-14%2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=cnn-matched-%A_%a.out
#SBATCH --error=cnn-matched-%A_%a.err
set -euo pipefail
module load pytorch-conda/2.8
: "${IMPRINT_BASE:?Set IMPRINT_BASE to the directory containing processed/ and ref/}"
: "${EXPERIMENT_OUT:?Set a fresh shared experiment root}"
: "${VARIANT:?Set VARIANT, e.g. reference or weight2}"
cd "$SLURM_SUBMIT_DIR"
PYTHON_BIN="${PYTHON_BIN:-${IMPRINT_CONDA_ENV:-$IMPRINT_BASE/conda/dnabert2}/bin/python}"
export DEVICE=cuda PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# One variant: five folds x three seeds. All tasks must receive identical data
# settings. Each task trains A/B/C; no jobs are submitted by this script itself.
fold=$((SLURM_ARRAY_TASK_ID % 5))
seed=$((SLURM_ARRAY_TASK_ID / 5))
srun --unbuffered "$PYTHON_BIN" -m models.cnn.experiments run \
    --out "$EXPERIMENT_OUT" --variant "$VARIANT" --fold "$fold" --seed "$seed" \
    --width "${EXPERIMENT_WIDTH:-64}" --epochs "${EXPERIMENT_EPOCHS:-1}"
