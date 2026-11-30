#!/bin/bash
# Submit from the repository root with --account=YOUR_DELTA_GPU_ACCOUNT.
# Reuse the prepared private environment from models/dnabert2/setup_delta.sh.
#SBATCH --job-name=cnn-imprint-abc
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=cnn-imprint-abc-%j.out
#SBATCH --error=cnn-imprint-abc-%j.err
#SBATCH --export=ALL
set -euo pipefail
: "${SLURM_JOB_ID:?Submit using sbatch}"
: "${IMPRINT_BASE:?Set IMPRINT_BASE to the directory containing processed/ and ref/}"
export IMPRINT_CONDA_ENV="${IMPRINT_CONDA_ENV:-$IMPRINT_BASE/conda/dnabert2}"
PYTHON_BIN="${PYTHON_BIN:-$IMPRINT_CONDA_ENV/bin/python}"
export IMPRINT_CODE_DIR="${IMPRINT_CODE_DIR:-$SLURM_SUBMIT_DIR/models/cnn}"
export OUT="${OUT:-$IMPRINT_BASE/runs/cnn_delta_$SLURM_JOB_ID}"
export DEVICE=cuda
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# Inherit activated environment; CNN needs torch and pyfaidx, not HF weights.
for input in "$PYTHON_BIN" "$IMPRINT_CODE_DIR/finetune.py" "$IMPRINT_CODE_DIR/model.py" \
    "$IMPRINT_CODE_DIR/../common/training.py" "$IMPRINT_CODE_DIR/../common/regions.py" \
    "$IMPRINT_CODE_DIR/../common/imprinting.py" "$IMPRINT_CODE_DIR/../common/evaluation.py" \
    "$IMPRINT_CODE_DIR/../common/monitoring.py" \
    "$IMPRINT_BASE/processed/processed.zip" "$IMPRINT_BASE/ref/xie2012_imprinted_dmrs_mm9.csv" \
    "${FASTA_129:-$IMPRINT_BASE/ref/mm9_129S1_SvImJ.fa}" \
    "${FASTA_CAST:-$IMPRINT_BASE/ref/mm9_CAST_EiJ.fa}"; do
    if [[ ! -r "$input" ]]; then
        echo "Missing or unreadable input: $input" >&2
        exit 1
    fi
done
srun --unbuffered "$PYTHON_BIN" "$IMPRINT_CODE_DIR/finetune.py"
echo "Completed: $OUT/metrics.json"
