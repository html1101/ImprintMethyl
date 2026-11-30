#!/bin/bash
# NCSA Delta (not DeltaAI): submit from the repository root.
# Load pytorch-conda/2.8, run setup_delta.sh once, and activate the private env before sbatch.
# sbatch --account=YOUR_DELTA_GPU_ACCOUNT models/dnabert2/finetune_delta.slurm
# Override resource requests with sbatch options; training knobs are environment variables.
#SBATCH --job-name=imprint-abc
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=imprint-abc-%j.out
#SBATCH --error=imprint-abc-%j.err
#SBATCH --export=ALL

set -euo pipefail

: "${SLURM_JOB_ID:?Submit this script using sbatch}"
: "${IMPRINT_BASE:?Set IMPRINT_BASE to your Delta data directory before submission}"
export IMPRINT_BASE
export IMPRINT_CONDA_ENV="${IMPRINT_CONDA_ENV:-$IMPRINT_BASE/conda/dnabert2}"
PYTHON_BIN="${PYTHON_BIN:-$IMPRINT_CONDA_ENV/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Python missing: $PYTHON_BIN. Run setup_delta.sh or set PYTHON_BIN to an absolute environment Python path." >&2
    exit 1
fi
export IMPRINT_CODE_DIR="${IMPRINT_CODE_DIR:-${SLURM_SUBMIT_DIR}/models/dnabert2}"
export OUT="${OUT:-${IMPRINT_BASE}/runs/delta_${SLURM_JOB_ID}}"
export HF_HOME="${HF_HOME:-${IMPRINT_BASE}/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# Inherit the submitted module/Conda environment; do not reactivate in the batch job.
export FASTA_129="${FASTA_129:-$IMPRINT_BASE/ref/mm9_129S1_SvImJ.fa}"
export FASTA_CAST="${FASTA_CAST:-$IMPRINT_BASE/ref/mm9_CAST_EiJ.fa}"
for input in \
    "$IMPRINT_BASE/processed/processed.zip" \
    "$FASTA_129" \
    "$FASTA_CAST" \
    "$IMPRINT_BASE/ref/xie2012_imprinted_dmrs_mm9.csv" \
    "$IMPRINT_CODE_DIR/finetune.py" \
    "$IMPRINT_CODE_DIR/backend.py" \
    "$IMPRINT_CODE_DIR/../common/training.py" \
    "$IMPRINT_CODE_DIR/../common/imprinting.py" \
    "$IMPRINT_CODE_DIR/../common/evaluation.py" \
    "$IMPRINT_CODE_DIR/../common/monitoring.py" \
    "$IMPRINT_CODE_DIR/../common/regions.py"; do
    if [[ ! -r "$input" ]]; then
        echo "Missing or unreadable input: $input" >&2
        exit 1
    fi
done
if [[ ! -d "$HF_HOME" ]]; then
    echo "Model cache missing: $HF_HOME. Download DNABERT-2 before submission (see README)." >&2
    exit 1
fi
mkdir -p "$OUT"
echo "Job $SLURM_JOB_ID on $(hostname); output: $OUT"
echo "Python: $PYTHON_BIN"
nvidia-smi --query-gpu=name,memory.total --format=csv
"$PYTHON_BIN" - <<'PY'
import torch
import transformers

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable; submit from a CUDA-enabled PyTorch environment.")
if not torch.cuda.is_bf16_supported():
    raise SystemExit("The training pipeline requires a GPU with bf16 support.")
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda,
      "Transformers", transformers.__version__, flush=True)
PY

# A, B, and C run sequentially on the same GPU with the existing training defaults.
srun --unbuffered "$PYTHON_BIN" "$IMPRINT_CODE_DIR/finetune.py"
echo "Completed: $OUT/metrics.json"
