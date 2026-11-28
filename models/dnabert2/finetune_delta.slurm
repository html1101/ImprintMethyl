#!/bin/bash
# NCSA Delta (not DeltaAI): submit from the repository root.
# Activate your CUDA-enabled dnabert2 environment before sbatch.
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
export IMPRINT_CODE_DIR="${IMPRINT_CODE_DIR:-${SLURM_SUBMIT_DIR}/models/dnabert2}"
export OUT="${OUT:-${IMPRINT_BASE}/runs/delta_${SLURM_JOB_ID}}"
export HF_HOME="${HF_HOME:-${IMPRINT_BASE}/hf_cache}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

# Do not reset modules or reactivate Conda here: retain the submitted environment.
for input in \
    "$IMPRINT_BASE/processed/processed.zip" \
    "$IMPRINT_BASE/ref/chromFa.tar.gz" \
    "$IMPRINT_BASE/ref/xie2012_imprinted_dmrs_mm9.csv" \
    "$IMPRINT_CODE_DIR/finetune.py" \
    "$IMPRINT_CODE_DIR/imprinting.py" \
    "$IMPRINT_CODE_DIR/evaluation.py"; do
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
command -v python
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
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
srun --unbuffered python "$IMPRINT_CODE_DIR/finetune.py"
echo "Completed: $OUT/metrics.json"
