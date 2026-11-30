#!/bin/bash
# Load module pytorch-conda/2.8 before running this script on Delta.
set -euo pipefail
: "${IMPRINT_BASE:?Set IMPRINT_BASE to your Delta data directory}"
export IMPRINT_CONDA_ENV="${IMPRINT_CONDA_ENV:-$IMPRINT_BASE/conda/dnabert2}"
export HF_HOME="${HF_HOME:-$IMPRINT_BASE/hf_cache}"
if ! command -v conda >/dev/null 2>&1; then
    echo 'Run module load pytorch-conda/2.8 first.' >&2
    exit 1
fi
# Isolate the legacy Transformers/tokenizers stack from the shared module.
# Its Python may be too new for tokenizers 0.13; pin Python 3.11 explicitly.
if [[ ! -d "$IMPRINT_CONDA_ENV/conda-meta" ]]; then
    conda create --yes --prefix "$IMPRINT_CONDA_ENV" python=3.11 pip
fi
"$IMPRINT_CONDA_ENV/bin/python" - <<'PY'
import sys
if sys.version_info[:2] != (3, 11):
    raise SystemExit('Existing IMPRINT_CONDA_ENV is not Python 3.11; choose a new environment path.')
PY
"$IMPRINT_CONDA_ENV/bin/python" -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu126
"$IMPRINT_CONDA_ENV/bin/python" -m pip install 'transformers==4.29.2' 'huggingface_hub<1' 'numpy<2' einops sentencepiece 'accelerate==0.30.1' pyfaidx
"$IMPRINT_CONDA_ENV/bin/python" -m pip check
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 "$IMPRINT_CONDA_ENV/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download('zhihan1996/DNABERT-2-117M'))
PY
printf 'Setup complete. Activate before sbatch: conda activate "%s"\n' "$IMPRINT_CONDA_ENV"
