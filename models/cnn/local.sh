#!/bin/bash
# Run from the repository root. Use FOLD=0 for one diagnostic fold.
set -euo pipefail
export IMPRINT_BASE="${IMPRINT_BASE:-$PWD/genetic_data}"
export DEVICE="${DEVICE:-cpu}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export HIDDEN_SIZE="${HIDDEN_SIZE:-32}"
export HEAD_WIDTH=256 HEAD_DROPOUT=0 CNN_POOLING=global_max
export WEIGHT_DECAY=.01 EPOCHS="${EPOCHS:-1}" SEED="${SEED:-0}"
case "${PROTOCOL:-repaired}" in
  repaired)
    export VALIDATION=1 BALANCE_DIRECTION=1 VAL_SCORE=balanced
    export SELECT_AFTER=.1 STOP_AFTER=.5 PATIENCE=5
    # A matched fold-0 ablation improved reciprocal-contrast metrics at .25.
    # Keep this overrideable while the effect is checked across all DMR folds.
    export CONTRAST_WEIGHT="${CONTRAST_WEIGHT:-0.25}"
    export LOW_METHYLATION_WEIGHT="${LOW_METHYLATION_WEIGHT:-2}"
    export CV_OUT="${CV_OUT:-$IMPRINT_BASE/runs/cnn_repaired_local_01}"
    ;;
  previous)
    # Historical full-budget, unweighted 32-channel protocol. No inner selection.
    export VALIDATION=0 BALANCE_DIRECTION=0 LOW_METHYLATION_WEIGHT=1 CONTRAST_WEIGHT=0
    export CV_OUT="${CV_OUT:-$IMPRINT_BASE/runs/cnn_previous_local_01}"
    ;;
  *) echo 'PROTOCOL must be repaired or previous' >&2; exit 2 ;;
esac
PYTHON_BIN="${PYTHON_BIN:-$PWD/.venv/bin/python}"
if [[ -n "${FOLD:-}" ]]; then
    "$PYTHON_BIN" -u -m models.cnn.cross_validate run --out "$CV_OUT" --fold "$FOLD" --folds 5
else
    for fold in 0 1 2 3 4; do
        "$PYTHON_BIN" -u -m models.cnn.cross_validate run --out "$CV_OUT" --fold "$fold" --folds 5
    done
    "$PYTHON_BIN" -m models.cnn.cross_validate summarize --out "$CV_OUT" --folds 5
fi
