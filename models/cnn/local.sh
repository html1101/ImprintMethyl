# Train CNN model locally

export IMPRINT_BASE="$PWD/genetic_data"
export HIDDEN_SIZE=32
export LOW_METHYLATION_WEIGHT=2
export CV_OUT="$IMPRINT_BASE/runs/cnn_weight2_cv_01"

for fold in 0 1 2 3 4; do
    DEVICE=cpu python -u -m models.cnn.cross_validate run \
        --out "$CV_OUT" \
        --fold "$fold" --folds 5 || break
done

python -m models.cnn.cross_validate summarize \
    --out "$CV_OUT" --folds 5
