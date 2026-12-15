#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

TRIALS=20
START=0
EXPS=31 
STEPS=100
SEED=1

NOISE_LEVELS=(X_0g X_2_5pct X_5pct)
TRAIN_SIZES=(10 20 30)

echo "=== Generating M20 benchmark data ==="
python data/M20/generate_M20_data.py \
    --start "$START" \
    --trials "$TRIALS" \
    --exps "$EXPS" \
    --steps "$STEPS" \
    --seed "$SEED"

for size in "${TRAIN_SIZES[@]}"; do
    echo "=== Running ChemSINDy-int with ${size} training experiments ==="
    for noise in "${NOISE_LEVELS[@]}"; do
        python M20_CRNN_vs_ChemSINDy/M20_chemsindy.py \
            --start "$START" \
            --trials "$TRIALS" \
            --noise "$noise" \
            --method int \
            --train_exps "$size" \
            --out_dir "M20_CRNN_vs_ChemSINDy/results/chemsindy_train${size}"
    done
done

for size in "${TRAIN_SIZES[@]}"; do
    echo "=== Running CRNN with ${size} training experiments ==="
    for noise in "${NOISE_LEVELS[@]}"; do
        julia M20_CRNN_vs_ChemSINDy/M20_crnn.jl \
            --start "$START" \
            --trials "$TRIALS" \
            --noise "$noise" \
            --train_exps "$size" \
            --out_dir "M20_CRNN_vs_ChemSINDy/results/crnn_train${size}"
    done
done

echo "=== All runs completed ==="