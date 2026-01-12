#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

OUT_DIR="$ROOT/results/sample_local/sample_run_cpu"
mkdir -p "$OUT_DIR/BB" "$OUT_DIR/Leopard"

python3 "$ROOT/scripts/extract_features_densenet_gap.py" \
  --input "$ROOT/data/sample_local/patches/BB" \
  --output "$OUT_DIR/BB/slice_100_patch_size_100x100_GAP.txt" \
  --grayscale \
  --device cpu

python3 "$ROOT/scripts/extract_features_densenet_gap.py" \
  --input "$ROOT/data/sample_local/patches/Leopard" \
  --output "$OUT_DIR/Leopard/slice_100_patch_size_100x100_GAP.txt" \
  --grayscale \
  --device cpu

python3 "$ROOT/scripts/combine_local_features.py" \
  --input-root "$OUT_DIR" \
  --rocks BB,Leopard \
  --slice 100 \
  --patch-size 100x100 \
  --output-data "$OUT_DIR/combined_features.txt" \
  --output-labels "$OUT_DIR/combined_labels.tsv"

python3 "$ROOT/scripts/reduce_dimensionality.py" \
  --input "$OUT_DIR/combined_features.txt" \
  --labels "$OUT_DIR/combined_labels.tsv" \
  --method tsne \
  --perplexity 10 \
  --output "$OUT_DIR/reduced_data_tsne.txt"

python3 "$ROOT/scripts/kde_top_density.py" \
  --input "$OUT_DIR/reduced_data_tsne.txt" \
  --top-n 8 \
  --patch-root "$ROOT/data/sample_local/patches" \
  --output-dir "$OUT_DIR/kde"

echo "Sample CPU workflow completed: $OUT_DIR"
