# DigitalRock CNN + USML Workflow (Export)

This folder packages the core scripts, workflow docs, and small sample data/results for
pretrained CNN feature extraction + unsupervised dimensionality reduction, including
local patch analysis and KDE-based selection.

## What's included

- `scripts/`: minimal, portable scripts for feature extraction, patch splitting,
  dimensionality reduction, KDE selection, and overlay visualization.
- `docs/`: full workflow steps and data conventions.
- `data/`: small sample patches + feature vectors for local patch analysis.
- `results/`: sample reduced embeddings and KDE outputs, plus a small global t-SNE example.

## Quickstart (sample local patch workflow)

```bash
python3 -m pip install -r requirements.txt -r requirements-torch-cpu.txt

# 1) Combine local features (sample data)
python3 scripts/combine_local_features.py \
  --input-root data/sample_local/features \
  --slice 100 \
  --patch-size 100x100 \
  --output-data results/sample_local/combined_features.txt \
  --output-labels results/sample_local/combined_labels.tsv

# 2) Reduce to 2D (t-SNE)
python3 scripts/reduce_dimensionality.py \
  --input results/sample_local/combined_features.txt \
  --labels results/sample_local/combined_labels.tsv \
  --method tsne \
  --perplexity 10 \
  --output results/sample_local/reduced_data_tsne_sample.txt

# 3) KDE top points and copy patch images
python3 scripts/kde_top_density.py \
  --input results/sample_local/reduced_data_tsne_sample.txt \
  --top-n 8 \
  --patch-root data/sample_local/patches \
  --output-dir results/sample_local
```

Note: `requirements-torch-cpu.txt` uses `--extra-index-url` so PyPI packages
are still resolved while pulling CPU-only `torch/torchvision`.

To run the full CPU sample workflow (including feature extraction), use:

```bash
scripts/run_sample_cpu.sh
```

See `docs/WORKFLOW.md` for the full end-to-end workflow (global + local).

## Notes

- Pretrained weights download on first run if not cached.
- Sample data is intentionally small for fast sanity checks.
- Full datasets (1000x1000 slices) are not bundled here.
# Local-Patch-Analysis
