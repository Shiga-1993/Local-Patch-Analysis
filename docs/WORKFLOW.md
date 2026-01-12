# Workflow

This project has two related workflows:

1) Global image workflow (whole images -> CNN features -> USML).
2) Local patch workflow (split -> patch CNN features -> USML -> KDE -> overlay).

## 1) Global workflow (whole images)

### Step A: extract features (CPU)

```bash
python3 scripts/extract_features_densenet_gap.py \
  --input /path/to/images \
  --output results/global_features.txt \
  --device cpu
```

For grayscale images, add `--grayscale`.

### Step B: reduce dimensionality

```bash
python3 scripts/reduce_dimensionality.py \
  --input results/global_features.txt \
  --method tsne \
  --perplexity 30 \
  --output results/global_tsne.txt
```

The output format is:

```
index x y
```

If you have labels, provide a labels TSV and the output will match the local format:
`rock, slice, patch_size, original_row, x, y`.

## 2) Local patch workflow (split + KDE)

### Step A: split full slices into patches

```bash
python3 scripts/split_patches.py \
  --input /path/to/slice_100.png \
  --output-dir data/local_patches/BB \
  --grid 10 \
  --slice 100 \
  --resize 224
```

This generates files like:

```
slice_100_patch_1_resized_100x100.png
```

Note: the filename keeps the *original* patch size label (100x100), even if resized.

### Step B: extract patch CNN features (CPU)

```bash
python3 scripts/extract_features_densenet_gap.py \
  --input data/local_patches/BB \
  --output data/local_features/BB/slice_100_patch_size_100x100_GAP.txt \
  --grayscale \
  --device cpu
```

Repeat for each rock type.

### Step C: combine per-rock features

```bash
python3 scripts/combine_local_features.py \
  --input-root data/local_features \
  --slice 100 \
  --patch-size 100x100 \
  --output-data results/combined_features.txt \
  --output-labels results/combined_labels.tsv
```

### Step D: reduce to 2D (t-SNE or UMAP)

```bash
python3 scripts/reduce_dimensionality.py \
  --input results/combined_features.txt \
  --labels results/combined_labels.tsv \
  --method tsne \
  --perplexity 20 \
  --output results/reduced_data_tsne.txt
```

### Step E: KDE density selection and patch export

```bash
python3 scripts/kde_top_density.py \
  --input results/reduced_data_tsne.txt \
  --top-n 16 \
  --patch-root data/local_patches \
  --output-dir results/kde_output
```

### Step F: overlay KDE-selected patches on original image

```bash
python3 scripts/overlay_kde.py \
  --input results/kde_output/top_16_density_points_rock_BB.txt \
  --original /path/to/slice_100.png \
  --output results/kde_overlay_BB.png
```

## Sample workflow

The bundled sample data uses pre-cut patches. You can run:

```bash
python3 scripts/combine_local_features.py \
  --input-root data/sample_local/features \
  --slice 100 \
  --patch-size 100x100 \
  --output-data results/sample_local/combined_features.txt \
  --output-labels results/sample_local/combined_labels.tsv

python3 scripts/reduce_dimensionality.py \
  --input results/sample_local/combined_features.txt \
  --labels results/sample_local/combined_labels.tsv \
  --method tsne \
  --perplexity 10 \
  --output results/sample_local/reduced_data_tsne_sample.txt

python3 scripts/kde_top_density.py \
  --input results/sample_local/reduced_data_tsne_sample.txt \
  --top-n 8 \
  --patch-root data/sample_local/patches \
  --output-dir results/sample_local
```

To run the full CPU sample pipeline (including feature extraction), run:

```bash
scripts/run_sample_cpu.sh
```
