# Data layout

## Local patch sample

```
data/sample_local/
  patches/
    BB/
    Leopard/
  features/
    BB/
      slice_100_patch_size_100x100_GAP.txt
    Leopard/
      slice_100_patch_size_100x100_GAP.txt
```

- `patches/` contains 20 patch images each for BB and Leopard, taken from slice 100.
- `features/` contains the first 20 feature vectors (DenseNet161 + GAP) for slice 100.
- Patch filenames follow:

```
slice_<slice>_patch_<patch_id>_resized_<patch_size>.png
```

## Global sample

```
results/sample_global/
  combined_tsne_results.txt
  Kirby_2d25um_grayscale_png_tsne_results.txt
  Leopard_2d25um_grayscale_png_tsne_results.txt
  Parker_2d25um_grayscale_png_tsne_results.txt
  test.png
  plot.py
```

These are precomputed global t-SNE results used for quick checks and plotting.

## Reduced data format

Local reduction outputs are stored as:

```
rock, slice, patch_size, original_row, x, y
```

Example:

```
BB, 100, 100x100, 1, -34.236362, 24.155972
```

## CPU sample run outputs

If you run `scripts/run_sample_cpu.sh`, outputs are created under:

```
results/sample_local/sample_run_cpu/
```
