#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def parse_args():
    parser = argparse.ArgumentParser(description="Dimensionality reduction for feature vectors.")
    parser.add_argument("--input", required=True, help="Input feature matrix (space-separated).")
    parser.add_argument("--output", required=True, help="Output file for reduced data.")
    parser.add_argument("--labels", default=None, help="Optional labels TSV.")
    parser.add_argument(
        "--method",
        default="tsne",
        choices=["tsne", "umap", "pca"],
        help="Reduction method (default: tsne).",
    )
    parser.add_argument("--components", type=int, default=2, help="Output dimensions.")
    parser.add_argument(
        "--perplexity", type=int, default=30, help="t-SNE perplexity (default: 30)."
    )
    return parser.parse_args()


def load_features(path: Path):
    return np.loadtxt(path)


def load_labels(path: Path):
    return pd.read_csv(
        path, sep="\t", header=None, names=["rock", "slice", "patch_size", "original_row"]
    )


def reduce(features, method, components, perplexity):
    if method == "pca":
        reducer = PCA(n_components=components)
    elif method == "tsne":
        reducer = TSNE(n_components=components, perplexity=perplexity)
    elif method == "umap":
        try:
            import umap
        except ImportError as exc:
            raise SystemExit("umap-learn is required for UMAP.") from exc
        reducer = umap.UMAP(n_components=components)
    else:
        raise ValueError(f"Unknown method: {method}")
    return reducer.fit_transform(features)


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    features = load_features(input_path)
    reduced = reduce(features, args.method, args.components, args.perplexity)

    if args.labels:
        labels = load_labels(Path(args.labels))
        if len(labels) != len(reduced):
            raise SystemExit("Label count does not match feature rows.")
        with open(output_path, "w") as fh:
            for idx, row in labels.iterrows():
                x, y = reduced[idx, 0], reduced[idx, 1]
                fh.write(
                    f"{row.rock}, {row.slice}, {row.patch_size}, {row.original_row}, {x}, {y}\n"
                )
    else:
        with open(output_path, "w") as fh:
            for idx, vec in enumerate(reduced):
                fh.write(f"{idx} " + " ".join(map(str, vec)) + "\n")


if __name__ == "__main__":
    main()
