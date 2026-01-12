#!/usr/bin/env python3
import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def parse_args():
    parser = argparse.ArgumentParser(description="Select top density points by KDE.")
    parser.add_argument("--input", required=True, help="Reduced data file.")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    parser.add_argument("--top-n", type=int, default=None, help="Top N points per rock.")
    parser.add_argument(
        "--top-percent",
        type=float,
        default=None,
        help="Top percent per rock (e.g., 10 for 10%%).",
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=0.5,
        help="KDE bandwidth (default: 0.5).",
    )
    parser.add_argument(
        "--patch-root",
        default=None,
        help="Optional patch root for copying images (root/rock/*.png).",
    )
    return parser.parse_args()


def load_reduced(path: Path):
    data = pd.read_csv(
        path,
        header=None,
        names=["rock", "slice", "patch_size", "original_row", "x", "y"],
        sep=",",
    )
    for col in ["rock", "slice", "patch_size", "original_row"]:
        data[col] = data[col].astype(str).str.strip()
    data["x"] = data["x"].astype(float)
    data["y"] = data["y"].astype(float)
    return data


def main():
    args = parse_args()
    if (args.top_n is None) == (args.top_percent is None):
        raise SystemExit("Specify exactly one of --top-n or --top-percent.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = load_reduced(Path(args.input))

    for rock in sorted(data["rock"].unique()):
        rock_data = data[data["rock"] == rock].copy()
        xy = np.vstack([rock_data["x"], rock_data["y"]])
        kde = gaussian_kde(xy, bw_method=args.bandwidth)
        rock_data["density"] = kde(xy)
        rock_data = rock_data.sort_values(by="density", ascending=False)

        if args.top_n is not None:
            selected = rock_data.head(args.top_n)
            suffix = f"top_{args.top_n}"
        else:
            count = max(1, int(len(rock_data) * (args.top_percent / 100.0)))
            selected = rock_data.head(count)
            suffix = f"top_{int(args.top_percent)}_percent"

        output_file = output_dir / f"{suffix}_density_points_rock_{rock}.txt"
        selected.drop(columns=["density"]).to_csv(
            output_file, index=False, header=True
        )

        if args.patch_root:
            patch_root = Path(args.patch_root) / rock
            target_dir = output_dir / f"selected_images_rock_{rock}"
            target_dir.mkdir(parents=True, exist_ok=True)
            for _, row in selected.iterrows():
                patch_size = row["patch_size"].strip()
                patch_id = row["original_row"].strip()
                slice_id = row["slice"].strip()
                filename = (
                    f"slice_{slice_id}_patch_{patch_id}_resized_{patch_size}.png"
                )
                source = patch_root / filename
                if source.exists():
                    shutil.copy(source, target_dir / filename)


if __name__ == "__main__":
    main()
