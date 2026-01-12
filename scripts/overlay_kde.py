#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Overlay patch selections on original image.")
    parser.add_argument("--input", required=True, help="Density points CSV (with patch info).")
    parser.add_argument("--original", required=True, help="Original image path.")
    parser.add_argument("--output", required=True, help="Output image path.")
    parser.add_argument(
        "--alpha", type=int, default=150, help="Overlay alpha (0-255)."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data = pd.read_csv(args.input)
    original = Image.open(args.original).convert("RGBA")
    overlay = Image.new("RGBA", original.size, (0, 0, 0, 0))

    for _, row in data.iterrows():
        patch_size = int(str(row["patch_size"]).split("x")[0])
        patch_id = int(row["original_row"]) - 1
        patches_per_row = original.size[0] // patch_size
        row_idx = patch_id // patches_per_row
        col_idx = patch_id % patches_per_row
        left = col_idx * patch_size
        upper = row_idx * patch_size
        right = left + patch_size
        lower = upper + patch_size

        overlay_patch = Image.new(
            "RGBA", (patch_size, patch_size), (255, 0, 0, args.alpha)
        )
        overlay.paste(overlay_patch, (left, upper), overlay_patch)

    blended = Image.alpha_composite(original, overlay)
    blended.save(args.output)


if __name__ == "__main__":
    main()
