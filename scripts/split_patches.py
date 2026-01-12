#!/usr/bin/env python3
import argparse
from pathlib import Path

from PIL import Image


def parse_args():
    parser = argparse.ArgumentParser(description="Split an image into grid patches.")
    parser.add_argument("--input", required=True, help="Input image path.")
    parser.add_argument("--output-dir", required=True, help="Output directory.")
    parser.add_argument("--grid", type=int, default=10, help="Grid size (N x N).")
    parser.add_argument(
        "--slice", default="000", help="Slice id used in output file names."
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=None,
        help="Optional resize size for saved patches (square).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(input_path).convert("L")
    width, height = image.size
    grid = args.grid
    patch_w = width // grid
    patch_h = height // grid
    label_size = f"{patch_w}x{patch_h}"

    manifest_path = output_dir / "patch_manifest.tsv"
    with open(manifest_path, "w") as manifest:
        manifest.write("patch_id\trow\tcol\tleft\tupper\tright\tlower\tfile\n")
        patch_id = 1
        for row in range(grid):
            for col in range(grid):
                left = col * patch_w
                upper = row * patch_h
                right = left + patch_w
                lower = upper + patch_h
                patch = image.crop((left, upper, right, lower))
                if args.resize:
                    patch = patch.resize((args.resize, args.resize))
                filename = (
                    f"slice_{args.slice}_patch_{patch_id}_resized_{label_size}.png"
                )
                out_path = output_dir / filename
                patch.save(out_path)
                manifest.write(
                    f"{patch_id}\t{row}\t{col}\t{left}\t{upper}\t{right}\t{lower}\t{out_path.as_posix()}\n"
                )
                patch_id += 1


if __name__ == "__main__":
    main()
