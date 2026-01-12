#!/usr/bin/env python3
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine per-rock patch features into a single matrix + labels."
    )
    parser.add_argument("--input-root", required=True, help="Root directory of features.")
    parser.add_argument("--slice", required=True, help="Slice id (e.g., 100).")
    parser.add_argument(
        "--patch-size", required=True, help="Patch size label (e.g., 100x100)."
    )
    parser.add_argument(
        "--suffix",
        default="_GAP.txt",
        help="Feature file suffix (default: _GAP.txt).",
    )
    parser.add_argument(
        "--rocks",
        default=None,
        help="Comma-separated rock names. If omitted, uses all subdirs.",
    )
    parser.add_argument("--output-data", required=True, help="Combined data file.")
    parser.add_argument("--output-labels", required=True, help="Combined labels TSV.")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.input_root)
    if args.rocks:
        rocks = [r.strip() for r in args.rocks.split(",") if r.strip()]
    else:
        rocks = sorted([p.name for p in root.iterdir() if p.is_dir()])

    output_data = Path(args.output_data)
    output_labels = Path(args.output_labels)
    output_data.parent.mkdir(parents=True, exist_ok=True)
    output_labels.parent.mkdir(parents=True, exist_ok=True)

    with open(output_data, "w") as data_fh, open(output_labels, "w") as label_fh:
        for rock in rocks:
            feature_file = (
                root
                / rock
                / f"slice_{args.slice}_patch_size_{args.patch_size}{args.suffix}"
            )
            if not feature_file.exists():
                raise FileNotFoundError(f"Missing feature file: {feature_file}")
            with open(feature_file, "r") as fh:
                for idx, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    data_fh.write(line + "\n")
                    label_fh.write(
                        f"{rock}\t{args.slice}\t{args.patch_size}\t{idx}\n"
                    )


if __name__ == "__main__":
    main()
