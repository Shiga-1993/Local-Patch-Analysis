#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract DenseNet-161 GAP features from images."
    )
    parser.add_argument("--input", required=True, help="Image file or directory.")
    parser.add_argument("--output", required=True, help="Output feature file.")
    parser.add_argument(
        "--label-output",
        default=None,
        help="Optional label output (one line per image: index\tpath).",
    )
    parser.add_argument(
        "--grayscale",
        action="store_true",
        help="Treat input as grayscale and expand to 3 channels.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device selection (default: auto).",
    )
    return parser.parse_args()


def list_images(input_path: Path):
    if input_path.is_file():
        return [input_path]
    images = [p for p in input_path.iterdir() if p.suffix.lower() in SUPPORTED_EXTS]
    return sorted(images)


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    images = list_images(input_path)
    if not images:
        raise SystemExit(f"No images found in {input_path}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model = models.densenet161(weights=models.DenseNet161_Weights.DEFAULT).to(device)
    model.eval()
    features_extractor = nn.Sequential(*list(model.features.children()))

    if args.grayscale:
        preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        convert_mode = "L"
    else:
        preprocess = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        convert_mode = "RGB"

    label_fh = None
    if args.label_output:
        label_fh = open(args.label_output, "w")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as out_f:
        for idx, image_path in enumerate(images, start=1):
            img = Image.open(image_path).convert(convert_mode)
            input_tensor = preprocess(img).unsqueeze(0).to(device)
            with torch.no_grad():
                feature = features_extractor(input_tensor)
                feature = nn.functional.adaptive_avg_pool2d(feature, (1, 1))
                feature = torch.flatten(feature, 1)
            feature_np = feature.cpu().numpy().flatten()
            out_f.write(" ".join(map(str, feature_np)) + "\n")
            if label_fh:
                label_fh.write(f"{idx}\t{image_path.as_posix()}\n")

    if label_fh:
        label_fh.close()


if __name__ == "__main__":
    main()
