"""Classify one handwritten digit image using a saved MNIST MLP checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageChops, ImageFilter

try:
    from .model import ManualMLP
except ImportError:  # Allows `python src/predict.py ...` from the project root.
    from model import ManualMLP


def _otsu_threshold(image: Image.Image) -> int:
    """Return an Otsu threshold for an 8-bit grayscale image."""
    histogram = image.histogram()
    total = sum(histogram)
    weighted_total = sum(value * count for value, count in enumerate(histogram))
    background_count = 0
    background_sum = 0
    best_score = -1.0
    best_threshold = 0
    for threshold, count in enumerate(histogram):
        background_count += count
        background_sum += threshold * count
        foreground_count = total - background_count
        if background_count == 0 or foreground_count == 0:
            continue
        mean_delta = background_sum / background_count - (weighted_total - background_sum) / foreground_count
        score = background_count * foreground_count * mean_delta * mean_delta
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return best_threshold


def preprocess_image(path: Path) -> torch.Tensor:
    """Convert one digit image to a centered MNIST-like tensor, including phone photos."""
    with Image.open(path) as opened:
        image = opened.convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    image = Image.alpha_composite(white, image).convert("L")
    if image.width < 1 or image.height < 1:
        raise ValueError("Input image has no pixels")

    # Correct uneven lighting by comparing each pixel with a blurred local
    # estimate of the paper/background. This suppresses paper texture and shadows.
    radius = max(8, min(32, min(image.size) // 12))
    background = image.filter(ImageFilter.GaussianBlur(radius=radius))
    light_background = sum(image.tobytes()) / (image.width * image.height) >= 127
    contrast = ImageChops.subtract(background, image) if light_background else ImageChops.subtract(image, background)
    threshold = max(12, _otsu_threshold(contrast))
    foreground = contrast.point(lambda value: 255 if value > threshold else 0)

    # For flat, clean scans local contrast can be weak; use a global Otsu mask.
    foreground_ratio = sum(foreground.histogram()[1:]) / (image.width * image.height)
    if foreground_ratio < 0.0005 or foreground_ratio > 0.30:
        threshold = _otsu_threshold(image)
        if light_background:
            foreground = image.point(lambda value: 255 if value <= threshold else 0)
        else:
            foreground = image.point(lambda value: 255 if value > threshold else 0)

    bounds = foreground.getbbox()
    if bounds is None:
        raise ValueError("No visible digit found; use a clear image with one dark or light digit")
    # The binary mask already has MNIST polarity: white ink on a black canvas.
    digit = foreground.crop(bounds)
    scale = 20.0 / max(digit.size)
    new_size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

    tensor = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8).clone()
    return tensor.reshape(1, 784).float().div_(255.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one digit from an image file")
    parser.add_argument("--image", required=True, type=Path, help="PNG, JPEG, BMP, or another Pillow-readable image")
    parser.add_argument("--model", type=Path, default=Path("artifacts/mnist_mlp.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.is_file():
        raise FileNotFoundError(f"Image file does not exist: {args.image}")
    if not args.model.is_file():
        raise FileNotFoundError(f"Model file does not exist: {args.model}; run src/train.py first")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")

    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    model = ManualMLP()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    image = preprocess_image(args.image).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(image), dim=1)[0]
    digit = int(probabilities.argmax())
    confidence = float(probabilities[digit])
    print(f"Predicted digit: {digit} (confidence {confidence:.2%})")
    print("Note: confidence is not a guarantee; unusual handwriting may be misclassified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
