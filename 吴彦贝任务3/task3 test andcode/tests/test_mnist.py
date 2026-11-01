"""Offline tests for IDX parsing, the hand-built model, and image preprocessing."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.nn import functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from mnist_data import parse_idx_images, parse_idx_labels
from model import ManualMLP
from predict import preprocess_image


class MnistTests(unittest.TestCase):
    def test_parse_idx_images_and_reject_bad_magic(self) -> None:
        raw = struct.pack(">IIII", 2051, 2, 2, 2) + bytes((0, 1, 2, 3, 4, 5, 6, 7))
        images = parse_idx_images(raw)
        self.assertEqual(tuple(images.shape), (2, 2, 2))
        self.assertEqual(images.flatten().tolist(), list(range(8)))
        with self.assertRaisesRegex(ValueError, "magic"):
            parse_idx_images(struct.pack(">IIII", 0, 1, 1, 1) + b"\x00")

    def test_parse_idx_labels_and_reject_truncation(self) -> None:
        labels = parse_idx_labels(struct.pack(">II", 2049, 3) + bytes((0, 4, 9)))
        self.assertEqual(labels.tolist(), [0, 4, 9])
        with self.assertRaisesRegex(ValueError, "expected"):
            parse_idx_labels(struct.pack(">II", 2049, 3) + bytes((0, 4)))

    def test_manual_model_forward_and_backward(self) -> None:
        model = ManualMLP()
        inputs = torch.rand(4, 784)
        targets = torch.tensor([0, 1, 2, 3])
        logits = model(inputs)
        self.assertEqual(tuple(logits.shape), (4, 10))
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(parameter.grad is not None for parameter in model.parameters()))

    def test_preprocess_centers_digit_on_mnist_canvas(self) -> None:
        with tempfile.TemporaryDirectory(dir=PROJECT_ROOT) as directory:
            path = Path(directory) / "digit.png"
            image = Image.new("RGB", (80, 60), "white")
            draw = ImageDraw.Draw(image)
            draw.line((35, 10, 35, 48), fill="black", width=6)
            image.save(path)
            tensor = preprocess_image(path)
        self.assertEqual(tuple(tensor.shape), (1, 784))
        self.assertTrue(float(tensor.max()) > 0.8)
        self.assertGreater(int(torch.count_nonzero(tensor)), 0)


if __name__ == "__main__":
    unittest.main()
