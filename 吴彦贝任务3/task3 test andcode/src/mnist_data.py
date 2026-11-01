"""Download and read the public MNIST IDX data without torchvision."""

from __future__ import annotations

import gzip
import hashlib
import struct
import urllib.error
import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset


FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_mnist(raw_dir: Path) -> None:
    """Download the four compressed IDX files and check their published MD5s."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected_md5 in FILES.items():
        destination = raw_dir / filename
        if destination.exists() and _md5(destination) == expected_md5:
            continue
        destination.unlink(missing_ok=True)
        errors: list[str] = []
        for mirror in MIRRORS:
            temporary = destination.with_suffix(destination.suffix + ".part")
            try:
                request = urllib.request.Request(
                    mirror + filename,
                    headers={"User-Agent": "mnist-digit-recognition/1.0"},
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    temporary.write_bytes(response.read())
                actual_md5 = _md5(temporary)
                if actual_md5 != expected_md5:
                    raise ValueError(
                        f"MD5 mismatch for {filename}: expected {expected_md5}, got {actual_md5}"
                    )
                temporary.replace(destination)
                break
            except (OSError, urllib.error.URLError, ValueError) as error:
                errors.append(f"{mirror}: {error}")
                temporary.unlink(missing_ok=True)
        else:
            raise RuntimeError(
                f"Could not download {filename}. Check your network and try again.\n"
                + "\n".join(errors)
            )
        print(f"Verified {filename}")


def parse_idx_images(raw: bytes) -> torch.Tensor:
    """Parse an uncompressed IDX image payload into a uint8 [N, H, W] tensor."""
    if len(raw) < 16:
        raise ValueError("IDX image file is shorter than its 16-byte header")
    magic, count, rows, columns = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"Invalid IDX image magic number: {magic}")
    expected = count * rows * columns
    if len(raw) != 16 + expected:
        raise ValueError(f"IDX image payload has {len(raw) - 16} bytes; expected {expected}")
    return torch.frombuffer(bytearray(raw[16:]), dtype=torch.uint8).clone().reshape(count, rows, columns)


def parse_idx_labels(raw: bytes) -> torch.Tensor:
    """Parse an uncompressed IDX label payload into a long [N] tensor."""
    if len(raw) < 8:
        raise ValueError("IDX label file is shorter than its 8-byte header")
    magic, count = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"Invalid IDX label magic number: {magic}")
    if len(raw) != 8 + count:
        raise ValueError(f"IDX label payload has {len(raw) - 8} bytes; expected {count}")
    labels = torch.frombuffer(bytearray(raw[8:]), dtype=torch.uint8).clone().long()
    if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) > 9):
        raise ValueError("MNIST labels must be integers from 0 through 9")
    return labels


def _read_images(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        images = parse_idx_images(stream.read())
    return images.reshape(images.shape[0], -1).float().div_(255.0)


def _read_labels(path: Path) -> torch.Tensor:
    with gzip.open(path, "rb") as stream:
        return parse_idx_labels(stream.read())


def make_loaders(
    data_dir: Path,
    batch_size: int = 128,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Download MNIST if needed and return shuffled train and fixed test loaders."""
    raw_dir = data_dir / "MNIST" / "raw"
    download_mnist(raw_dir)

    train_images = _read_images(raw_dir / "train-images-idx3-ubyte.gz")
    train_labels = _read_labels(raw_dir / "train-labels-idx1-ubyte.gz")
    test_images = _read_images(raw_dir / "t10k-images-idx3-ubyte.gz")
    test_labels = _read_labels(raw_dir / "t10k-labels-idx1-ubyte.gz")

    if train_images.shape[0] != train_labels.shape[0]:
        raise ValueError("MNIST training image and label counts do not match")
    if test_images.shape[0] != test_labels.shape[0]:
        raise ValueError("MNIST test image and label counts do not match")
    if train_images.shape[1] != 28 * 28 or test_images.shape[1] != 28 * 28:
        raise ValueError("Expected 28x28 MNIST images")

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(train_images, train_labels),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    test_loader = DataLoader(
        TensorDataset(test_images, test_labels),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, test_loader
