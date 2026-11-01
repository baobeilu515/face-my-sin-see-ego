"""Train and evaluate the manually built MNIST MLP."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.nn import functional as F

try:
    from .mnist_data import make_loaders
    from .model import ManualMLP
except ImportError:  # Allows `python src/train.py ...` from the project root.
    from mnist_data import make_loaders
    from model import ManualMLP


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def evaluate(model: ManualMLP, loader: torch.utils.data.DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
            correct += int((logits.argmax(dim=1) == labels).sum())
            total += labels.numel()
    return {"loss": loss_sum / total, "accuracy": correct / total}


def train_one_epoch(
    model: ManualMLP,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        count = labels.numel()
        loss_sum += float(loss.detach()) * count
        correct += int((logits.detach().argmax(dim=1) == labels).sum())
        total += count
    return {"loss": loss_sum / total, "accuracy": correct / total}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a hand-built MLP on MNIST")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    return args


def select_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")
        device = torch.device("cuda")
        try:
            probe = torch.ones(2, device=device)
            _ = probe + probe
            torch.cuda.synchronize()
        except RuntimeError as error:
            raise RuntimeError(
                "CUDA is visible but a test operation failed. Use --device cpu or install a PyTorch build "
                "that supports this GPU."
            ) from error
        return device

    if torch.cuda.is_available():
        try:
            probe = torch.ones(2, device="cuda")
            _ = probe + probe
            torch.cuda.synchronize()
            return torch.device("cuda")
        except RuntimeError as error:
            print(f"CUDA probe failed ({error}); falling back to CPU.", file=sys.stderr)
    return torch.device("cpu")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    device = select_device(args.device)
    # Seed the CPU generator without initializing an incompatible CUDA build.
    torch.random.default_generator.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | device={device}")

    train_loader, test_loader = make_loaders(args.data_dir, args.batch_size, args.seed)
    model = ManualMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        test_metrics = evaluate(model, test_loader, device)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train loss {row['train_loss']:.4f}, acc {row['train_accuracy']:.4%} | "
            f"test loss {row['test_loss']:.4f}, acc {row['test_accuracy']:.4%}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "mnist_mlp.pt"
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "architecture": [784, 256, 128, 10],
            "seed": args.seed,
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
        },
        checkpoint_path,
    )
    final = history[-1]
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "device": str(device),
        "train_examples": len(train_loader.dataset),
        "test_examples": len(test_loader.dataset),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "final_test_accuracy": final["test_accuracy"],
        "final_test_loss": final["test_loss"],
        "history": history,
    }
    (args.results_dir / "latest_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Final test accuracy: {final['test_accuracy']:.4%}")
    print(f"Saved model: {checkpoint_path}")
    print(f"Saved metrics: {args.results_dir / 'latest_metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
