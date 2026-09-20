import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from dataset_loader import LungDataset
from unet import SmallUNet


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "lung_unet.pt"
DEFAULT_HISTORY = PROJECT_ROOT / "outputs" / "training_history.csv"
RANDOM_SEED = 42


def dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    dimensions = (1, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    total = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
    dice = (2 * intersection + 1.0) / (total + 1.0)
    return 1.0 - dice.mean()


def segmentation_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    binary_cross_entropy = functional.binary_cross_entropy_with_logits(logits, targets)
    return 0.5 * binary_cross_entropy + 0.5 * dice_loss(logits, targets)


def dice_score(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = (torch.sigmoid(logits) >= 0.5).float()
    dimensions = (1, 2, 3)
    intersection = (predictions * targets).sum(dim=dimensions)
    total = predictions.sum(dim=dimensions) + targets.sum(dim=dimensions)
    scores = (2 * intersection + 1.0) / (total + 1.0)
    return scores.mean().item()


def train_one_epoch(
    model: SmallUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = segmentation_loss(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def validate(
    model: SmallUNet, loader: DataLoader, device: torch.device
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_dice = 0.0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)

            total_loss += segmentation_loss(logits, masks).item() * images.size(0)
            total_dice += dice_score(logits, masks) * images.size(0)

    number_of_cases = len(loader.dataset)
    return total_loss / number_of_cases, total_dice / number_of_cases


def save_history(rows: list[dict[str, int | float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["epoch", "training_loss", "validation_loss", "validation_dice"],
        )
        writer.writeheader()
        writer.writerows(rows)


def positive_integer(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Value must be at least 1")
    return number


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small U-Net lung model.")
    parser.add_argument("--epochs", type=positive_integer, default=10)
    parser.add_argument("--batch-size", type=positive_integer, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("Loading resized images and masks...")
    training_dataset = LungDataset("train", cache=True)
    validation_dataset = LungDataset("validation", cache=True)
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    training_loader = DataLoader(
        training_dataset,
        batch_size=arguments.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=arguments.batch_size,
        shuffle=False,
    )

    model = SmallUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=arguments.learning_rate)
    best_dice = -1.0
    history = []

    print(
        f"Cases: train={len(training_dataset)}, "
        f"validation={len(validation_dataset)}"
    )

    for epoch in range(1, arguments.epochs + 1):
        training_loss = train_one_epoch(model, training_loader, optimizer, device)
        validation_loss, validation_dice = validate(
            model, validation_loader, device
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": round(training_loss, 6),
                "validation_loss": round(validation_loss, 6),
                "validation_dice": round(validation_dice, 6),
            }
        )
        save_history(history, DEFAULT_HISTORY)

        print(
            f"Epoch {epoch:02}/{arguments.epochs}: "
            f"train loss={training_loss:.4f}, "
            f"validation loss={validation_loss:.4f}, "
            f"validation Dice={validation_dice:.4f}"
        )

        if validation_dice > best_dice:
            best_dice = validation_dice
            arguments.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_dice": validation_dice,
                    "image_size": (256, 256),
                },
                arguments.checkpoint,
            )
            print(f"Saved best checkpoint: {arguments.checkpoint}")

    print(f"Training finished. Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
