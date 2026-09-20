import argparse
import csv
import os
import webbrowser
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from PIL import Image

from dataset_loader import LungDataset
from unet import SmallUNet


PROJECT_ROOT = Path(__file__).resolve().parent
SPLITS_PATH = PROJECT_ROOT / "dataset" / "splits.csv"
CHECKPOINT_PATH = PROJECT_ROOT / "models" / "lung_unet.pt"
PREDICTION_DIRECTORY = PROJECT_ROOT / "dataset" / "predictions"
PREDICTIONS_CSV = PROJECT_ROOT / "dataset" / "predictions.csv"


def find_case(case_id: str) -> dict[str, str]:
    with SPLITS_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    row = next((item for item in rows if item["case_id"] == case_id), None)
    if row is None:
        raise ValueError(f"Unknown case ID: {case_id}")
    return row


def load_model(device: torch.device) -> tuple[SmallUNet, dict]:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError("Model checkpoint not found. Run train_model.py first.")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def create_binary_prediction(
    probabilities: np.ndarray,
    original_size: tuple[int, int],
    threshold: float,
) -> Image.Image:
    if probabilities.ndim != 2:
        raise ValueError("The probability map must be two-dimensional")
    if not 0.0 < threshold < 1.0:
        raise ValueError("The threshold must be between 0 and 1")

    binary_array = (probabilities >= threshold).astype(np.uint8) * 255
    small_mask = Image.fromarray(binary_array)
    return small_mask.resize(original_size, Image.Resampling.NEAREST)


def calculate_dice(first_mask: np.ndarray, second_mask: np.ndarray) -> float:
    first = first_mask > 0
    second = second_mask > 0
    intersection = np.logical_and(first, second).sum()
    total = first.sum() + second.sum()
    return float((2 * intersection + 1) / (total + 1))


def save_prediction_record(record: dict[str, str], csv_path: Path) -> None:
    fieldnames = [
        "case_id",
        "prediction_path",
        "model_version",
        "threshold",
        "prediction_date",
        "split",
        "dice_score",
    ]
    rows = []
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))

    rows = [row for row in rows if row["case_id"] != record["case_id"]]
    rows.append(record)
    rows.sort(key=lambda row: row["case_id"])

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = csv_path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, csv_path)


def create_prediction_figure(
    case_id: str,
    image: np.ndarray,
    expert_mask: np.ndarray,
    predicted_mask: np.ndarray,
    dice: float,
) -> plt.Figure:
    figure, axes = plt.subplots(1, 4, figsize=(18, 6))
    figure.suptitle(
        f"AI lung-mask review: {case_id} | Dice: {dice:.4f}", fontsize=14
    )

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original X-ray")

    axes[1].imshow(expert_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Expert mask")

    axes[2].imshow(predicted_mask, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("AI-predicted mask")

    axes[3].imshow(image, cmap="gray")
    visible_mask = np.ma.masked_where(~predicted_mask, predicted_mask)
    axes[3].imshow(
        visible_mask,
        cmap=ListedColormap(["red"]),
        alpha=0.4,
        interpolation="nearest",
    )
    axes[3].set_title("AI prediction overlay")

    for axis in axes:
        axis.axis("off")

    figure.tight_layout()
    return figure


def probability_threshold(value: str) -> float:
    threshold = float(value)
    if not 0.0 < threshold < 1.0:
        raise argparse.ArgumentTypeError("Threshold must be between 0 and 1")
    return threshold


def open_review_file(path: Path) -> bool:
    try:
        if os.name == "nt":
            os.startfile(path)
            return True
        return webbrowser.open(path.resolve().as_uri())
    except OSError:
        return False


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create and display an AI lung-mask prediction."
    )
    parser.add_argument("case_id", help="Case ID listed in dataset/splits.csv")
    parser.add_argument("--threshold", type=probability_threshold, default=0.5)
    parser.add_argument("--save", type=Path, help="Path for the review figure")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the review figure without opening it",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    case = find_case(arguments.case_id)
    dataset = LungDataset(case["split"])
    sample_index = next(
        index
        for index, row in enumerate(dataset.rows)
        if row["case_id"] == arguments.case_id
    )
    sample = dataset[sample_index]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(device)
    input_tensor = torch.from_numpy(sample["image"]).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = torch.sigmoid(model(input_tensor))[0, 0].cpu().numpy()

    image_path = PROJECT_ROOT / case["image_path"]
    with Image.open(image_path) as image_file:
        original_size = image_file.size

    display_image = sample["image"][0]
    expert_mask = sample["mask"][0] > 0
    predicted_mask = probabilities >= arguments.threshold
    dice = calculate_dice(predicted_mask, expert_mask)

    prediction_image = create_binary_prediction(
        probabilities, original_size, arguments.threshold
    )

    PREDICTION_DIRECTORY.mkdir(parents=True, exist_ok=True)
    prediction_path = PREDICTION_DIRECTORY / f"{arguments.case_id}.png"
    prediction_image.save(prediction_path)

    model_version = f"lung_unet_epoch_{checkpoint['epoch']}"
    save_prediction_record(
        {
            "case_id": arguments.case_id,
            "prediction_path": prediction_path.relative_to(PROJECT_ROOT).as_posix(),
            "model_version": model_version,
            "threshold": str(arguments.threshold),
            "prediction_date": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "split": case["split"],
            "dice_score": f"{dice:.4f}",
        },
        PREDICTIONS_CSV,
    )

    figure = create_prediction_figure(
        arguments.case_id,
        display_image,
        expert_mask,
        predicted_mask,
        dice,
    )
    review_path = arguments.save
    if review_path is None:
        review_path = Path("outputs") / f"{arguments.case_id}_ai_review.png"
    if not review_path.is_absolute():
        review_path = PROJECT_ROOT / review_path
    review_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(review_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"Device: {device}")
    print(f"Case: {arguments.case_id} ({case['split']} split)")
    print(f"Model version: {model_version}")
    print(f"Dice score: {dice:.4f}")
    print(f"Saved prediction: {prediction_path}")
    print(f"Saved review figure: {review_path}")

    if not arguments.no_show:
        opened = open_review_file(review_path)
        if not opened:
            print("Open the saved review figure manually.")


if __name__ == "__main__":
    main()
