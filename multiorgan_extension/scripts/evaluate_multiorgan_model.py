"""Evaluate the trained five-organ model on the fixed patient-level test set."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


CLASS_NAMES = ["background", "lungs", "heart", "liver", "kidneys", "spleen"]
ORGAN_NAMES = CLASS_NAMES[1:]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SIZE = 256
SEED = 42


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 6, base: int = 32) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.output = nn.Conv2d(base, num_classes, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(inputs)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        output = self.bottleneck(self.pool(enc4))
        output = self.dec4(torch.cat([self.up4(output), enc4], dim=1))
        output = self.dec3(torch.cat([self.up3(output), enc3], dim=1))
        output = self.dec2(torch.cat([self.up2(output), enc2], dim=1))
        output = self.dec1(torch.cat([self.up1(output), enc1], dim=1))
        return self.output(output)


class TestDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], extension_root: Path) -> None:
        self.rows = rows
        self.extension_root = extension_root

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(self.extension_root / row["image_path"]) as image_file:
            image = np.asarray(image_file.convert("L"), dtype=np.uint8).copy()
        with Image.open(self.extension_root / row["mask_path"]) as mask_file:
            mask = np.asarray(mask_file.convert("L"), dtype=np.uint8).copy()
        image_tensor = torch.from_numpy(image).float().unsqueeze(0) / 255.0
        image_tensor = (image_tensor - 0.5) / 0.5
        return (
            image_tensor,
            torch.from_numpy(mask).long(),
            row["patient_id"],
            int(row["slice_index"]),
            row["image_path"],
            row["mask_path"],
            float(image.mean()),
            float(image.std()),
        )


def parse_args() -> argparse.Namespace:
    extension_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-root", type=Path, default=extension_root)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=extension_root
        / "outputs"
        / "colab_training"
        / "results"
        / "best_model.pt",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def empty_counts() -> dict[str, np.ndarray]:
    return {
        "intersection": np.zeros(5, dtype=np.int64),
        "predicted": np.zeros(5, dtype=np.int64),
        "expected": np.zeros(5, dtype=np.int64),
        "union": np.zeros(5, dtype=np.int64),
    }


def sample_counts(prediction: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    counts = empty_counts()
    for organ_index, class_id in enumerate(range(1, NUM_CLASSES)):
        predicted = prediction == class_id
        expected = target == class_id
        counts["intersection"][organ_index] = np.count_nonzero(predicted & expected)
        counts["predicted"][organ_index] = np.count_nonzero(predicted)
        counts["expected"][organ_index] = np.count_nonzero(expected)
        counts["union"][organ_index] = np.count_nonzero(predicted | expected)
    return counts


def add_counts(target: dict[str, np.ndarray], source: dict[str, np.ndarray]) -> None:
    for name in target:
        target[name] += source[name]


def metrics_from_counts(counts: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    intersection = counts["intersection"].astype(np.float64)
    predicted = counts["predicted"].astype(np.float64)
    expected = counts["expected"].astype(np.float64)
    union = counts["union"].astype(np.float64)
    dice = (2.0 * intersection + 1e-6) / (predicted + expected + 1e-6)
    iou = (intersection + 1e-6) / (union + 1e-6)
    return dice, iou


def bootstrap_mean_interval(values: list[float], repeats: int = 10000) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(SEED)
    samples = rng.choice(array, size=(repeats, len(array)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def predict_single(
    model: nn.Module, image_path: Path, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(image_path) as image_file:
        image = np.asarray(image_file.convert("L"), dtype=np.uint8).copy()
    tensor = torch.from_numpy(image).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = (tensor - 0.5) / 0.5
    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type, enabled=device.type == "cuda"
    ):
        prediction = model(tensor.to(device)).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    return image, prediction


def binary_overlay(image: np.ndarray, binary_mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    rgb = np.repeat(image[:, :, None], 3, axis=2).astype(np.float32)
    selected = binary_mask.astype(bool)
    rgb[selected] = 0.5 * rgb[selected] + 0.5 * np.asarray(color)
    return rgb.astype(np.uint8)


def error_overlay(image: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    rgb = np.repeat(image[:, :, None], 3, axis=2).astype(np.float32) * 0.65
    true_positive = target & prediction
    false_positive = ~target & prediction
    false_negative = target & ~prediction
    rgb[true_positive] = (40, 210, 80)
    rgb[false_positive] = (240, 55, 55)
    rgb[false_negative] = (55, 130, 255)
    return rgb.astype(np.uint8)


def save_organ_examples(
    kind: str,
    slice_rows: list[dict[str, object]],
    extension_root: Path,
    output_path: Path,
    model: nn.Module,
    device: torch.device,
) -> list[dict[str, object]]:
    chosen: list[dict[str, object]] = []
    for organ_index, organ in enumerate(ORGAN_NAMES):
        candidates = [
            row
            for row in slice_rows
            if not row["blank_image"] and row[f"{organ}_target_pixels"] >= 100
        ]
        candidates.sort(key=lambda row: float(row[f"{organ}_dice"]))
        chosen.append(candidates[-1] if kind == "good" else candidates[0])

    figure, axes = plt.subplots(5, 4, figsize=(14, 18))
    details: list[dict[str, object]] = []
    for row_index, (organ, row) in enumerate(zip(ORGAN_NAMES, chosen)):
        class_id = row_index + 1
        image, prediction = predict_single(model, extension_root / str(row["image_path"]), device)
        with Image.open(extension_root / str(row["mask_path"])) as mask_file:
            target_labels = np.asarray(mask_file.convert("L"), dtype=np.uint8)
        target = target_labels == class_id
        predicted = prediction == class_id
        dice = float(row[f"{organ}_dice"])
        axes[row_index, 0].imshow(image, cmap="gray")
        axes[row_index, 0].set_title(f"{organ.capitalize()} CT\n{row['patient_id']} z{int(row['slice_index']):04d}")
        axes[row_index, 1].imshow(binary_overlay(image, target, (40, 210, 80)))
        axes[row_index, 1].set_title("Ground truth")
        axes[row_index, 2].imshow(binary_overlay(image, predicted, (240, 55, 55)))
        axes[row_index, 2].set_title("Prediction")
        axes[row_index, 3].imshow(error_overlay(image, target, predicted))
        axes[row_index, 3].set_title(f"Dice {dice:.3f}\nTP green, FP red, FN blue")
        for axis in axes[row_index]:
            axis.axis("off")
        details.append(
            {
                "organ": organ,
                "patient_id": row["patient_id"],
                "slice_index": int(row["slice_index"]),
                "dice": dice,
                "image_path": row["image_path"],
            }
        )
    figure.suptitle(f"{kind.capitalize()} per-organ examples", fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.98))
    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return details


def save_metric_chart(dice: np.ndarray, iou: np.ndarray, output_path: Path) -> None:
    names = ORGAN_NAMES + ["mean"]
    dice_values = np.append(dice, dice.mean())
    iou_values = np.append(iou, iou.mean())
    positions = np.arange(len(names))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 5.5))
    dice_bars = axis.bar(positions - width / 2, dice_values, width, label="Dice", color="#337ab7")
    iou_bars = axis.bar(positions + width / 2, iou_values, width, label="IoU", color="#e89138")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Test performance by organ")
    axis.set_xticks(positions, [name.capitalize() for name in names])
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    axis.bar_label(dice_bars, fmt="%.3f", padding=3, fontsize=8)
    axis.bar_label(iou_bars, fmt="%.3f", padding=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_confusion_matrix(confusion: np.ndarray, output_path: Path) -> None:
    row_totals = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        row_totals,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_totals > 0,
    )
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, label="Fraction of true-class pixels")
    axis.set_xticks(range(NUM_CLASSES), [name.capitalize() for name in CLASS_NAMES], rotation=35)
    axis.set_yticks(range(NUM_CLASSES), [name.capitalize() for name in CLASS_NAMES])
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Normalized pixel confusion matrix")
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            value = normalized[row, column]
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    extension_root = args.extension_root.resolve()
    checkpoint_path = args.checkpoint.resolve()
    output_root = extension_root / "outputs" / "evaluation"
    data_root = extension_root / "data"
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_path = data_root / "prepared_manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        test_rows = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    if len(test_rows) != 750 or len({row["patient_id"] for row in test_rows}) != 17:
        raise AssertionError("The fixed test set must contain 750 slices from 17 patients")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation device: {device}", flush=True)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = UNet(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    dataset = TestDataset(test_rows, extension_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    global_counts = empty_counts()
    nonblank_counts = empty_counts()
    patient_counts: dict[str, dict[str, np.ndarray]] = defaultdict(empty_counts)
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    slice_scores: list[dict[str, object]] = []

    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, start=1):
            images, masks, patient_ids, slice_indices, image_paths, mask_paths, means, stds = batch
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                predictions = model(images).argmax(dim=1).cpu().numpy().astype(np.uint8)
            targets = masks.numpy().astype(np.uint8)

            for index in range(len(predictions)):
                prediction = predictions[index]
                target = targets[index]
                counts = sample_counts(prediction, target)
                add_counts(global_counts, counts)
                patient_id = patient_ids[index]
                add_counts(patient_counts[patient_id], counts)
                blank_image = float(stds[index]) < 1.0 or float(means[index]) < 5.0
                if not blank_image:
                    add_counts(nonblank_counts, counts)
                confusion += np.bincount(
                    (target.astype(np.int64) * NUM_CLASSES + prediction).ravel(),
                    minlength=NUM_CLASSES * NUM_CLASSES,
                ).reshape(NUM_CLASSES, NUM_CLASSES)
                dice, iou = metrics_from_counts(counts)
                row: dict[str, object] = {
                    "patient_id": patient_id,
                    "slice_index": int(slice_indices[index]),
                    "image_path": image_paths[index],
                    "mask_path": mask_paths[index],
                    "image_mean": float(means[index]),
                    "image_std": float(stds[index]),
                    "blank_image": blank_image,
                }
                present_dice = []
                for organ_index, organ in enumerate(ORGAN_NAMES):
                    row[f"{organ}_dice"] = float(dice[organ_index])
                    row[f"{organ}_iou"] = float(iou[organ_index])
                    row[f"{organ}_target_pixels"] = int(counts["expected"][organ_index])
                    if counts["expected"][organ_index] > 0:
                        present_dice.append(float(dice[organ_index]))
                row["present_class_mean_dice"] = float(np.mean(present_dice))
                slice_scores.append(row)
            if batch_number % 25 == 0 or batch_number == len(loader):
                print(f"Evaluated {min(batch_number * args.batch_size, len(dataset))}/{len(dataset)} slices", flush=True)

    overall_dice, overall_iou = metrics_from_counts(global_counts)
    nonblank_dice, nonblank_iou = metrics_from_counts(nonblank_counts)

    patient_rows: list[dict[str, object]] = []
    patient_dice_values: dict[str, list[float]] = {organ: [] for organ in ORGAN_NAMES}
    patient_iou_values: dict[str, list[float]] = {organ: [] for organ in ORGAN_NAMES}
    for patient_id in sorted(patient_counts):
        counts = patient_counts[patient_id]
        dice, iou = metrics_from_counts(counts)
        row: dict[str, object] = {"patient_id": patient_id}
        present = counts["expected"] > 0
        for organ_index, organ in enumerate(ORGAN_NAMES):
            if present[organ_index]:
                row[f"{organ}_dice"] = float(dice[organ_index])
                row[f"{organ}_iou"] = float(iou[organ_index])
                patient_dice_values[organ].append(float(dice[organ_index]))
                patient_iou_values[organ].append(float(iou[organ_index]))
            else:
                row[f"{organ}_dice"] = ""
                row[f"{organ}_iou"] = ""
        row["macro_dice"] = float(dice[present].mean())
        row["macro_iou"] = float(iou[present].mean())
        row["test_slices"] = sum(item["patient_id"] == patient_id for item in slice_scores)
        patient_rows.append(row)

    write_csv(data_root / "evaluation_per_patient.csv", patient_rows)
    write_csv(data_root / "evaluation_per_slice.csv", slice_scores)
    np.savetxt(data_root / "evaluation_confusion_matrix.csv", confusion, fmt="%d", delimiter=",")

    patient_macro_dice = [float(row["macro_dice"]) for row in patient_rows]
    patient_macro_iou = [float(row["macro_iou"]) for row in patient_rows]
    organ_patient_statistics = {}
    for organ in ORGAN_NAMES:
        organ_patient_statistics[organ] = {
            "patients_with_organ": len(patient_dice_values[organ]),
            "mean_dice": float(np.mean(patient_dice_values[organ])),
            "std_dice": float(np.std(patient_dice_values[organ], ddof=1)),
            "mean_dice_95ci": bootstrap_mean_interval(patient_dice_values[organ]),
            "mean_iou": float(np.mean(patient_iou_values[organ])),
            "std_iou": float(np.std(patient_iou_values[organ], ddof=1)),
            "mean_iou_95ci": bootstrap_mean_interval(patient_iou_values[organ]),
        }

    save_metric_chart(overall_dice, overall_iou, output_root / "per_organ_metrics.png")
    save_confusion_matrix(confusion, output_root / "confusion_matrix.png")
    good_examples = save_organ_examples(
        "good",
        slice_scores,
        extension_root,
        output_root / "good_examples.png",
        model,
        device,
    )
    failure_examples = save_organ_examples(
        "failure",
        slice_scores,
        extension_root,
        output_root / "failure_examples.png",
        model,
        device,
    )

    notebook_metrics_path = (
        extension_root
        / "outputs"
        / "colab_training"
        / "results"
        / "test_metrics.json"
    )
    notebook_metrics = json.loads(notebook_metrics_path.read_text(encoding="utf-8"))
    maximum_difference = max(
        abs(float(notebook_metrics["per_class"][organ]["dice"]) - float(overall_dice[index]))
        for index, organ in enumerate(ORGAN_NAMES)
    )
    if maximum_difference > 1e-4:
        raise AssertionError(
            f"Evaluation metrics do not reproduce the saved training results: {maximum_difference}"
        )

    report = {
        "status": "passed",
        "checkpoint": checkpoint_path.relative_to(extension_root).as_posix(),
        "checkpoint_epoch": int(checkpoint["epoch"] + 1),
        "test_slices": len(dataset),
        "test_patients": len(patient_rows),
        "primary_pixel_aggregated_metrics": {
            "mean_dice": float(overall_dice.mean()),
            "mean_iou": float(overall_iou.mean()),
            "per_organ": {
                organ: {"dice": float(overall_dice[index]), "iou": float(overall_iou[index])}
                for index, organ in enumerate(ORGAN_NAMES)
            },
        },
        "patient_level_metrics": {
            "mean_macro_dice": float(np.mean(patient_macro_dice)),
            "std_macro_dice": float(np.std(patient_macro_dice, ddof=1)),
            "mean_macro_dice_95ci": bootstrap_mean_interval(patient_macro_dice),
            "mean_macro_iou": float(np.mean(patient_macro_iou)),
            "std_macro_iou": float(np.std(patient_macro_iou, ddof=1)),
            "mean_macro_iou_95ci": bootstrap_mean_interval(patient_macro_iou),
            "per_organ": organ_patient_statistics,
        },
        "quality_check": {
            "blank_test_slices": sum(bool(row["blank_image"]) for row in slice_scores),
            "blank_slice_ids": [
                f"{row['patient_id']}_z{int(row['slice_index']):04d}"
                for row in slice_scores
                if row["blank_image"]
            ],
            "nonblank_sensitivity_mean_dice": float(nonblank_dice.mean()),
            "nonblank_sensitivity_mean_iou": float(nonblank_iou.mean()),
            "primary_metrics_include_blank_slices": True,
        },
        "reproduction": {
            "training_metrics_reproduced": True,
            "maximum_per_organ_dice_difference": maximum_difference,
        },
        "good_examples": good_examples,
        "failure_examples": failure_examples,
    }
    report_path = data_root / "evaluation_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Saved model evaluation to {report_path}", flush=True)


if __name__ == "__main__":
    main()
