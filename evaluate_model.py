import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset_loader import LungDataset
from predict import load_model


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIRECTORY = PROJECT_ROOT / "results"
METRICS_PATH = RESULTS_DIRECTORY / "test_metrics.csv"
REPORT_PATH = RESULTS_DIRECTORY / "model_evaluation.md"
FAILURE_DIRECTORY = PROJECT_ROOT / "outputs" / "failure_cases"
THRESHOLD = 0.5
METRIC_NAMES = ("dice", "iou", "precision", "sensitivity")


def segmentation_metrics(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    predicted = prediction > 0
    expected = target > 0
    if predicted.shape != expected.shape:
        raise ValueError("Prediction and target dimensions are different")

    true_positive = np.logical_and(predicted, expected).sum()
    false_positive = np.logical_and(predicted, ~expected).sum()
    false_negative = np.logical_and(~predicted, expected).sum()

    dice_denominator = 2 * true_positive + false_positive + false_negative
    iou_denominator = true_positive + false_positive + false_negative
    precision_denominator = true_positive + false_positive
    sensitivity_denominator = true_positive + false_negative

    return {
        "dice": float(2 * true_positive / dice_denominator)
        if dice_denominator
        else 1.0,
        "iou": float(true_positive / iou_denominator) if iou_denominator else 1.0,
        "precision": float(true_positive / precision_denominator)
        if precision_denominator
        else 1.0,
        "sensitivity": float(true_positive / sensitivity_denominator)
        if sensitivity_denominator
        else 1.0,
    }


def mean_metrics(rows: list[dict[str, str]]) -> dict[str, float]:
    if not rows:
        raise ValueError("At least one result row is required")
    return {
        name: sum(float(row[name]) for row in rows) / len(rows)
        for name in METRIC_NAMES
    }


def save_metrics(rows: list[dict[str, str]]) -> None:
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["case_id", "class_label", *METRIC_NAMES],
        )
        writer.writeheader()
        writer.writerows(rows)


def create_failure_figure(
    case_id: str,
    image: np.ndarray,
    expert_mask: np.ndarray,
    predicted_mask: np.ndarray,
    dice: float,
) -> None:
    false_positive = np.logical_and(predicted_mask, ~expert_mask)
    false_negative = np.logical_and(~predicted_mask, expert_mask)
    error_image = np.stack((image, image, image), axis=-1)
    error_image[false_positive] = (1.0, 0.0, 0.0)
    error_image[false_negative] = (0.0, 0.4, 1.0)

    figure, axes = plt.subplots(1, 4, figsize=(16, 5))
    figure.suptitle(f"Failure review: {case_id} | Dice: {dice:.4f}")
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("X-ray")
    axes[1].imshow(expert_mask, cmap="gray")
    axes[1].set_title("Expert mask")
    axes[2].imshow(predicted_mask, cmap="gray")
    axes[2].set_title("Prediction")
    axes[3].imshow(error_image)
    axes[3].set_title("Red: extra, Blue: missing")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()

    FAILURE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        FAILURE_DIRECTORY / f"{case_id}_failure.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)


def write_report(rows: list[dict[str, str]], model_version: str) -> None:
    groups = {
        "All test cases": rows,
        "Normal": [row for row in rows if row["class_label"] == "normal"],
        "Tuberculosis": [
            row for row in rows if row["class_label"] == "tuberculosis"
        ],
    }
    worst_cases = sorted(rows, key=lambda row: float(row["dice"]))[:3]

    lines = [
        "# Model Evaluation",
        "",
        f"Model: `{model_version}`  ",
        f"Threshold: `{THRESHOLD}`  ",
        "Image size: `256 x 256`  ",
        "Evaluation set: `20 held-out test cases`",
        "",
        "The test set was not used for model training, checkpoint selection or "
        "uncertainty ranking.",
        "",
        "## Segmentation results",
        "",
        "| Group | Cases | Dice | IoU | Precision | Sensitivity |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group_name, group_rows in groups.items():
        metrics = mean_metrics(group_rows)
        lines.append(
            f"| {group_name} | {len(group_rows)} | {metrics['dice']:.4f} | "
            f"{metrics['iou']:.4f} | {metrics['precision']:.4f} | "
            f"{metrics['sensitivity']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Lowest-Dice cases",
            "",
            "| Case | Class | Dice |",
            "| --- | --- | ---: |",
        ]
    )
    for row in worst_cases:
        lines.append(
            f"| {row['case_id']} | {row['class_label']} | {float(row['dice']):.4f} |"
        )

    lines.extend(
        [
            "",
            "Failure figures are stored in `outputs/failure_cases`. Red pixels are "
            "false-positive regions and blue pixels are missed lung regions.",
            "",
            "These results evaluate lung-mask segmentation only. They do not measure "
            "tuberculosis diagnosis or clinical decision-making.",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(device)
    model_version = f"lung_unet_epoch_{checkpoint['epoch']}"
    dataset = LungDataset("test")
    rows = []
    saved_samples = {}

    print(f"Device: {device}")
    print(f"Evaluating {len(dataset)} held-out test cases...")
    with torch.no_grad():
        for number, sample in enumerate(dataset, start=1):
            input_tensor = torch.from_numpy(sample["image"]).unsqueeze(0).to(device)
            probabilities = torch.sigmoid(model(input_tensor))[0, 0].cpu().numpy()
            prediction = probabilities >= THRESHOLD
            target = sample["mask"][0] > 0
            metrics = segmentation_metrics(prediction, target)
            class_label = dataset.rows[number - 1]["class_label"]
            row = {
                "case_id": sample["case_id"],
                "class_label": class_label,
                **{name: f"{metrics[name]:.6f}" for name in METRIC_NAMES},
            }
            rows.append(row)
            saved_samples[sample["case_id"]] = (
                sample["image"][0],
                target,
                prediction,
            )
            print(
                f"[{number:02}/{len(dataset)}] {sample['case_id']}: "
                f"Dice={metrics['dice']:.4f}"
            )

    save_metrics(rows)
    write_report(rows, model_version)
    worst_cases = sorted(rows, key=lambda row: float(row["dice"]))[:3]
    for row in worst_cases:
        image, target, prediction = saved_samples[row["case_id"]]
        create_failure_figure(
            row["case_id"], image, target, prediction, float(row["dice"])
        )

    overall = mean_metrics(rows)
    print(f"Mean Dice: {overall['dice']:.4f}")
    print(f"Mean IoU: {overall['iou']:.4f}")
    print(f"Mean precision: {overall['precision']:.4f}")
    print(f"Mean sensitivity: {overall['sensitivity']:.4f}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(f"Saved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
