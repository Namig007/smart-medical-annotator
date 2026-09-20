"""Validate the Data preparation image/mask pairs and create a sample figure."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


LABELS = {"lungs": 1, "heart": 2, "liver": 3, "kidneys": 4, "spleen": 5}
COLORS = {
    1: (0.15, 0.55, 1.0),
    2: (1.0, 0.2, 0.2),
    3: (1.0, 0.6, 0.1),
    4: (0.15, 0.85, 0.35),
    5: (0.65, 0.25, 0.9),
}
EXPECTED_SPLITS = {"train": 3500, "validation": 750, "test": 750}
EXPECTED_PATIENTS = {"train": 78, "validation": 17, "test": 17}
EXPECTED_ORGAN_COUNTS = {"train": 700, "validation": 150, "test": 150}


def parse_args() -> argparse.Namespace:
    extension_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension-root", type=Path, default=extension_root)
    return parser.parse_args()


def create_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rgb = np.repeat(image[:, :, None], 3, axis=2).astype(np.float32) / 255.0
    colored = np.zeros_like(rgb)
    foreground = mask > 0
    for label, color in COLORS.items():
        colored[mask == label] = color
    rgb[foreground] = 0.55 * rgb[foreground] + 0.45 * colored[foreground]
    return rgb


def main() -> None:
    args = parse_args()
    extension_root = args.extension_root.resolve()
    manifest_path = extension_root / "data" / "prepared_manifest.csv"
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 5000:
        raise AssertionError(f"Expected 5,000 manifest rows, found {len(rows)}")

    split_counts = Counter(row["split"] for row in rows)
    if dict(split_counts) != EXPECTED_SPLITS:
        raise AssertionError(f"Incorrect slice split counts: {dict(split_counts)}")

    patients_by_split: dict[str, set[str]] = defaultdict(set)
    organ_counts: dict[str, Counter[str]] = defaultdict(Counter)
    best_examples: dict[str, tuple[int, dict[str, str]]] = {}
    seen_names: set[str] = set()
    allowed_labels = set(range(6))

    for number, row in enumerate(rows, start=1):
        split = row["split"]
        patient_id = row["patient_id"]
        patients_by_split[split].add(patient_id)
        image_path = extension_root / row["image_path"]
        mask_path = extension_root / row["mask_path"]
        identity = f"{split}/{image_path.name}"
        if identity in seen_names:
            raise AssertionError(f"Duplicate output identity: {identity}")
        seen_names.add(identity)
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing pair: {image_path} / {mask_path}")
        with Image.open(image_path) as image_file:
            image = np.asarray(image_file)
        with Image.open(mask_path) as mask_file:
            mask = np.asarray(mask_file)
        if image.shape != (256, 256) or mask.shape != (256, 256):
            raise AssertionError(f"Incorrect dimensions for {identity}: {image.shape}, {mask.shape}")
        labels = set(np.unique(mask).tolist())
        if not labels <= allowed_labels:
            raise AssertionError(f"Invalid mask labels for {identity}: {sorted(labels)}")

        for organ, label in LABELS.items():
            pixels = int(np.count_nonzero(mask == label))
            if pixels:
                organ_counts[split][organ] += 1
                current = best_examples.get(organ)
                if current is None or pixels > current[0]:
                    best_examples[organ] = (pixels, row)
        if number % 500 == 0:
            print(f"Validated {number}/5000 pairs", flush=True)

    for split, expected in EXPECTED_PATIENTS.items():
        actual = len(patients_by_split[split])
        if actual != expected:
            raise AssertionError(f"Expected {expected} {split} patients, found {actual}")
    split_names = list(EXPECTED_SPLITS)
    for left_index, left in enumerate(split_names):
        for right in split_names[left_index + 1 :]:
            overlap = patients_by_split[left] & patients_by_split[right]
            if overlap:
                raise AssertionError(f"Patient leakage between {left} and {right}: {sorted(overlap)}")
    for split, minimum in EXPECTED_ORGAN_COUNTS.items():
        for organ in LABELS:
            if organ_counts[split][organ] < minimum:
                raise AssertionError(
                    f"Only {organ_counts[split][organ]} positive {organ} masks in {split}; need {minimum}"
                )

    outputs = extension_root / "outputs"
    outputs.mkdir(exist_ok=True)
    figure, axes = plt.subplots(len(LABELS), 3, figsize=(10, 16))
    for row_index, organ in enumerate(LABELS):
        row = best_examples[organ][1]
        image = np.asarray(Image.open(extension_root / row["image_path"]))
        mask = np.asarray(Image.open(extension_root / row["mask_path"]))
        organ_only = np.where(mask == LABELS[organ], LABELS[organ], 0)
        axes[row_index, 0].imshow(image, cmap="gray")
        axes[row_index, 0].set_title(f"{organ.capitalize()} CT")
        axes[row_index, 1].imshow(organ_only, cmap="gray", vmin=0, vmax=5)
        axes[row_index, 1].set_title("Mask")
        axes[row_index, 2].imshow(create_overlay(image, mask))
        axes[row_index, 2].set_title(f"All labels: {row['patient_id']} z{int(row['slice_index']):04d}")
        for axis in axes[row_index]:
            axis.axis("off")
    figure.tight_layout()
    sample_path = outputs / "prepared_data_samples.png"
    figure.savefig(sample_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    report = {
        "status": "passed",
        "total_pairs": len(rows),
        "slice_counts": dict(split_counts),
        "patient_counts": {split: len(values) for split, values in patients_by_split.items()},
        "organ_positive_mask_counts_after_resize": {
            split: dict(organ_counts[split]) for split in EXPECTED_SPLITS
        },
        "patient_leakage": False,
        "image_size": [256, 256],
        "allowed_mask_labels": sorted(allowed_labels),
        "sample_figure": sample_path.relative_to(extension_root).as_posix(),
    }
    report_path = extension_root / "data" / "prepared_dataset_validation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
