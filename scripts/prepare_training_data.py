import csv
import os
import random
import re
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
BASE_URL = (
    "https://data.lhncbc.nlm.nih.gov/public/"
    "Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/"
    "MontgomerySet"
)
IMAGE_URL = f"{BASE_URL}/CXR_png"
LEFT_MASK_URL = f"{BASE_URL}/ManualMask/leftMask"
RIGHT_MASK_URL = f"{BASE_URL}/ManualMask/rightMask"
EXPECTED_CASES = 138
RANDOM_SEED = 42


def parse_case_ids(page: str) -> list[str]:
    filenames = re.findall(
        r"href=['\"](MCUCXR_[0-9]+_[01]\.png)['\"]", page
    )
    return sorted({Path(filename).stem for filename in filenames})


def get_case_ids() -> list[str]:
    with urllib.request.urlopen(f"{IMAGE_URL}/index.html") as response:
        page = response.read().decode("utf-8")

    case_ids = parse_case_ids(page)
    if len(case_ids) != EXPECTED_CASES:
        raise ValueError(f"Expected {EXPECTED_CASES} cases, found {len(case_ids)}")
    return case_ids


def download_file(url: str, destination: Path) -> bool:
    if destination.is_file() and destination.stat().st_size > 0:
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    urllib.request.urlretrieve(url, temporary_path)
    os.replace(temporary_path, destination)
    return True


def combine_lung_masks(case_id: str) -> None:
    image_path = DATASET_DIR / "images" / f"{case_id}.png"
    left_path = DATASET_DIR / "reference_masks" / "left" / f"{case_id}.png"
    right_path = DATASET_DIR / "reference_masks" / "right" / f"{case_id}.png"
    output_path = DATASET_DIR / "expert_masks" / f"{case_id}.png"

    with Image.open(image_path) as image_file:
        image_size = image_file.size
    with Image.open(left_path) as left_file:
        left_mask = np.asarray(left_file.convert("L")) > 0
        left_size = left_file.size
    with Image.open(right_path) as right_file:
        right_mask = np.asarray(right_file.convert("L")) > 0
        right_size = right_file.size

    if left_size != image_size or right_size != image_size:
        raise ValueError(f"Image and mask dimensions differ for {case_id}")

    combined_mask = np.logical_or(left_mask, right_mask).astype(np.uint8) * 255
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(combined_mask, mode="L").save(output_path)


def split_case_ids(case_ids: list[str]) -> dict[str, str]:
    groups = {"normal": [], "tuberculosis": []}
    for case_id in case_ids:
        label = "normal" if case_id.endswith("_0") else "tuberculosis"
        groups[label].append(case_id)

    random_generator = random.Random(RANDOM_SEED)
    assignments = {}

    for group in groups.values():
        random_generator.shuffle(group)
        train_end = round(len(group) * 0.70)
        validation_end = train_end + round(len(group) * 0.15)

        for case_id in group[:train_end]:
            assignments[case_id] = "train"
        for case_id in group[train_end:validation_end]:
            assignments[case_id] = "validation"
        for case_id in group[validation_end:]:
            assignments[case_id] = "test"

    return assignments


def write_splits(case_ids: list[str]) -> None:
    assignments = split_case_ids(case_ids)
    output_path = DATASET_DIR / "splits.csv"
    fieldnames = [
        "case_id",
        "patient_id",
        "image_path",
        "mask_path",
        "class_label",
        "split",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for case_id in sorted(case_ids):
            writer.writerow(
                {
                    "case_id": case_id,
                    "patient_id": case_id,
                    "image_path": f"dataset/images/{case_id}.png",
                    "mask_path": f"dataset/expert_masks/{case_id}.png",
                    "class_label": (
                        "normal" if case_id.endswith("_0") else "tuberculosis"
                    ),
                    "split": assignments[case_id],
                }
            )


def main() -> None:
    case_ids = get_case_ids()
    print(f"Found {len(case_ids)} cases on the dataset website.")

    for number, case_id in enumerate(case_ids, start=1):
        filename = f"{case_id}.png"
        files = [
            (f"{IMAGE_URL}/{filename}", DATASET_DIR / "images" / filename),
            (
                f"{LEFT_MASK_URL}/{filename}",
                DATASET_DIR / "reference_masks" / "left" / filename,
            ),
            (
                f"{RIGHT_MASK_URL}/{filename}",
                DATASET_DIR / "reference_masks" / "right" / filename,
            ),
        ]

        downloaded = sum(download_file(url, path) for url, path in files)
        combine_lung_masks(case_id)
        print(
            f"[{number:3}/{len(case_ids)}] {case_id}: "
            f"{downloaded} file(s) downloaded, mask ready"
        )

    write_splits(case_ids)
    print("Created dataset/splits.csv")
    print("Training data preparation finished.")


if __name__ == "__main__":
    main()
