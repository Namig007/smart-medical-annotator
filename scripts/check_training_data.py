import csv
from collections import Counter
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SPLITS_PATH = PROJECT_ROOT / "dataset" / "splits.csv"
EXPECTED_SPLITS = {"train": 97, "validation": 21, "test": 20}
EXPECTED_CLASSES = {"normal": 80, "tuberculosis": 58}


def main() -> None:
    if not SPLITS_PATH.is_file():
        raise FileNotFoundError(
            "dataset/splits.csv was not found. Run prepare_training_data.py first."
        )

    with SPLITS_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    case_ids = [row["case_id"] for row in rows]
    if len(case_ids) != 138 or len(set(case_ids)) != 138:
        raise ValueError("The split file must contain 138 unique case IDs")

    split_counts = Counter(row["split"] for row in rows)
    class_counts = Counter(row["class_label"] for row in rows)
    if dict(split_counts) != EXPECTED_SPLITS:
        raise ValueError(f"Unexpected split counts: {dict(split_counts)}")
    if dict(class_counts) != EXPECTED_CLASSES:
        raise ValueError(f"Unexpected class counts: {dict(class_counts)}")

    for row in rows:
        image_path = PROJECT_ROOT / row["image_path"]
        mask_path = PROJECT_ROOT / row["mask_path"]
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing image or mask for {row['case_id']}")

        with Image.open(image_path) as image_file:
            image_size = image_file.size
        with Image.open(mask_path) as mask_file:
            if mask_file.size != image_size:
                raise ValueError(f"Size mismatch for {row['case_id']}")
            colors = mask_file.convert("L").getcolors(maxcolors=3)
            mask_values = set() if colors is None else {value for _, value in colors}
            if mask_values != {0, 255}:
                raise ValueError(f"Mask is not binary for {row['case_id']}")

    print(f"PASS: {len(rows)} image-mask pairs are valid.")
    print(
        "Split counts: "
        f"train={split_counts['train']}, "
        f"validation={split_counts['validation']}, test={split_counts['test']}"
    )
    print(
        "Class counts: "
        f"normal={class_counts['normal']}, "
        f"tuberculosis={class_counts['tuberculosis']}"
    )


if __name__ == "__main__":
    main()
