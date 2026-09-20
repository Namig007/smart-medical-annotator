import csv
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"
EXPECTED_CASES = 5


def resolve_project_path(relative_path: str) -> Path:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {relative_path}")
    return path


def check_binary_mask(mask_path: Path, expected_size: tuple[int, int]) -> None:
    with Image.open(mask_path) as mask:
        if mask.size != expected_size:
            raise ValueError(
                f"Size mismatch for {mask_path.name}: "
                f"expected {expected_size}, found {mask.size}"
            )

        values = np.unique(np.asarray(mask))
        if len(values) != 2:
            raise ValueError(
                f"Mask {mask_path.name} is not binary: values={values.tolist()}"
            )


def main() -> None:
    with METADATA_PATH.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))

    if len(rows) != EXPECTED_CASES:
        raise ValueError(
            f"Expected {EXPECTED_CASES} metadata rows, found {len(rows)}"
        )

    for row in rows:
        image_path = resolve_project_path(row["image_path"])
        left_mask_path = resolve_project_path(row["reference_left_mask_path"])
        right_mask_path = resolve_project_path(row["reference_right_mask_path"])

        with Image.open(image_path) as image:
            image_size = image.size

        check_binary_mask(left_mask_path, image_size)
        check_binary_mask(right_mask_path, image_size)

        print(f"OK {row['case_id']}: {image_size[0]} x {image_size[1]}")

    print("PASS: 5 images and 10 binary reference masks are valid.")


if __name__ == "__main__":
    main()
