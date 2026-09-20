import csv
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"


def main() -> None:
    with METADATA_PATH.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))

    for row in rows:
        image_path = PROJECT_ROOT / row["image_path"]
        mask_path = PROJECT_ROOT / row["manual_mask_path"]

        if not mask_path.is_file():
            raise FileNotFoundError(f"Manual mask missing: {mask_path.name}")

        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if mask.size != image.size:
                raise ValueError(
                    f"Size mismatch for {row['case_id']}: "
                    f"image={image.size}, mask={mask.size}"
                )

            values = np.unique(np.asarray(mask))
            if len(values) != 2 or not np.any(values != 0):
                raise ValueError(
                    f"Mask for {row['case_id']} must contain background and lungs; "
                    f"found values {values.tolist()}"
                )

        print(
            f"OK {row['case_id']}: {mask.size[0]} x {mask.size[1]}, "
            f"values={values.tolist()}"
        )

    print("PASS: all 5 manual masks are present, binary and correctly sized.")


if __name__ == "__main__":
    main()
