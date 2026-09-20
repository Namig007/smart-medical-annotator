import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from smart_annotator import ASSISTED_FIELDNAMES, calculate_correction_metrics


METADATA_PATH = PROJECT_ROOT / "dataset" / "assisted_annotations.csv"


def main() -> None:
    with METADATA_PATH.open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames != ASSISTED_FIELDNAMES:
            raise ValueError("The assisted annotation columns are incorrect")
        rows = list(reader)

    if not rows:
        raise ValueError("No assisted annotations have been approved yet")

    for row in rows:
        prediction_path = PROJECT_ROOT / row["original_prediction_path"]
        final_mask_path = PROJECT_ROOT / row["final_mask_path"]
        if not prediction_path.is_file() or not final_mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {row['case_id']}")

        with Image.open(prediction_path) as prediction_file:
            prediction = np.asarray(prediction_file.convert("L"))
        with Image.open(final_mask_path) as final_file:
            final_mask = np.asarray(final_file.convert("L"))

        if set(np.unique(final_mask).tolist()) != {0, 255}:
            raise ValueError(f"Final mask is not binary for {row['case_id']}")

        corrections = calculate_correction_metrics(prediction, final_mask)
        if int(row["added_pixels"]) != corrections["added_pixels"]:
            raise ValueError(f"Incorrect added-pixel count for {row['case_id']}")
        if int(row["removed_pixels"]) != corrections["removed_pixels"]:
            raise ValueError(f"Incorrect removed-pixel count for {row['case_id']}")
        if int(row["changed_pixels"]) != corrections["changed_pixels"]:
            raise ValueError(f"Incorrect changed-pixel count for {row['case_id']}")

        print(
            f"OK {row['case_id']}: changed={row['correction_percent']}%, "
            f"time={row['time_minutes']} minutes"
        )

    average_correction = sum(float(row["correction_percent"]) for row in rows) / len(
        rows
    )
    average_time = sum(float(row["time_minutes"]) for row in rows) / len(rows)
    print(f"PASS: {len(rows)} assisted annotation(s) are valid.")
    print(f"Average correction: {average_correction:.4f}%")
    print(f"Average annotation time: {average_time:.1f} minutes")


if __name__ == "__main__":
    main()
