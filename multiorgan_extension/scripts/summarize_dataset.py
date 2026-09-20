"""Summarize geometry and representative CT intensities for Dataset audit."""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


def numeric_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": round(float(array.min()), 4),
        "median": round(float(np.median(array)), 4),
        "maximum": round(float(array.max()), 4),
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("audit_csv", type=Path)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("--sample-count", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    with arguments.audit_csv.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))

    geometry = {
        key: numeric_summary([float(row[key]) for row in rows])
        for key in (
            "width",
            "height",
            "slices",
            "spacing_x",
            "spacing_y",
            "spacing_z",
        )
    }

    sample_indices = np.linspace(
        0, len(rows) - 1, min(arguments.sample_count, len(rows)), dtype=int
    )
    sampled_ranges = []
    sampled_voxels = []
    for index in sample_indices:
        patient_id = rows[int(index)]["patient_id"]
        ct_path = arguments.dataset_root / patient_id / "ct.nii.gz"
        volume = np.asanyarray(nib.load(ct_path).dataobj)
        sampled_ranges.append(
            {
                "patient_id": patient_id,
                "minimum": float(volume.min()),
                "maximum": float(volume.max()),
            }
        )
        sampled_voxels.append(volume[::16, ::16, ::8].reshape(-1))

    voxels = np.concatenate(sampled_voxels).astype(np.float32, copy=False)
    intensity = {
        "sampled_patient_count": len(sampled_ranges),
        "sampled_ranges": sampled_ranges,
        "sampled_percentiles": {
            str(percentile): round(float(np.percentile(voxels, percentile)), 2)
            for percentile in (0.1, 1, 50, 99, 99.9)
        },
    }
    summary = {"geometry": geometry, "intensity_hu": intensity}
    arguments.output_json.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_json.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
