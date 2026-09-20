"""Audit TotalSegmentator cases before preparing the training dataset."""

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np


ORGAN_MASKS = {
    "lungs": (
        "lung_upper_lobe_left",
        "lung_lower_lobe_left",
        "lung_upper_lobe_right",
        "lung_middle_lobe_right",
        "lung_lower_lobe_right",
    ),
    "heart": (
        "heart_myocardium",
        "heart_atrium_left",
        "heart_ventricle_left",
        "heart_atrium_right",
        "heart_ventricle_right",
    ),
    "liver": ("liver",),
    "kidneys": ("kidney_left", "kidney_right"),
    "spleen": ("spleen",),
}

# The official version 1.0 archive has the published MD5 checksum, but this
# individual CT fails both ZIP CRC and inner gzip validation.
EXCLUDED_CASES = {
    "s0864": "Corrupted ct.nii.gz in the official version 1.0 archive",
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check TotalSegmentator cases, masks and positive slices."
    )
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Extracted dataset folder containing case directories.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    parser.add_argument("--target-positive-slices", type=int, default=1000)
    parser.add_argument("--minimum-positive-patients", type=int, default=100)
    return parser.parse_args()


def find_cases(dataset_root: Path) -> list[Path]:
    case_directories = sorted(
        path.parent for path in dataset_root.rglob("ct.nii.gz")
    )
    if not case_directories:
        raise FileNotFoundError(
            f"No case directories containing ct.nii.gz found under {dataset_root}"
        )
    return case_directories


def load_metadata(dataset_root: Path) -> dict[str, dict[str, str]]:
    metadata_path = dataset_root / "meta.csv"
    with metadata_path.open(newline="", encoding="utf-8-sig") as csv_file:
        return {
            row["image_id"]: row
            for row in csv.DictReader(csv_file, delimiter=";")
        }


def positive_slices(mask_paths: list[Path], expected_shape: tuple[int, ...]) -> int:
    present = np.zeros(expected_shape[2], dtype=bool)
    for mask_path in mask_paths:
        mask_image = nib.load(mask_path)
        if mask_image.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch for {mask_path}: "
                f"{mask_image.shape} != {expected_shape}"
            )
        mask = np.asanyarray(mask_image.dataobj)
        present |= np.any(mask != 0, axis=(0, 1))
    return int(present.sum())


def case_priority(case_directory: Path, metadata_by_id: dict[str, dict[str, str]]) -> int:
    study_type = metadata_by_id.get(case_directory.name, {}).get(
        "study_type", ""
    ).lower()
    has_thorax = "thorax" in study_type or "thx" in study_type
    has_abdomen = "abdomen" in study_type or "pelvis" in study_type
    if has_thorax and has_abdomen:
        return 0
    if has_thorax:
        return 1
    if has_abdomen:
        return 2
    return 3


def required_files_present(case_directories: list[Path]) -> bool:
    for case_directory in case_directories:
        if not (case_directory / "ct.nii.gz").exists():
            return False
        segmentation_directory = case_directory / "segmentations"
        for mask_names in ORGAN_MASKS.values():
            for mask_name in mask_names:
                if not (segmentation_directory / f"{mask_name}.nii.gz").exists():
                    return False
    return True


def thresholds_met(
    rows: list[dict[str, object]],
    target_positive_slices: int,
    minimum_positive_patients: int,
) -> bool:
    for organ in ORGAN_MASKS:
        count_key = f"{organ}_positive_slices"
        total_slices = sum(int(row[count_key]) for row in rows)
        positive_patients = sum(int(row[count_key]) > 0 for row in rows)
        if total_slices < target_positive_slices:
            return False
        if positive_patients < minimum_positive_patients:
            return False
    return True


def audit_case(
    case_directory: Path, metadata: dict[str, str]
) -> dict[str, object]:
    ct_path = case_directory / "ct.nii.gz"
    segmentation_directory = case_directory / "segmentations"
    ct_image = nib.load(ct_path)
    shape = tuple(int(value) for value in ct_image.shape)
    if len(shape) != 3:
        raise ValueError(f"Expected a 3D CT at {ct_path}, found shape {shape}")

    row: dict[str, object] = {
        "patient_id": case_directory.name,
        "source_split": metadata.get("split", ""),
        "study_type": metadata.get("study_type", ""),
        "width": shape[0],
        "height": shape[1],
        "slices": shape[2],
        "spacing_x": round(float(ct_image.header.get_zooms()[0]), 4),
        "spacing_y": round(float(ct_image.header.get_zooms()[1]), 4),
        "spacing_z": round(float(ct_image.header.get_zooms()[2]), 4),
    }

    for organ, mask_names in ORGAN_MASKS.items():
        mask_paths = [
            segmentation_directory / f"{mask_name}.nii.gz"
            for mask_name in mask_names
        ]
        missing = [path.name for path in mask_paths if not path.exists()]
        row[f"{organ}_masks_complete"] = not missing
        row[f"{organ}_missing_masks"] = ";".join(missing)
        row[f"{organ}_positive_slices"] = (
            positive_slices(mask_paths, shape) if not missing else 0
        )

    return row


def write_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_summary(
    rows: list[dict[str, object]],
    source_case_count: int,
    all_required_files_present: bool,
    target_positive_slices: int,
    minimum_positive_patients: int,
) -> dict[str, object]:
    organs: dict[str, dict[str, int]] = {}
    for organ in ORGAN_MASKS:
        complete_key = f"{organ}_masks_complete"
        count_key = f"{organ}_positive_slices"
        organs[organ] = {
            "patients_with_complete_masks": sum(
                bool(row[complete_key]) for row in rows
            ),
            "patients_with_positive_slices": sum(
                int(row[count_key]) > 0 for row in rows
            ),
            "total_positive_slices": sum(int(row[count_key]) for row in rows),
        }
    return {
        "source_case_count": source_case_count,
        "audited_patient_count": len(rows),
        "excluded_cases": EXCLUDED_CASES,
        "all_required_files_present": all_required_files_present,
        "feasibility_thresholds": {
            "positive_slices_per_organ": target_positive_slices,
            "positive_patients_per_organ": minimum_positive_patients,
        },
        "thresholds_met": thresholds_met(
            rows, target_positive_slices, minimum_positive_patients
        ),
        "organs": organs,
    }


def main() -> None:
    arguments = parse_arguments()
    dataset_root = arguments.dataset_root.resolve()
    output_directory = arguments.output_dir.resolve()
    output_directory.mkdir(parents=True, exist_ok=True)

    case_directories = find_cases(dataset_root)
    source_case_count = len(case_directories)
    metadata_by_id = load_metadata(dataset_root)
    all_required_files_present = required_files_present(case_directories)
    case_directories = [
        case_directory
        for case_directory in case_directories
        if case_directory.name not in EXCLUDED_CASES
    ]
    case_directories.sort(
        key=lambda path: (case_priority(path, metadata_by_id), path.name)
    )
    print(f"Found {source_case_count} source cases", flush=True)
    print(
        f"All required files present: {all_required_files_present}",
        flush=True,
    )
    for case_id, reason in EXCLUDED_CASES.items():
        print(f"Excluding {case_id}: {reason}", flush=True)
    rows = []
    for index, case_directory in enumerate(case_directories, start=1):
        rows.append(
            audit_case(
                case_directory,
                metadata_by_id.get(case_directory.name, {}),
            )
        )
        if index % 25 == 0 or index == len(case_directories):
            print(
                f"Audited {index}/{len(case_directories)} candidate cases",
                flush=True,
            )
        if thresholds_met(
            rows,
            arguments.target_positive_slices,
            arguments.minimum_positive_patients,
        ):
            print("All feasibility thresholds reached", flush=True)
            break

    csv_path = output_directory / "source_audit.csv"
    summary_path = output_directory / "source_audit_summary.json"
    write_csv(rows, csv_path)
    summary = build_summary(
        rows,
        source_case_count,
        all_required_files_present,
        arguments.target_positive_slices,
        arguments.minimum_positive_patients,
    )
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
