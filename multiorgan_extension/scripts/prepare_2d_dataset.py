"""Prepare the five-organ 2D CT dataset used by the project.

The script keeps every patient in exactly one split, selects 5,000 unique
axial slices and writes a grayscale CT image and one multi-class mask for each
slice. It does not perform augmentation; augmentation belongs to training.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image


SEED = 42
IMAGE_SIZE = (256, 256)
HU_MIN = -1000.0
HU_MAX = 1000.0
MIN_ORGAN_PIXELS = 25

ORGANS = {
    "lungs": [
        "lung_lower_lobe_left.nii.gz",
        "lung_lower_lobe_right.nii.gz",
        "lung_middle_lobe_right.nii.gz",
        "lung_upper_lobe_left.nii.gz",
        "lung_upper_lobe_right.nii.gz",
    ],
    "heart": [
        "heart_atrium_left.nii.gz",
        "heart_atrium_right.nii.gz",
        "heart_myocardium.nii.gz",
        "heart_ventricle_left.nii.gz",
        "heart_ventricle_right.nii.gz",
    ],
    "liver": ["liver.nii.gz"],
    "kidneys": ["kidney_left.nii.gz", "kidney_right.nii.gz"],
    "spleen": ["spleen.nii.gz"],
}
LABELS = {name: number for number, name in enumerate(ORGANS, start=1)}
SPLIT_TARGETS = {"train": 3500, "validation": 750, "test": 750}
ORGAN_TARGETS = {"train": 700, "validation": 150, "test": 150}
SPLIT_SIZES = {"train": 78, "validation": 17, "test": 17}


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=project / ".downloads" / "totalsegmentator_selected" / "Totalsegmentator_dataset",
    )
    parser.add_argument(
        "--audit-csv",
        type=Path,
        default=project / "multiorgan_extension" / "data" / "source_audit.csv",
    )
    parser.add_argument(
        "--extension-root",
        type=Path,
        default=project / "multiorgan_extension",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-archive", action="store_true")
    return parser.parse_args()


def read_audit(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows = [row for row in rows if row["patient_id"] != "s0864"]
    if len(rows) != 112:
        raise ValueError(f"Expected 112 audited usable patients, found {len(rows)}")
    return sorted(rows, key=lambda row: row["patient_id"])


def make_subject_splits(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """Find a deterministic shuffle whose three splits cover every organ."""
    for trial_seed in range(SEED, SEED + 1000):
        shuffled = rows.copy()
        random.Random(trial_seed).shuffle(shuffled)
        splits = {
            "train": shuffled[:78],
            "validation": shuffled[78:95],
            "test": shuffled[95:112],
        }
        suitable = True
        for split, split_rows in splits.items():
            minimum = ORGAN_TARGETS[split]
            for organ in ORGANS:
                positive_slices = sum(int(row[f"{organ}_positive_slices"]) for row in split_rows)
                positive_patients = sum(int(row[f"{organ}_positive_slices"]) > 0 for row in split_rows)
                wanted_patients = 40 if split == "train" else 10
                if positive_slices < minimum * 2 or positive_patients < wanted_patients:
                    suitable = False
                    break
            if not suitable:
                break
        if suitable:
            print(f"Subject split seed: {trial_seed}", flush=True)
            return splits
    raise RuntimeError("Could not find a patient split with sufficient organ coverage")


def save_subject_splits(path: Path, splits: dict[str, list[dict[str, str]]]) -> None:
    fields = [
        "patient_id",
        "split",
        "study_type",
        "source_split",
        *[f"{organ}_positive_slices" for organ in ORGANS],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split in SPLIT_TARGETS:
            for row in sorted(splits[split], key=lambda item: item["patient_id"]):
                writer.writerow({field: split if field == "split" else row[field] for field in fields})


def mask_slice_pixel_counts(path: Path) -> np.ndarray:
    data = np.asarray(nib.load(path).dataobj, dtype=np.uint8)
    counts = np.count_nonzero(data, axis=(0, 1)).astype(np.int64)
    del data
    return counts


def collect_candidates(
    source_root: Path, splits: dict[str, list[dict[str, str]]]
) -> dict[str, list[dict[str, object]]]:
    candidates: dict[str, list[dict[str, object]]] = {name: [] for name in SPLIT_TARGETS}
    total_patients = sum(map(len, splits.values()))
    done = 0
    for split, rows in splits.items():
        for row in rows:
            patient_id = row["patient_id"]
            segmentations = source_root / patient_id / "segmentations"
            organ_counts: dict[str, np.ndarray] = {}
            for organ, filenames in ORGANS.items():
                combined = None
                for filename in filenames:
                    counts = mask_slice_pixel_counts(segmentations / filename)
                    combined = counts if combined is None else combined + counts
                organ_counts[organ] = combined

            slice_count = len(next(iter(organ_counts.values())))
            for z_index in range(slice_count):
                pixels = {organ: int(values[z_index]) for organ, values in organ_counts.items()}
                visible = [organ for organ, count in pixels.items() if count >= MIN_ORGAN_PIXELS]
                if visible:
                    candidates[split].append(
                        {
                            "patient_id": patient_id,
                            "study_type": row["study_type"],
                            "slice_index": z_index,
                            "pixels": pixels,
                            "visible": visible,
                        }
                    )
            done += 1
            print(
                f"Candidate scan: {done}/{total_patients} patients ({patient_id}, {split})",
                flush=True,
            )
    return candidates


def select_split_candidates(
    candidates: list[dict[str, object]], split: str
) -> list[dict[str, object]]:
    target_total = SPLIT_TARGETS[split]
    target_per_organ = ORGAN_TARGETS[split]
    rng = random.Random(f"{SEED}-{split}")
    selected: dict[tuple[str, int], dict[str, object]] = {}
    patient_counts: Counter[str] = Counter()
    organ_counts: Counter[str] = Counter()
    patient_total = len({str(item["patient_id"]) for item in candidates})
    patient_cap = math.ceil(target_total / patient_total * 2.0)

    shuffled = candidates.copy()
    rng.shuffle(shuffled)
    by_organ = {
        organ: [item for item in shuffled if organ in item["visible"]]
        for organ in ORGANS
    }
    organ_order = sorted(ORGANS, key=lambda organ: len(by_organ[organ]))

    def add(item: dict[str, object]) -> bool:
        key = (str(item["patient_id"]), int(item["slice_index"]))
        if key in selected:
            return False
        selected[key] = item
        patient_counts[str(item["patient_id"])] += 1
        organ_counts.update(item["visible"])
        return True

    # First satisfy every organ quota. Existing selected multi-organ slices count
    # toward all visible organs.
    for organ in organ_order:
        for use_cap in (True, False):
            for item in by_organ[organ]:
                if organ_counts[organ] >= target_per_organ:
                    break
                if use_cap and patient_counts[str(item["patient_id"])] >= patient_cap:
                    continue
                add(item)
            if organ_counts[organ] >= target_per_organ:
                break
        if organ_counts[organ] < target_per_organ:
            raise RuntimeError(f"Not enough {organ} slices in {split}")

    # Fill the remaining positions with any positive slice while retaining broad
    # patient representation where possible.
    for use_cap in (True, False):
        for item in shuffled:
            if len(selected) >= target_total:
                break
            if use_cap and patient_counts[str(item["patient_id"])] >= patient_cap:
                continue
            add(item)
        if len(selected) >= target_total:
            break
    if len(selected) != target_total:
        raise RuntimeError(f"Selected {len(selected)} of {target_total} required {split} slices")

    output = list(selected.values())
    output.sort(key=lambda item: (str(item["patient_id"]), int(item["slice_index"])))
    return output


def load_mask_slices(mask_path: Path, z_indices: list[int]) -> np.ndarray:
    volume = np.asarray(nib.load(mask_path).dataobj, dtype=np.uint8)
    selected = volume[:, :, z_indices] > 0
    del volume
    return np.moveaxis(selected, 2, 0)


def render_dataset(
    source_root: Path,
    output_root: Path,
    selected_by_split: dict[str, list[dict[str, object]]],
) -> tuple[list[dict[str, object]], int]:
    manifest: list[dict[str, object]] = []
    overlap_pixels = 0
    selected_by_patient: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for split, items in selected_by_split.items():
        for item in items:
            selected_by_patient[(split, str(item["patient_id"]))].append(item)

    total_patients = len(selected_by_patient)
    for patient_number, ((split, patient_id), items) in enumerate(
        sorted(selected_by_patient.items()), start=1
    ):
        indices = [int(item["slice_index"]) for item in items]
        patient_root = source_root / patient_id
        segmentations = patient_root / "segmentations"
        first_mask = nib.load(segmentations / next(iter(ORGANS.values()))[0])
        x_size, y_size, _ = first_mask.shape
        label_slices = np.zeros((len(indices), x_size, y_size), dtype=np.uint8)

        for organ, filenames in ORGANS.items():
            combined = np.zeros_like(label_slices, dtype=bool)
            for filename in filenames:
                combined |= load_mask_slices(segmentations / filename, indices)
            overlap_pixels += int(np.count_nonzero(combined & (label_slices > 0)))
            label_slices[combined] = LABELS[organ]

        ct_volume = np.asarray(nib.load(patient_root / "ct.nii.gz").dataobj, dtype=np.float32)
        ct_slices = np.moveaxis(ct_volume[:, :, indices], 2, 0)
        del ct_volume
        ct_slices = np.clip(ct_slices, HU_MIN, HU_MAX)
        ct_slices = ((ct_slices - HU_MIN) * (255.0 / (HU_MAX - HU_MIN))).astype(np.uint8)

        image_dir = output_root / "images" / split
        mask_dir = output_root / "masks" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        for local_index, item in enumerate(items):
            z_index = int(item["slice_index"])
            filename = f"{patient_id}_z{z_index:04d}.png"
            # Rotating both arrays gives a conventional axial view without
            # changing the image-to-mask relationship.
            image_array = np.rot90(ct_slices[local_index])
            mask_array = np.rot90(label_slices[local_index])
            image = Image.fromarray(image_array, mode="L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            mask = Image.fromarray(mask_array, mode="L").resize(IMAGE_SIZE, Image.Resampling.NEAREST)
            image_path = image_dir / filename
            mask_path = mask_dir / filename
            image.save(image_path, optimize=True)
            mask.save(mask_path, optimize=True)

            row: dict[str, object] = {
                "patient_id": patient_id,
                "split": split,
                "slice_index": z_index,
                "study_type": item["study_type"],
                "image_path": image_path.as_posix(),
                "mask_path": mask_path.as_posix(),
            }
            for organ in ORGANS:
                row[f"has_{organ}"] = int(organ in item["visible"])
                row[f"source_{organ}_pixels"] = item["pixels"][organ]
            manifest.append(row)

        print(
            f"Rendering: {patient_number}/{total_patients} patients ({patient_id}, {len(items)} slices)",
            flush=True,
        )
    return manifest, overlap_pixels


def save_manifest(path: Path, rows: list[dict[str, object]], extension_root: Path) -> None:
    fields = [
        "patient_id",
        "split",
        "slice_index",
        "study_type",
        "image_path",
        "mask_path",
        *[value for organ in ORGANS for value in (f"has_{organ}", f"source_{organ}_pixels")],
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            clean = dict(row)
            clean["image_path"] = Path(str(row["image_path"])).relative_to(extension_root).as_posix()
            clean["mask_path"] = Path(str(row["mask_path"])).relative_to(extension_root).as_posix()
            writer.writerow(clean)


def create_summary(
    path: Path,
    splits: dict[str, list[dict[str, str]]],
    candidates: dict[str, list[dict[str, object]]],
    selected: dict[str, list[dict[str, object]]],
    overlap_pixels: int,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "status": "prepared",
        "source": "TotalSegmentator v1.0",
        "excluded_patient": "s0864 (corrupted source CT)",
        "split_seed": SEED,
        "image_size": list(IMAGE_SIZE),
        "ct_window_hu": [HU_MIN, HU_MAX],
        "minimum_source_organ_pixels": MIN_ORGAN_PIXELS,
        "class_labels": {"background": 0, **LABELS},
        "total_patients": sum(len(value) for value in splits.values()),
        "total_slices": sum(len(value) for value in selected.values()),
        "source_overlap_pixels_resolved_by_label_order": overlap_pixels,
        "splits": {},
    }
    for split in SPLIT_TARGETS:
        summary["splits"][split] = {
            "patients": len(splits[split]),
            "available_positive_slices": len(candidates[split]),
            "selected_slices": len(selected[split]),
            "selected_organ_positive_slices": {
                organ: sum(organ in item["visible"] for item in selected[split]) for organ in ORGANS
            },
        }
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def create_archive(extension_root: Path, archive_path: Path) -> None:
    included = [
        extension_root / "data" / "prepared",
        extension_root / "data" / "prepared_manifest.csv",
        extension_root / "data" / "subject_splits.csv",
        extension_root / "data" / "data_preparation_summary.json",
        extension_root / "data" / "prepared_dataset_validation.json",
        extension_root / "data" / "label_map.json",
    ]
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
        for item in included:
            if not item.exists():
                continue
            paths = item.rglob("*") if item.is_dir() else [item]
            for path in paths:
                if path.is_file():
                    archive.write(path, path.relative_to(extension_root))
    print(f"Colab archive: {archive_path} ({archive_path.stat().st_size / 1024**2:.1f} MiB)", flush=True)


def main() -> None:
    args = parse_args()
    extension_root = args.extension_root.resolve()
    data_root = extension_root / "data"
    prepared_root = data_root / "prepared"
    archive_path = data_root / "multiorgan_2d_colab.zip"
    if not args.source_root.exists():
        raise FileNotFoundError(f"Source dataset not found: {args.source_root}")
    if prepared_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output already exists: {prepared_root}. Use --overwrite to replace it.")
        shutil.rmtree(prepared_root)
    if archive_path.exists() and args.overwrite:
        archive_path.unlink()
    data_root.mkdir(parents=True, exist_ok=True)

    rows = read_audit(args.audit_csv)
    splits = make_subject_splits(rows)
    save_subject_splits(data_root / "subject_splits.csv", splits)
    print("Scanning source masks for eligible slices...", flush=True)
    candidates = collect_candidates(args.source_root, splits)
    selected = {
        split: select_split_candidates(candidates[split], split) for split in SPLIT_TARGETS
    }
    for split, items in selected.items():
        counts = {organ: sum(organ in item["visible"] for item in items) for organ in ORGANS}
        print(f"Selected {split}: {len(items)} slices; organ positives {counts}", flush=True)

    manifest, overlap_pixels = render_dataset(args.source_root, prepared_root, selected)
    save_manifest(data_root / "prepared_manifest.csv", manifest, extension_root)
    (data_root / "label_map.json").write_text(
        json.dumps({"background": 0, **LABELS}, indent=2) + "\n", encoding="utf-8"
    )
    summary = create_summary(
        data_root / "data_preparation_summary.json", splits, candidates, selected, overlap_pixels
    )
    print(json.dumps(summary, indent=2), flush=True)
    if not args.skip_archive:
        create_archive(extension_root, archive_path)


if __name__ == "__main__":
    main()
