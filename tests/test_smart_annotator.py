import csv
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from smart_annotator import (
    VALIDATION_CASE_IDS,
    approve_annotation,
    calculate_correction_metrics,
    load_case,
    load_most_uncertain_case,
    make_editor_value,
    next_case,
    save_assisted_record,
)


class SmartAnnotatorTests(unittest.TestCase):
    def test_only_validation_cases_are_available(self) -> None:
        self.assertEqual(len(VALIDATION_CASE_IDS), 21)
        self.assertIn("MCUCXR_0019_0", VALIDATION_CASE_IDS)

    def test_load_case_creates_empty_editable_layer(self) -> None:
        editor_value, state, message = load_case(VALIDATION_CASE_IDS[0])
        layer = np.asarray(editor_value["layers"][0])

        self.assertEqual(state["case_id"], VALIDATION_CASE_IDS[0])
        self.assertEqual(layer[:, :, 3].max(), 0)
        self.assertIn("Press Predict", message)

    def test_editor_value_displays_mask_in_red(self) -> None:
        background = Image.new("RGB", (8, 6), "black")
        mask = Image.new("L", (8, 6), 0)
        mask.putpixel((3, 2), 255)

        editor_value = make_editor_value(background, mask)
        layer = np.asarray(editor_value["layers"][0])

        self.assertEqual(layer[2, 3, 0], 255)
        self.assertEqual(layer[2, 3, 3], 140)
        self.assertEqual(layer[0, 0, 3], 0)

    def test_next_case_moves_forward(self) -> None:
        next_id, _, state, _, preview = next_case(VALIDATION_CASE_IDS[0])

        self.assertEqual(next_id, VALIDATION_CASE_IDS[1])
        self.assertEqual(state["case_id"], next_id)
        self.assertIsNone(preview)

    def test_record_is_updated_without_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "records.csv"
            record = self.make_record("first")
            save_assisted_record(record, csv_path)
            save_assisted_record(self.make_record("updated"), csv_path)

            with csv_path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["notes"], "updated")

    def test_correction_pixels_are_counted(self) -> None:
        prediction = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        final_mask = np.array([[255, 255], [0, 0]], dtype=np.uint8)

        corrections = calculate_correction_metrics(prediction, final_mask)

        self.assertEqual(corrections["added_pixels"], 1)
        self.assertEqual(corrections["removed_pixels"], 1)
        self.assertEqual(corrections["changed_pixels"], 2)
        self.assertEqual(corrections["correction_percent"], 50.0)

    def test_most_uncertain_unapproved_case_is_selected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            ranking_path = temporary_path / "ranking.csv"
            assisted_path = temporary_path / "assisted.csv"

            with ranking_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(
                    csv_file,
                    fieldnames=[
                        "rank",
                        "case_id",
                        "uncertainty_score",
                        "model_version",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "rank": "1",
                        "case_id": VALIDATION_CASE_IDS[0],
                        "uncertainty_score": "0.8",
                        "model_version": "model_1",
                    }
                )
                writer.writerow(
                    {
                        "rank": "2",
                        "case_id": VALIDATION_CASE_IDS[1],
                        "uncertainty_score": "0.7",
                        "model_version": "model_1",
                    }
                )

            with assisted_path.open("w", newline="", encoding="utf-8") as csv_file:
                writer = csv.DictWriter(
                    csv_file, fieldnames=["case_id", "annotation_status"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_id": VALIDATION_CASE_IDS[0],
                        "annotation_status": "approved",
                    }
                )

            with patch(
                "smart_annotator.UNCERTAINTY_RANKING_PATH", ranking_path
            ), patch("smart_annotator.ASSISTED_METADATA_PATH", assisted_path):
                selected_id, _, state, message, _ = load_most_uncertain_case()

        self.assertEqual(selected_id, VALIDATION_CASE_IDS[1])
        self.assertEqual(state["case_id"], selected_id)
        self.assertIn("most uncertain", message)

    def test_unchanged_prediction_is_saved_as_approved(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            prediction_display = Image.new("L", (8, 6), 0)
            for x in range(2, 6):
                for y in range(1, 5):
                    prediction_display.putpixel((x, y), 255)

            editor_value = make_editor_value(
                Image.new("RGB", (8, 6), "black"), prediction_display
            )
            prediction_path = (
                temporary_path
                / "dataset"
                / "predictions"
                / "MCUCXR_0019_0.png"
            )
            prediction_path.parent.mkdir(parents=True)
            prediction_display.resize(
                (16, 12), Image.Resampling.NEAREST
            ).save(prediction_path)
            state = {
                "case_id": "MCUCXR_0019_0",
                "original_size": (16, 12),
                "display_size": (8, 6),
                "started_at": time.time(),
                "prediction_path": str(prediction_path),
                "model_version": "lung_unet_epoch_9",
                "prediction_display_mask": prediction_display,
            }

            with patch(
                "smart_annotator.APPROVED_MASK_DIRECTORY",
                temporary_path / "approved",
            ), patch(
                "smart_annotator.ASSISTED_METADATA_PATH",
                temporary_path / "records.csv",
            ), patch(
                "smart_annotator.PROJECT_ROOT",
                temporary_path,
            ):
                message, final_mask = approve_annotation(
                    editor_value, state, "Student", "assessable", "unchanged"
                )

            with (temporary_path / "records.csv").open(
                newline="", encoding="utf-8"
            ) as csv_file:
                row = next(csv.DictReader(csv_file))

            self.assertEqual(final_mask.size, (16, 12))
            self.assertEqual(row["accepted_without_editing"], "yes")
            self.assertEqual(row["changed_pixels"], "0")
            self.assertIn("Saved and approved", message)

    @staticmethod
    def make_record(notes: str) -> dict[str, str]:
        return {
            "case_id": "MCUCXR_0019_0",
            "original_prediction_path": "dataset/predictions/MCUCXR_0019_0.png",
            "final_mask_path": "dataset/approved_masks/MCUCXR_0019_0.png",
            "annotator": "Student",
            "annotation_status": "approved",
            "annotation_method": "ai_assisted",
            "model_version": "lung_unet_epoch_9",
            "threshold": "0.5",
            "annotation_date": "2026-09-13T12:00:00+02:00",
            "time_minutes": "1.0",
            "accepted_without_editing": "yes",
            "quality_status": "assessable",
            "added_pixels": "0",
            "removed_pixels": "0",
            "changed_pixels": "0",
            "correction_percent": "0.0000",
            "notes": notes,
        }


if __name__ == "__main__":
    unittest.main()
