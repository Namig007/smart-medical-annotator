import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from predict import (
    calculate_dice,
    create_binary_prediction,
    create_prediction_figure,
    open_review_file,
    save_prediction_record,
)


class PredictionTests(unittest.TestCase):
    def test_probability_map_becomes_original_size_binary_mask(self) -> None:
        probabilities = np.array(
            [[0.1, 0.8], [0.7, 0.2]], dtype=np.float32
        )

        prediction = create_binary_prediction(probabilities, (8, 6), 0.5)
        values = set(np.unique(np.asarray(prediction)).tolist())

        self.assertEqual(prediction.size, (8, 6))
        self.assertEqual(values, {0, 255})

    def test_dice_is_one_for_matching_masks(self) -> None:
        mask = np.array([[False, True], [True, False]])

        self.assertEqual(calculate_dice(mask, mask), 1.0)

    def test_prediction_record_is_updated_without_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / "predictions.csv"
            first_record = self.make_record("0.8000")
            second_record = self.make_record("0.9000")

            save_prediction_record(first_record, csv_path)
            save_prediction_record(second_record, csv_path)

            with csv_path.open(newline="", encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["dice_score"], "0.9000")

    def test_review_figure_has_four_panels(self) -> None:
        image = np.zeros((8, 8), dtype=np.uint8)
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True

        figure = create_prediction_figure("case_1", image, mask, mask, 1.0)

        self.assertEqual(len(figure.axes), 4)
        plt.close(figure)

    def test_windows_image_opener_is_used(self) -> None:
        review_path = Path("review.png")

        with patch("predict.os.name", "nt"), patch(
            "predict.os.startfile", create=True
        ) as start_file:
            opened = open_review_file(review_path)

        self.assertTrue(opened)
        start_file.assert_called_once_with(review_path)

    @staticmethod
    def make_record(dice: str) -> dict[str, str]:
        return {
            "case_id": "case_1",
            "prediction_path": "dataset/predictions/case_1.png",
            "model_version": "lung_unet_epoch_9",
            "threshold": "0.5",
            "prediction_date": "2026-09-12T12:00:00+02:00",
            "split": "validation",
            "dice_score": dice,
        }


if __name__ == "__main__":
    unittest.main()
