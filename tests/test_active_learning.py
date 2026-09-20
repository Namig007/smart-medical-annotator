import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rank_uncertain_cases import calculate_uncertainty, save_ranking


class ActiveLearningTests(unittest.TestCase):
    def test_half_probability_is_most_uncertain(self) -> None:
        uncertain = np.full((4, 4), 0.5, dtype=np.float32)
        confident = np.zeros((4, 4), dtype=np.float32)

        self.assertEqual(calculate_uncertainty(uncertain), 1.0)
        self.assertEqual(calculate_uncertainty(confident), 0.0)

    def test_ranking_is_saved_highest_first(self) -> None:
        rows = [
            {
                "case_id": "case_low",
                "uncertainty_score": "0.100000",
                "model_version": "model_1",
            },
            {
                "case_id": "case_high",
                "uncertainty_score": "0.800000",
                "model_version": "model_1",
            },
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "ranking.csv"
            save_ranking(rows, output_path)
            with output_path.open(newline="", encoding="utf-8") as csv_file:
                saved_rows = list(csv.DictReader(csv_file))

        self.assertEqual(saved_rows[0]["rank"], "1")
        self.assertEqual(saved_rows[0]["case_id"], "case_high")


if __name__ == "__main__":
    unittest.main()
