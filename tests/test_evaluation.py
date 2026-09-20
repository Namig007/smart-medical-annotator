import unittest

import numpy as np

from evaluate_model import mean_metrics, segmentation_metrics


class EvaluationTests(unittest.TestCase):
    def test_perfect_prediction_has_all_metrics_equal_to_one(self) -> None:
        mask = np.array([[False, True], [True, False]])

        metrics = segmentation_metrics(mask, mask)

        for value in metrics.values():
            self.assertEqual(value, 1.0)

    def test_known_segmentation_metrics(self) -> None:
        prediction = np.array([[True, True], [False, False]])
        target = np.array([[True, False], [True, False]])

        metrics = segmentation_metrics(prediction, target)

        self.assertAlmostEqual(metrics["dice"], 0.5)
        self.assertAlmostEqual(metrics["iou"], 1 / 3)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["sensitivity"], 0.5)

    def test_mean_metrics_averages_rows(self) -> None:
        rows = [
            {name: "1.0" for name in ("dice", "iou", "precision", "sensitivity")},
            {name: "0.0" for name in ("dice", "iou", "precision", "sensitivity")},
        ]

        averages = mean_metrics(rows)

        self.assertEqual(averages["dice"], 0.5)
        self.assertEqual(averages["iou"], 0.5)


if __name__ == "__main__":
    unittest.main()
