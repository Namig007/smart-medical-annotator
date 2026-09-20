import unittest

import numpy as np

from evaluate_annotation_workflow import mask_dice, summarize_times


class AnnotationEvaluationTests(unittest.TestCase):
    def test_mask_dice_for_partial_overlap(self) -> None:
        first = np.array([[True, True], [False, False]])
        second = np.array([[True, False], [True, False]])

        self.assertAlmostEqual(mask_dice(first, second), 0.5)

    def test_time_summary(self) -> None:
        rows = [{"time_minutes": "5"}, {"time_minutes": "10"}]

        summary = summarize_times(rows)

        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["mean"], 7.5)
        self.assertEqual(summary["median"], 7.5)

    def test_empty_time_summary(self) -> None:
        self.assertEqual(
            summarize_times([]), {"count": 0, "mean": 0.0, "median": 0.0}
        )


if __name__ == "__main__":
    unittest.main()
