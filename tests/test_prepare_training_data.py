import unittest

from scripts.prepare_training_data import parse_case_ids, split_case_ids


class DataSplitTests(unittest.TestCase):
    def test_reads_case_ids_from_dataset_page(self) -> None:
        page = (
            "<a href='MCUCXR_0001_0.png'>first</a>"
            '<a href="MCUCXR_0104_1.png">second</a>'
        )

        self.assertEqual(
            parse_case_ids(page), ["MCUCXR_0001_0", "MCUCXR_0104_1"]
        )

    def test_stratified_split_has_expected_sizes(self) -> None:
        normal_cases = [f"MCUCXR_{number:04}_0" for number in range(80)]
        tuberculosis_cases = [f"MCUCXR_{number:04}_1" for number in range(58)]
        assignments = split_case_ids(normal_cases + tuberculosis_cases)

        counts = {
            split: list(assignments.values()).count(split)
            for split in ("train", "validation", "test")
        }

        self.assertEqual(len(assignments), 138)
        self.assertEqual(counts, {"train": 97, "validation": 21, "test": 20})

    def test_split_is_reproducible(self) -> None:
        case_ids = [f"MCUCXR_{number:04}_{number % 2}" for number in range(40)]

        self.assertEqual(split_case_ids(case_ids), split_case_ids(case_ids))


if __name__ == "__main__":
    unittest.main()
