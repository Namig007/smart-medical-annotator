import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dataset_loader import LungDataset


class DatasetLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        (self.root / "images").mkdir()
        (self.root / "masks").mkdir()

        image = np.arange(48, dtype=np.uint8).reshape(6, 8)
        mask = np.zeros((6, 8), dtype=np.uint8)
        mask[1:5, 2:7] = 255
        Image.fromarray(image).save(self.root / "images" / "case_1.png")
        Image.fromarray(mask).save(self.root / "masks" / "case_1.png")

        self.splits_path = self.root / "splits.csv"
        with self.splits_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=["case_id", "image_path", "mask_path", "split"],
            )
            writer.writeheader()
            writer.writerow(
                {
                    "case_id": "case_1",
                    "image_path": "images/case_1.png",
                    "mask_path": "masks/case_1.png",
                    "split": "train",
                }
            )

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_loads_normalized_image_and_binary_mask(self) -> None:
        dataset = LungDataset(
            "train",
            image_size=(4, 4),
            splits_path=self.splits_path,
            project_root=self.root,
        )
        sample = dataset[0]

        self.assertEqual(len(dataset), 1)
        self.assertEqual(sample["case_id"], "case_1")
        self.assertEqual(sample["image"].shape, (1, 4, 4))
        self.assertEqual(sample["mask"].shape, (1, 4, 4))
        self.assertEqual(sample["image"].dtype, np.float32)
        self.assertGreaterEqual(sample["image"].min(), 0.0)
        self.assertLessEqual(sample["image"].max(), 1.0)
        self.assertEqual(set(np.unique(sample["mask"]).tolist()), {0.0, 1.0})

    def test_rejects_unknown_split(self) -> None:
        with self.assertRaisesRegex(ValueError, "Split must be"):
            LungDataset(
                "wrong",
                splits_path=self.splits_path,
                project_root=self.root,
            )

    def test_can_cache_resized_samples(self) -> None:
        dataset = LungDataset(
            "train",
            image_size=(4, 4),
            splits_path=self.splits_path,
            project_root=self.root,
            cache=True,
        )

        self.assertEqual(dataset[0]["image"].shape, (1, 4, 4))
        self.assertIs(dataset[0], dataset[0])


if __name__ == "__main__":
    unittest.main()
