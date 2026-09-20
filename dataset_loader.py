import csv
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SPLITS_PATH = PROJECT_ROOT / "dataset" / "splits.csv"
VALID_SPLITS = {"train", "validation", "test"}


class LungDataset:
    """Load paired chest X-rays and binary lung masks."""

    def __init__(
        self,
        split: str,
        image_size: tuple[int, int] = (256, 256),
        splits_path: Path = DEFAULT_SPLITS_PATH,
        project_root: Path = PROJECT_ROOT,
        cache: bool = False,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"Split must be one of: {', '.join(sorted(VALID_SPLITS))}")
        if image_size[0] <= 0 or image_size[1] <= 0:
            raise ValueError("Image size must contain positive numbers")
        if not splits_path.is_file():
            raise FileNotFoundError(
                f"Split file not found: {splits_path}. Run prepare_training_data.py first."
            )

        with splits_path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))

        self.rows = [row for row in rows if row["split"] == split]
        self.image_size = image_size
        self.project_root = project_root

        if not self.rows:
            raise ValueError(f"No cases found for the {split} split")

        self.cached_samples = None
        if cache:
            self.cached_samples = [self._load_sample(row) for row in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, str | np.ndarray]:
        if self.cached_samples is not None:
            return self.cached_samples[index]
        return self._load_sample(self.rows[index])

    def _load_sample(self, row: dict[str, str]) -> dict[str, str | np.ndarray]:
        image_path = self.project_root / row["image_path"]
        mask_path = self.project_root / row["mask_path"]

        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

        with Image.open(image_path) as image_file:
            image = image_file.convert("L").resize(
                self.image_size, Image.Resampling.BILINEAR
            )
        with Image.open(mask_path) as mask_file:
            mask = mask_file.convert("L").resize(
                self.image_size, Image.Resampling.NEAREST
            )

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask) > 127).astype(np.float32)

        return {
            "case_id": row["case_id"],
            "image": image_array[np.newaxis, :, :],
            "mask": mask_array[np.newaxis, :, :],
        }
