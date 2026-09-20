import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from visualize_annotation import create_review_figure, load_image_and_mask


class VisualizationTests(unittest.TestCase):
    def test_load_image_and_mask(self) -> None:
        image, mask = load_image_and_mask("MCUCXR_0001_0")

        self.assertEqual(image.shape, (4020, 4892))
        self.assertEqual(mask.shape, image.shape)
        self.assertEqual(mask.dtype.name, "bool")
        self.assertTrue(mask.any())

    def test_review_figure_can_be_saved(self) -> None:
        image, mask = load_image_and_mask("MCUCXR_0001_0")
        figure = create_review_figure("MCUCXR_0001_0", image, mask)

        self.assertEqual(len(figure.axes), 3)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "review.png"
            figure.savefig(output_path)
            self.assertTrue(output_path.is_file())
            self.assertGreater(output_path.stat().st_size, 0)

    def test_load_expert_mask(self) -> None:
        image, mask = load_image_and_mask("MCUCXR_0104_1", use_expert_mask=True)

        self.assertEqual(mask.shape, image.shape)
        self.assertTrue(mask.any())


if __name__ == "__main__":
    unittest.main()
