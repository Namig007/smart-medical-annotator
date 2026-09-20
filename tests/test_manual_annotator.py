import unittest

import numpy as np
from PIL import Image

from manual_annotator import CASE_IDS, create_binary_mask, load_case


class ManualAnnotatorTests(unittest.TestCase):
    def test_load_case_preserves_original_size_in_state(self) -> None:
        editor_value, state, message = load_case(CASE_IDS[0])

        self.assertEqual(state["case_id"], CASE_IDS[0])
        self.assertEqual(tuple(state["original_size"]), (4892, 4020))
        self.assertEqual(editor_value["background"].size, (1200, 986))
        self.assertIn(CASE_IDS[0], message)

    def test_create_binary_mask_restores_original_resolution(self) -> None:
        layer = np.zeros((10, 12, 4), dtype=np.uint8)
        layer[2:8, 3:9, 0] = 255
        layer[2:8, 3:9, 3] = 140
        editor_value = {"layers": [Image.fromarray(layer)]}

        mask = create_binary_mask(editor_value, (120, 100))

        self.assertEqual(mask.size, (120, 100))
        self.assertEqual(set(np.unique(np.asarray(mask)).tolist()), {0, 255})

    def test_empty_mask_is_rejected(self) -> None:
        empty_layer = Image.new("RGBA", (10, 10), (255, 0, 0, 0))

        with self.assertRaisesRegex(ValueError, "mask is empty"):
            create_binary_mask({"layers": [empty_layer]}, (100, 100))


if __name__ == "__main__":
    unittest.main()
