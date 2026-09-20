import unittest

import numpy as np
import torch
from PIL import Image

from multiorgan_extension.web_interface import (
    DEFAULT_CASE_NAME,
    ORGAN_NAMES,
    MultiOrganUNet,
    calculate_per_class_metrics,
    colorize_labels,
    create_overlay,
    extract_editor_mask,
    filter_labels,
    load_prepared_case,
    make_organ_editor_value,
    prepare_image,
)


class MultiOrganWebTests(unittest.TestCase):
    def test_model_has_six_output_classes(self) -> None:
        model = MultiOrganUNet(base=4).eval()
        with torch.no_grad():
            output = model(torch.zeros(1, 1, 256, 256))
        self.assertEqual(tuple(output.shape), (1, 6, 256, 256))

    def test_image_preparation_returns_expected_shape(self) -> None:
        image = Image.new("L", (80, 120), 100)
        display, tensor = prepare_image(image)
        self.assertEqual(display.size, (256, 256))
        self.assertEqual(tuple(tensor.shape), (1, 1, 256, 256))

    def test_organ_filter_keeps_only_selected_labels(self) -> None:
        labels = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint8)
        filtered = filter_labels(labels, ["heart", "spleen"])
        self.assertEqual(set(np.unique(filtered)), {0, 2, 5})

    def test_color_mask_and_overlay_keep_image_size(self) -> None:
        labels = np.zeros((256, 256), dtype=np.uint8)
        labels[20:80, 30:90] = 1
        image = Image.new("L", (256, 256), 100)
        colored = colorize_labels(labels)
        overlay = create_overlay(image, labels, ORGAN_NAMES, 0.45)
        self.assertEqual(colored.size, image.size)
        self.assertEqual(overlay.size, image.size)

    def test_perfect_masks_have_dice_and_iou_one(self) -> None:
        target = np.zeros((8, 8), dtype=np.uint8)
        target[2:6, 2:6] = 3
        metrics = calculate_per_class_metrics(target, target)
        self.assertEqual(metrics["liver"]["dice"], 1.0)
        self.assertEqual(metrics["liver"]["iou"], 1.0)

    def test_editor_layer_preserves_selected_organ(self) -> None:
        labels = np.zeros((256, 256), dtype=np.uint8)
        labels[30:80, 40:90] = 4
        state = {
            "image": np.full((256, 256), 100, dtype=np.uint8),
            "labels": labels,
        }
        editor_value = make_organ_editor_value(state, "kidneys")
        extracted = extract_editor_mask(editor_value)
        self.assertTrue(np.array_equal(extracted, labels == 4))

    def test_default_prepared_case_is_available(self) -> None:
        image, state, message = load_prepared_case(DEFAULT_CASE_NAME)
        self.assertEqual(image.size, (256, 256))
        self.assertEqual(state["source"], "prepared_test")
        self.assertIn(DEFAULT_CASE_NAME, message)


if __name__ == "__main__":
    unittest.main()
