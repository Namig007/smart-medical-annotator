import unittest

import torch

from train_model import dice_score, segmentation_loss
from unet import SmallUNet


class UNetTests(unittest.TestCase):
    def test_output_has_same_size_as_input(self) -> None:
        model = SmallUNet()
        images = torch.randn(2, 1, 64, 64)

        output = model(images)

        self.assertEqual(output.shape, (2, 1, 64, 64))

    def test_loss_supports_backpropagation(self) -> None:
        model = SmallUNet()
        images = torch.randn(1, 1, 32, 32)
        masks = torch.randint(0, 2, (1, 1, 32, 32)).float()

        loss = segmentation_loss(model(images), masks)
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.output_layer.weight.grad)

    def test_dice_score_is_one_for_perfect_prediction(self) -> None:
        masks = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
        logits = torch.tensor([[[[-10.0, 10.0], [10.0, -10.0]]]])

        self.assertAlmostEqual(dice_score(logits, masks), 1.0)


if __name__ == "__main__":
    unittest.main()
