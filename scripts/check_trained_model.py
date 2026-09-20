import sys
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dataset_loader import LungDataset
from train_model import dice_score
from unet import SmallUNet


CHECKPOINT_PATH = PROJECT_ROOT / "models" / "lung_unet.pt"


def main() -> None:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError("Model checkpoint not found. Run train_model.py first.")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model = SmallUNet()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    validation_dataset = LungDataset("validation")
    sample = validation_dataset[0]
    image = torch.from_numpy(sample["image"]).unsqueeze(0)
    mask = torch.from_numpy(sample["mask"]).unsqueeze(0)

    with torch.no_grad():
        output = model(image)

    print(f"PASS: checkpoint loaded from epoch {checkpoint['epoch']}.")
    print(f"Saved validation Dice: {checkpoint['validation_dice']:.4f}")
    print(f"Sample case: {sample['case_id']}")
    print(f"Input shape: {tuple(image.shape)}")
    print(f"Output shape: {tuple(output.shape)}")
    print(f"Sample Dice: {dice_score(output, mask):.4f}")


if __name__ == "__main__":
    main()
