import csv
from pathlib import Path

import numpy as np
import torch

from dataset_loader import LungDataset
from predict import load_model


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = PROJECT_ROOT / "dataset" / "uncertainty_ranking.csv"


def calculate_uncertainty(probabilities: np.ndarray) -> float:
    if probabilities.ndim != 2:
        raise ValueError("The probability map must be two-dimensional")
    pixel_uncertainty = 1.0 - 2.0 * np.abs(probabilities - 0.5)
    return float(np.clip(pixel_uncertainty, 0.0, 1.0).mean())


def save_ranking(rows: list[dict[str, str]], output_path: Path) -> None:
    rows.sort(key=lambda row: float(row["uncertainty_score"]), reverse=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["rank", "case_id", "uncertainty_score", "model_version"],
        )
        writer.writeheader()
        for rank, row in enumerate(rows, start=1):
            writer.writerow({"rank": rank, **row})


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(device)
    model_version = f"lung_unet_epoch_{checkpoint['epoch']}"
    dataset = LungDataset("validation")
    rows = []

    print(f"Device: {device}")
    print(f"Ranking {len(dataset)} validation cases...")
    with torch.no_grad():
        for number, sample in enumerate(dataset, start=1):
            input_tensor = torch.from_numpy(sample["image"]).unsqueeze(0).to(device)
            probabilities = torch.sigmoid(model(input_tensor))[0, 0].cpu().numpy()
            score = calculate_uncertainty(probabilities)
            rows.append(
                {
                    "case_id": sample["case_id"],
                    "uncertainty_score": f"{score:.6f}",
                    "model_version": model_version,
                }
            )
            print(
                f"[{number:02}/{len(dataset)}] {sample['case_id']}: "
                f"uncertainty={score:.6f}"
            )

    save_ranking(rows, OUTPUT_PATH)
    print(f"Saved ranking: {OUTPUT_PATH}")
    print(f"Most uncertain case: {rows[0]['case_id']}")


if __name__ == "__main__":
    main()
