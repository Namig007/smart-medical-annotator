import argparse
import csv
import webbrowser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
METADATA_PATH = PROJECT_ROOT / "dataset" / "metadata.csv"


def find_case(case_id: str) -> dict[str, str]:
    with METADATA_PATH.open(newline="", encoding="utf-8") as metadata_file:
        rows = list(csv.DictReader(metadata_file))

    matching_row = next((row for row in rows if row["case_id"] == case_id), None)
    if matching_row is None:
        available_cases = ", ".join(row["case_id"] for row in rows)
        raise ValueError(f"Unknown case ID: {case_id}. Available cases: {available_cases}")
    return matching_row


def load_image_and_mask(
    case_id: str, use_expert_mask: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if use_expert_mask:
        image_path = PROJECT_ROOT / "dataset" / "images" / f"{case_id}.png"
        mask_path = PROJECT_ROOT / "dataset" / "expert_masks" / f"{case_id}.png"
    else:
        case = find_case(case_id)
        image_path = PROJECT_ROOT / case["image_path"]
        mask_path = PROJECT_ROOT / case["manual_mask_path"]

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    with Image.open(image_path) as image_file:
        image = np.asarray(image_file.convert("L"))
    with Image.open(mask_path) as mask_file:
        mask = np.asarray(mask_file) > 0

    if image.shape != mask.shape:
        raise ValueError(
            f"Image and mask dimensions differ for {case_id}: "
            f"image={image.shape}, mask={mask.shape}"
        )
    if not mask.any():
        raise ValueError(f"Manual mask is empty for {case_id}")

    return image, mask


def create_review_figure(
    case_id: str,
    image: np.ndarray,
    mask: np.ndarray,
    review_name: str = "Manual annotation",
) -> plt.Figure:
    figure, axes = plt.subplots(1, 3, figsize=(15, 6))
    figure.suptitle(f"{review_name} review: {case_id}", fontsize=14)

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original X-ray")

    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Binary mask")

    axes[2].imshow(image, cmap="gray")
    visible_mask = np.ma.masked_where(~mask, mask)
    axes[2].imshow(
        visible_mask,
        cmap=ListedColormap(["red"]),
        alpha=0.4,
        interpolation="nearest",
    )
    axes[2].set_title("Mask overlay")

    for axis in axes:
        axis.axis("off")

    figure.tight_layout()
    return figure


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display a chest X-ray with its saved manual lung mask."
    )
    parser.add_argument("case_id", help="Case ID listed in dataset/metadata.csv")
    parser.add_argument(
        "--save",
        type=Path,
        help="Optional path for saving the review figure as a PNG file.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open a window. Useful when only saving the figure.",
    )
    parser.add_argument(
        "--expert",
        action="store_true",
        help="Display the combined expert mask instead of a manual mask.",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    image, mask = load_image_and_mask(arguments.case_id, arguments.expert)
    review_name = "Expert mask" if arguments.expert else "Manual annotation"
    figure = create_review_figure(arguments.case_id, image, mask, review_name)

    foreground_percentage = mask.mean() * 100
    print(
        f"Loaded {arguments.case_id}: {image.shape[1]} x {image.shape[0]}, "
        f"lung mask={foreground_percentage:.1f}% of pixels"
    )

    output_path = arguments.save
    if output_path is None and not arguments.no_show:
        name_suffix = "expert_review" if arguments.expert else "review"
        output_path = Path("outputs") / f"{arguments.case_id}_{name_suffix}.png"

    if output_path:
        if not output_path.is_absolute():
            output_path = PROJECT_ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved review figure: {output_path}")

    plt.close(figure)

    if not arguments.no_show and output_path:
        opened = webbrowser.open(output_path.resolve().as_uri())
        if not opened:
            print("The browser did not open automatically. Open the saved file manually.")


if __name__ == "__main__":
    main()
