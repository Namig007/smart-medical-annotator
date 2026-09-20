import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dataset_loader import LungDataset
from manual_annotator import create_binary_mask
from predict import (
    PREDICTIONS_CSV,
    PREDICTION_DIRECTORY,
    calculate_dice,
    create_binary_prediction,
    find_case,
    load_model,
    save_prediction_record,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
SPLITS_PATH = DATASET_ROOT / "splits.csv"
APPROVED_MASK_DIRECTORY = DATASET_ROOT / "approved_masks"
ASSISTED_METADATA_PATH = DATASET_ROOT / "assisted_annotations.csv"
UNCERTAINTY_RANKING_PATH = DATASET_ROOT / "uncertainty_ranking.csv"
DISPLAY_MAXIMUM_SIZE = (1200, 1200)
THRESHOLD = 0.5

ASSISTED_FIELDNAMES = [
    "case_id",
    "original_prediction_path",
    "final_mask_path",
    "annotator",
    "annotation_status",
    "annotation_method",
    "model_version",
    "threshold",
    "annotation_date",
    "time_minutes",
    "accepted_without_editing",
    "quality_status",
    "added_pixels",
    "removed_pixels",
    "changed_pixels",
    "correction_percent",
    "notes",
]

MODEL = None
CHECKPOINT = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_validation_case_ids() -> list[str]:
    with SPLITS_PATH.open(newline="", encoding="utf-8") as csv_file:
        rows = list(csv.DictReader(csv_file))
    return [row["case_id"] for row in rows if row["split"] == "validation"]


VALIDATION_CASE_IDS = get_validation_case_ids()


def load_display_image(case_id: str) -> tuple[Image.Image, tuple[int, int]]:
    image_path = DATASET_ROOT / "images" / f"{case_id}.png"
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image_file:
        original_size = image_file.size
        display_image = image_file.convert("RGB")
        display_image.thumbnail(DISPLAY_MAXIMUM_SIZE, Image.Resampling.LANCZOS)
    return display_image, original_size


def make_editor_value(
    background: Image.Image, mask: Image.Image | None = None
) -> dict[str, Image.Image | list[Image.Image]]:
    if mask is None:
        layer = Image.new("RGBA", background.size, (255, 0, 0, 0))
    else:
        layer_array = np.zeros((mask.height, mask.width, 4), dtype=np.uint8)
        layer_array[:, :, 0] = 255
        layer_array[:, :, 3] = (np.asarray(mask) > 0).astype(np.uint8) * 140
        layer = Image.fromarray(layer_array, mode="RGBA")

    composite = Image.alpha_composite(
        background.convert("RGBA"), layer
    ).convert("RGB")
    return {
        "background": background,
        "layers": [layer],
        "composite": composite,
    }


def load_case(case_id: str) -> tuple[dict, dict, str]:
    if case_id not in VALIDATION_CASE_IDS:
        raise ValueError("Choose a case from the validation list")

    display_image, original_size = load_display_image(case_id)
    editor_value = make_editor_value(display_image)
    case_state = {
        "case_id": case_id,
        "original_size": original_size,
        "display_size": display_image.size,
        "started_at": time.time(),
        "prediction_path": "",
        "model_version": "",
        "prediction_display_mask": None,
    }
    message = f"Loaded {case_id}. Press Predict to create a lung-mask suggestion."
    return editor_value, case_state, message


def get_cached_model() -> tuple[torch.nn.Module, dict]:
    global MODEL, CHECKPOINT
    if MODEL is None or CHECKPOINT is None:
        MODEL, CHECKPOINT = load_model(DEVICE)
    return MODEL, CHECKPOINT


def predict_for_editor(case_state: dict) -> tuple[dict, dict, str]:
    if not case_state:
        raise ValueError("Load a case before predicting")

    case_id = case_state["case_id"]
    case = find_case(case_id)
    if case["split"] != "validation":
        raise ValueError("The assisted interface uses validation cases only")

    dataset = LungDataset("validation")
    sample_index = next(
        index for index, row in enumerate(dataset.rows) if row["case_id"] == case_id
    )
    sample = dataset[sample_index]
    model, checkpoint = get_cached_model()
    input_tensor = torch.from_numpy(sample["image"]).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probabilities = torch.sigmoid(model(input_tensor))[0, 0].cpu().numpy()

    prediction = create_binary_prediction(
        probabilities,
        tuple(case_state["original_size"]),
        THRESHOLD,
    )
    PREDICTION_DIRECTORY.mkdir(parents=True, exist_ok=True)
    prediction_path = PREDICTION_DIRECTORY / f"{case_id}.png"
    prediction.save(prediction_path)

    predicted_small = probabilities >= THRESHOLD
    expert_small = sample["mask"][0] > 0
    dice = calculate_dice(predicted_small, expert_small)
    model_version = f"lung_unet_epoch_{checkpoint['epoch']}"
    save_prediction_record(
        {
            "case_id": case_id,
            "prediction_path": prediction_path.relative_to(PROJECT_ROOT).as_posix(),
            "model_version": model_version,
            "threshold": str(THRESHOLD),
            "prediction_date": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "split": "validation",
            "dice_score": f"{dice:.4f}",
        },
        PREDICTIONS_CSV,
    )

    background, _ = load_display_image(case_id)
    display_mask = prediction.resize(background.size, Image.Resampling.NEAREST)
    editor_value = make_editor_value(background, display_mask)
    case_state = dict(case_state)
    case_state["prediction_path"] = str(prediction_path)
    case_state["model_version"] = model_version
    case_state["prediction_display_mask"] = display_mask

    message = (
        f"Prediction ready for {case_id} (Dice {dice:.4f}). "
        "Correct the red mask if necessary, then approve it."
    )
    return editor_value, case_state, message


def reject_prediction(case_state: dict) -> tuple[dict, dict, str]:
    if not case_state or not case_state.get("prediction_path"):
        raise ValueError("Create a prediction before rejecting it")

    background, _ = load_display_image(case_state["case_id"])
    editor_value = make_editor_value(background)
    message = "Prediction cleared. Draw both lung fields manually before approval."
    return editor_value, case_state, message


def save_assisted_record(record: dict[str, str], csv_path: Path) -> None:
    rows = []
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as csv_file:
            rows = list(csv.DictReader(csv_file))

    rows = [row for row in rows if row["case_id"] != record["case_id"]]
    rows.append(record)
    rows.sort(key=lambda row: row["case_id"])

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = csv_path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=ASSISTED_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, csv_path)


def calculate_correction_metrics(
    prediction: np.ndarray, final_mask: np.ndarray
) -> dict[str, int | float]:
    predicted_pixels = prediction > 0
    final_pixels = final_mask > 0
    if predicted_pixels.shape != final_pixels.shape:
        raise ValueError("Prediction and final mask dimensions are different")

    added_pixels = int(np.logical_and(final_pixels, ~predicted_pixels).sum())
    removed_pixels = int(np.logical_and(predicted_pixels, ~final_pixels).sum())
    changed_pixels = added_pixels + removed_pixels
    correction_percent = changed_pixels / final_pixels.size * 100
    return {
        "added_pixels": added_pixels,
        "removed_pixels": removed_pixels,
        "changed_pixels": changed_pixels,
        "correction_percent": correction_percent,
    }


def approve_annotation(
    editor_value: dict,
    case_state: dict,
    annotator: str,
    quality_status: str,
    notes: str,
) -> tuple[str, Image.Image]:
    if not case_state or not case_state.get("prediction_path"):
        raise ValueError("Press Predict before approving the annotation")
    if not annotator or not annotator.strip():
        raise ValueError("Enter the annotator name before saving")

    display_size = tuple(case_state["display_size"])
    final_display_mask = create_binary_mask(editor_value, display_size)
    final_mask = final_display_mask.resize(
        tuple(case_state["original_size"]), Image.Resampling.NEAREST
    )

    case_id = case_state["case_id"]
    APPROVED_MASK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    final_mask_path = APPROVED_MASK_DIRECTORY / f"{case_id}.png"
    final_mask.save(final_mask_path)

    elapsed_minutes = max((time.time() - case_state["started_at"]) / 60, 0.1)
    prediction_path = Path(case_state["prediction_path"])
    with Image.open(prediction_path) as prediction_file:
        prediction_array = np.asarray(prediction_file.convert("L"))
    final_array = np.asarray(final_mask)
    corrections = calculate_correction_metrics(prediction_array, final_array)
    unchanged = corrections["changed_pixels"] == 0

    save_assisted_record(
        {
            "case_id": case_id,
            "original_prediction_path": prediction_path.relative_to(
                PROJECT_ROOT
            ).as_posix(),
            "final_mask_path": final_mask_path.relative_to(PROJECT_ROOT).as_posix(),
            "annotator": annotator.strip(),
            "annotation_status": "approved",
            "annotation_method": "ai_assisted",
            "model_version": case_state["model_version"],
            "threshold": str(THRESHOLD),
            "annotation_date": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "time_minutes": f"{elapsed_minutes:.1f}",
            "accepted_without_editing": "yes" if unchanged else "no",
            "quality_status": quality_status,
            "added_pixels": str(corrections["added_pixels"]),
            "removed_pixels": str(corrections["removed_pixels"]),
            "changed_pixels": str(corrections["changed_pixels"]),
            "correction_percent": f"{corrections['correction_percent']:.4f}",
            "notes": notes.strip(),
        },
        ASSISTED_METADATA_PATH,
    )

    message = f"Saved and approved {case_id}. You can now move to the next case."
    return message, final_mask


def next_case(
    current_case_id: str,
) -> tuple[str, dict, dict, str, None]:
    current_index = VALIDATION_CASE_IDS.index(current_case_id)
    next_id = VALIDATION_CASE_IDS[(current_index + 1) % len(VALIDATION_CASE_IDS)]
    editor_value, case_state, message = load_case(next_id)
    return next_id, editor_value, case_state, message, None


def load_selected_case(case_id: str) -> tuple[dict, dict, str, None]:
    editor_value, case_state, message = load_case(case_id)
    return editor_value, case_state, message, None


def load_most_uncertain_case() -> tuple[str, dict, dict, str, None]:
    if not UNCERTAINTY_RANKING_PATH.is_file():
        raise FileNotFoundError(
            "Uncertainty ranking not found. Run rank_uncertain_cases.py first."
        )

    with UNCERTAINTY_RANKING_PATH.open(newline="", encoding="utf-8") as csv_file:
        ranking = list(csv.DictReader(csv_file))

    approved_cases = set()
    if ASSISTED_METADATA_PATH.is_file():
        with ASSISTED_METADATA_PATH.open(newline="", encoding="utf-8") as csv_file:
            approved_cases = {
                row["case_id"]
                for row in csv.DictReader(csv_file)
                if row["annotation_status"] == "approved"
            }

    selected = next(
        (row for row in ranking if row["case_id"] not in approved_cases), None
    )
    if selected is None:
        raise ValueError("All ranked validation cases have been approved")

    case_id = selected["case_id"]
    editor_value, case_state, _ = load_case(case_id)
    message = (
        f"Selected {case_id}, the most uncertain unapproved case "
        f"(score {selected['uncertainty_score']}). Press Predict to inspect it."
    )
    return case_id, editor_value, case_state, message, None


def build_xray_tab(gr, initial_editor: dict, initial_state: dict, initial_message: str) -> None:
    """Build the completed Montgomery chest X-ray annotation workflow."""
    gr.Markdown(
        "## Original chest X-ray lung annotator\n"
        "Load a validation X-ray and press **Predict lungs**. Correct the red "
        "mask with the brush or eraser, then approve and save it."
    )
    case_state = gr.State(initial_state)
    with gr.Row():
        case_selector = gr.Dropdown(
            choices=VALIDATION_CASE_IDS,
            value=VALIDATION_CASE_IDS[0],
            label="Validation case",
        )
        load_button = gr.Button("Load selected case")
        next_button = gr.Button("Next case")
        uncertain_button = gr.Button("Load most uncertain case")

    status = gr.Markdown(initial_message)
    editor = gr.ImageEditor(
        value=initial_editor,
        label="Chest X-ray and editable lung mask",
        type="pil",
        image_mode="RGBA",
        sources=(),
        transforms=(),
        brush=gr.Brush(
            default_size=30,
            colors=[("#ff0000", 0.55)],
            default_color=("#ff0000", 0.55),
            color_mode="fixed",
        ),
        eraser=gr.Eraser(default_size=30),
        layers=gr.LayerOptions(
            layers=["Lungs"],
            allow_additional_layers=False,
        ),
        format="png",
        height=720,
        buttons=["fullscreen"],
    )

    with gr.Row():
        predict_button = gr.Button("Predict lungs", variant="primary")
        reject_button = gr.Button("Reject and draw manually")

    with gr.Row():
        annotator = gr.Textbox(label="Annotator name")
        quality_status = gr.Dropdown(
            choices=["assessable", "uncertain"],
            value="assessable",
            label="Image quality",
        )

    notes = gr.Textbox(label="Notes", lines=2)
    approve_button = gr.Button("Approve and save mask", variant="primary")
    saved_mask = gr.Image(label="Approved binary mask", image_mode="L")

    load_button.click(
        load_selected_case,
        inputs=case_selector,
        outputs=[editor, case_state, status, saved_mask],
    )
    predict_button.click(
        predict_for_editor,
        inputs=case_state,
        outputs=[editor, case_state, status],
    )
    reject_button.click(
        reject_prediction,
        inputs=case_state,
        outputs=[editor, case_state, status],
    )
    approve_button.click(
        approve_annotation,
        inputs=[editor, case_state, annotator, quality_status, notes],
        outputs=[status, saved_mask],
    )
    next_button.click(
        next_case,
        inputs=case_selector,
        outputs=[case_selector, editor, case_state, status, saved_mask],
    )
    uncertain_button.click(
        load_most_uncertain_case,
        inputs=[],
        outputs=[case_selector, editor, case_state, status, saved_mask],
    )


def build_interface():
    import gradio as gr

    from multiorgan_extension.web_interface import build_multiorgan_tab

    initial_editor, initial_state, initial_message = load_case(
        VALIDATION_CASE_IDS[0]
    )

    with gr.Blocks(
        title="Smart Medical Annotator", analytics_enabled=False
    ) as interface:
        gr.Markdown(
            "# Smart Medical Annotator\n"
            "A local demonstration of 2D medical-image segmentation. The CT "
            "extension predicts five organs, while the completed chest X-ray "
            "workflow remains available in its own tab."
        )
        with gr.Tabs():
            with gr.Tab("Five-organ CT", id="five-organ-ct"):
                build_multiorgan_tab(gr)
            with gr.Tab("Original chest X-ray", id="chest-xray"):
                build_xray_tab(gr, initial_editor, initial_state, initial_message)

    return interface


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the assisted annotation site.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start the site without opening a browser window",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    print(f"Prediction device: {DEVICE}")
    build_interface().launch(
        server_name="127.0.0.1",
        inbrowser=not arguments.no_browser,
        show_error=True,
    )


if __name__ == "__main__":
    main()
