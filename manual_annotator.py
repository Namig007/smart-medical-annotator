import csv
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
METADATA_PATH = DATASET_ROOT / "metadata.csv"
MANUAL_MASK_DIRECTORY = DATASET_ROOT / "manual_masks"
CASE_IDS = [
    "MCUCXR_0001_0",
    "MCUCXR_0002_0",
    "MCUCXR_0003_0",
    "MCUCXR_0004_0",
    "MCUCXR_0005_0",
]
DISPLAY_MAXIMUM_SIZE = (1200, 1200)


def load_case(case_id: str) -> tuple[dict, dict, str]:
    if case_id not in CASE_IDS:
        raise ValueError(f"Unknown case ID: {case_id}")

    image_path = DATASET_ROOT / "images" / f"{case_id}.png"
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as source_image:
        original_size = source_image.size
        display_image = source_image.convert("RGB")
        display_image.thumbnail(DISPLAY_MAXIMUM_SIZE, Image.Resampling.LANCZOS)

    empty_layer = Image.new("RGBA", display_image.size, (255, 0, 0, 0))
    editor_value = {
        "background": display_image,
        "layers": [empty_layer],
        "composite": display_image,
    }
    case_state = {
        "case_id": case_id,
        "original_size": original_size,
        "started_at": time.time(),
    }
    message = f"Loaded {case_id}. Draw both lung fields in red."
    return editor_value, case_state, message


def create_binary_mask(editor_value: dict, original_size: tuple[int, int]) -> Image.Image:
    if not editor_value or not editor_value.get("layers"):
        raise ValueError("No annotation layer was received.")

    combined_mask = None
    for layer_value in editor_value["layers"]:
        if isinstance(layer_value, Image.Image):
            layer = layer_value.convert("RGBA")
        else:
            layer = Image.fromarray(np.asarray(layer_value)).convert("RGBA")

        layer_mask = np.asarray(layer)[:, :, 3] > 0
        if combined_mask is None:
            combined_mask = layer_mask
        elif combined_mask.shape != layer_mask.shape:
            raise ValueError("Annotation layers have different dimensions.")
        else:
            combined_mask |= layer_mask

    if combined_mask is None or not combined_mask.any():
        raise ValueError("The mask is empty. Draw both lung fields before saving.")

    mask = Image.fromarray(combined_mask.astype(np.uint8) * 255)
    return mask.resize(original_size, Image.Resampling.NEAREST)


def update_metadata(
    case_id: str,
    annotator: str,
    quality_status: str,
    notes: str,
    elapsed_minutes: float,
) -> None:
    with METADATA_PATH.open(newline="", encoding="utf-8") as metadata_file:
        reader = csv.DictReader(metadata_file)
        fieldnames = reader.fieldnames
        rows = list(reader)

    if not fieldnames:
        raise ValueError("The metadata file has no column names.")

    matching_row = next((row for row in rows if row["case_id"] == case_id), None)
    if matching_row is None:
        raise ValueError(f"No metadata row found for {case_id}.")

    matching_row["annotator"] = annotator.strip()
    matching_row["annotation_status"] = "approved"
    matching_row["annotation_method"] = "manual"
    matching_row["model_version"] = ""
    matching_row["annotation_date"] = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    matching_row["time_minutes"] = f"{elapsed_minutes:.1f}"
    matching_row["accepted_without_editing"] = ""
    matching_row["quality_status"] = quality_status
    matching_row["notes"] = notes.strip()

    temporary_path = METADATA_PATH.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as metadata_file:
        writer = csv.DictWriter(metadata_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary_path, METADATA_PATH)


def save_annotation(
    editor_value: dict,
    case_state: dict,
    annotator: str,
    quality_status: str,
    notes: str,
) -> tuple[str, Image.Image]:
    if not case_state:
        raise ValueError("Load a case before saving.")
    if not annotator or not annotator.strip():
        raise ValueError("Enter the annotator name before saving.")

    try:
        original_size = tuple(case_state["original_size"])
        mask = create_binary_mask(editor_value, original_size)
    except ValueError as error:
        raise ValueError(str(error)) from error

    case_id = case_state["case_id"]
    MANUAL_MASK_DIRECTORY.mkdir(parents=True, exist_ok=True)
    output_path = MANUAL_MASK_DIRECTORY / f"{case_id}.png"
    mask.save(output_path, format="PNG")

    elapsed_minutes = max((time.time() - case_state["started_at"]) / 60, 0.1)
    update_metadata(
        case_id,
        annotator,
        quality_status,
        notes,
        elapsed_minutes,
    )

    return f"Saved and approved {case_id}.", mask


def build_interface():
    import gradio as gr

    initial_editor, initial_state, initial_message = load_case(CASE_IDS[0])

    with gr.Blocks(title="Manual Lung Annotator", analytics_enabled=False) as interface:
        gr.Markdown(
            "# Manual Lung Annotator\n"
            "Draw both lung fields with the red brush. Use the eraser to correct "
            "the boundary, then save the binary mask."
        )

        case_state = gr.State(initial_state)

        with gr.Row():
            case_selector = gr.Dropdown(
                choices=CASE_IDS,
                value=CASE_IDS[0],
                label="Case",
            )
            load_button = gr.Button("Load selected case")

        status = gr.Markdown(initial_message)
        editor = gr.ImageEditor(
            value=initial_editor,
            label="Chest X-ray and lung mask",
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
            annotator = gr.Textbox(label="Annotator name")
            quality_status = gr.Dropdown(
                choices=["assessable", "uncertain"],
                value="assessable",
                label="Image quality",
            )

        notes = gr.Textbox(label="Notes", lines=2)
        save_button = gr.Button("Approve and save mask", variant="primary")
        mask_preview = gr.Image(label="Saved binary mask", image_mode="L")

        load_button.click(
            load_case,
            inputs=case_selector,
            outputs=[editor, case_state, status],
        )
        save_button.click(
            save_annotation,
            inputs=[editor, case_state, annotator, quality_status, notes],
            outputs=[status, mask_preview],
        )

    return interface


if __name__ == "__main__":
    build_interface().launch(
        server_name="127.0.0.1",
        inbrowser=True,
        show_error=True,
    )
