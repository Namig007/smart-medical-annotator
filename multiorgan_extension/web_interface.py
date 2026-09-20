"""Five-organ CT prediction functions and Gradio interface components."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTENSION_ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = EXTENSION_ROOT / "data" / "prepared_manifest.csv"
MODEL_PATH = (
    EXTENSION_ROOT
    / "outputs"
    / "colab_training"
    / "results"
    / "best_model.pt"
)
PREDICTION_DIRECTORY = EXTENSION_ROOT / "outputs" / "web_predictions"
IMAGE_SIZE = (256, 256)
CLASS_NAMES = ["background", "lungs", "heart", "liver", "kidneys", "spleen"]
ORGAN_NAMES = CLASS_NAMES[1:]
COLORS = {
    "lungs": (38, 140, 255),
    "heart": (255, 51, 51),
    "liver": (255, 153, 25),
    "kidneys": (38, 217, 89),
    "spleen": (166, 64, 230),
}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL = None
CHECKPOINT = None


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class MultiOrganUNet(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 6, base: int = 32) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv(in_channels, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.enc4 = DoubleConv(base * 4, base * 8)
        self.bottleneck = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.output = nn.Conv2d(base, num_classes, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(inputs)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        output = self.bottleneck(self.pool(enc4))
        output = self.dec4(torch.cat([self.up4(output), enc4], dim=1))
        output = self.dec3(torch.cat([self.up3(output), enc3], dim=1))
        output = self.dec2(torch.cat([self.up2(output), enc2], dim=1))
        output = self.dec1(torch.cat([self.up1(output), enc1], dim=1))
        return self.output(output)


def load_test_rows() -> list[dict[str, str]]:
    with MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row["split"] == "test"]


TEST_ROWS = load_test_rows()
TEST_CASES = {
    f"{row['patient_id']} z{int(row['slice_index']):04d}": row for row in TEST_ROWS
}
TEST_CASE_NAMES = list(TEST_CASES)
DEFAULT_CASE_NAME = "s0212 z0287"
if DEFAULT_CASE_NAME not in TEST_CASES:
    DEFAULT_CASE_NAME = TEST_CASE_NAMES[0]


def get_model() -> tuple[MultiOrganUNet, dict]:
    global MODEL, CHECKPOINT
    if MODEL is None or CHECKPOINT is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Five-organ checkpoint not found: {MODEL_PATH}. "
                "Copy the saved training results into the project first."
            )
        CHECKPOINT = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        MODEL = MultiOrganUNet().to(DEVICE)
        MODEL.load_state_dict(CHECKPOINT["model_state"])
        MODEL.eval()
    return MODEL, CHECKPOINT


def prepare_image(image: Image.Image) -> tuple[Image.Image, torch.Tensor]:
    grayscale = image.convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    image_array = np.asarray(grayscale, dtype=np.uint8).copy()
    tensor = torch.from_numpy(image_array).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = (tensor - 0.5) / 0.5
    return grayscale, tensor


def predict_labels(image: Image.Image) -> tuple[Image.Image, np.ndarray, float, int]:
    display_image, tensor = prepare_image(image)
    model, checkpoint = get_model()
    with torch.inference_mode(), torch.amp.autocast(
        device_type=DEVICE.type, enabled=DEVICE.type == "cuda"
    ):
        probabilities = torch.softmax(model(tensor.to(DEVICE)), dim=1)
    maximum_probabilities, predicted_classes = probabilities.max(dim=1)
    foreground = predicted_classes[0] > 0
    if foreground.any():
        confidence = maximum_probabilities[0][foreground].mean().item()
    else:
        confidence = maximum_probabilities[0].mean().item()
    labels = predicted_classes[0].cpu().numpy().astype(np.uint8)
    return display_image, labels, confidence, int(checkpoint["epoch"] + 1)


def filter_labels(labels: np.ndarray, visible_organs: list[str]) -> np.ndarray:
    filtered = np.zeros_like(labels, dtype=np.uint8)
    for class_id, organ in enumerate(ORGAN_NAMES, start=1):
        if organ in visible_organs:
            filtered[labels == class_id] = class_id
    return filtered


def colorize_labels(labels: np.ndarray) -> Image.Image:
    colored = np.zeros((*labels.shape, 3), dtype=np.uint8)
    for class_id, organ in enumerate(ORGAN_NAMES, start=1):
        colored[labels == class_id] = COLORS[organ]
    return Image.fromarray(colored, mode="RGB")


def create_overlay(
    image: Image.Image,
    labels: np.ndarray,
    visible_organs: list[str],
    opacity: float,
) -> Image.Image:
    image_array = np.repeat(np.asarray(image.convert("L"))[:, :, None], 3, axis=2).astype(
        np.float32
    )
    filtered = filter_labels(labels, visible_organs)
    colors = np.asarray(colorize_labels(filtered), dtype=np.float32)
    foreground = filtered > 0
    image_array[foreground] = (
        (1.0 - opacity) * image_array[foreground] + opacity * colors[foreground]
    )
    return Image.fromarray(np.clip(image_array, 0, 255).astype(np.uint8), mode="RGB")


def make_organ_editor_value(prediction_state: dict, organ: str):
    if not prediction_state:
        raise ValueError("Create a five-organ prediction before opening the editor")
    if organ not in ORGAN_NAMES:
        raise ValueError(f"Unknown organ: {organ}")
    image = Image.fromarray(np.asarray(prediction_state["image"], dtype=np.uint8), mode="L")
    labels = np.asarray(prediction_state["labels"], dtype=np.uint8)
    class_id = ORGAN_NAMES.index(organ) + 1
    selected = labels == class_id
    layer_array = np.zeros((IMAGE_SIZE[1], IMAGE_SIZE[0], 4), dtype=np.uint8)
    layer_array[:, :, 0] = 255
    layer_array[:, :, 3] = selected.astype(np.uint8) * 140
    layer = Image.fromarray(layer_array, mode="RGBA")
    background = image.convert("RGB")
    composite = Image.alpha_composite(background.convert("RGBA"), layer).convert("RGB")
    return {
        "background": background,
        "layers": [layer],
        "composite": composite,
    }


def extract_editor_mask(editor_value: dict, size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    if not editor_value or not editor_value.get("layers"):
        raise ValueError("The organ editor does not contain an editable layer")
    layer = editor_value["layers"][0]
    if not isinstance(layer, Image.Image):
        layer = Image.fromarray(np.asarray(layer, dtype=np.uint8))
    layer = layer.convert("RGBA").resize(size, Image.Resampling.NEAREST)
    return np.asarray(layer, dtype=np.uint8)[:, :, 3] > 0


def calculate_per_class_metrics(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, dict[str, float | int | None]]:
    metrics: dict[str, dict[str, float | int | None]] = {}
    for class_id, organ in enumerate(ORGAN_NAMES, start=1):
        predicted = prediction == class_id
        expected = target == class_id
        intersection = int(np.count_nonzero(predicted & expected))
        predicted_pixels = int(np.count_nonzero(predicted))
        expected_pixels = int(np.count_nonzero(expected))
        denominator = predicted_pixels + expected_pixels
        union = int(np.count_nonzero(predicted | expected))
        metrics[organ] = {
            "dice": (2.0 * intersection / denominator) if denominator else None,
            "iou": (intersection / union) if union else None,
            "target_pixels": expected_pixels,
            "predicted_pixels": predicted_pixels,
        }
    return metrics


def metrics_markdown(
    metrics: dict[str, dict[str, float | int | None]] | None,
    confidence: float,
    epoch: int,
) -> str:
    lines = [
        f"**Model:** five-organ U-Net, epoch {epoch}  ",
        f"**Mean predicted-organ confidence:** {confidence:.3f}",
    ]
    if metrics is None:
        lines.append("\nNo reference mask is available for an uploaded image.")
        return "\n".join(lines)
    lines.extend(
        [
            "\n| Organ | Dice | IoU | Reference pixels |",
            "|---|---:|---:|---:|",
        ]
    )
    present_scores = []
    for organ in ORGAN_NAMES:
        values = metrics[organ]
        if values["dice"] is None:
            dice_text = "-"
            iou_text = "-"
        else:
            dice_text = f"{float(values['dice']):.3f}"
            iou_text = f"{float(values['iou']):.3f}"
            if int(values["target_pixels"]) > 0:
                present_scores.append(float(values["dice"]))
        lines.append(
            f"| {organ.capitalize()} | {dice_text} | {iou_text} | "
            f"{int(values['target_pixels']):,} |"
        )
    if present_scores:
        lines.append(f"\n**Mean Dice for organs present on this slice:** {np.mean(present_scores):.3f}")
    return "\n".join(lines)


def load_prepared_case(case_name: str):
    row = TEST_CASES[case_name]
    image_path = EXTENSION_ROOT / row["image_path"]
    with Image.open(image_path) as image_file:
        image = image_file.convert("L").copy()
    state = {
        "case_id": case_name.replace(" ", "_"),
        "source": "prepared_test",
        "mask_path": str(EXTENSION_ROOT / row["mask_path"]),
    }
    return image, state, f"Loaded prepared test slice **{case_name}**. Press **Predict five organs**."


def mark_uploaded_image(image: Image.Image | None):
    if image is None:
        return {}, "Upload a preprocessed 2D CT image first."
    state = {
        "case_id": f"uploaded_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "source": "upload",
        "mask_path": "",
    }
    return state, "Uploaded image selected. No reference mask is available for it."


def predict_for_website(
    image: Image.Image | None,
    case_state: dict,
    visible_organs: list[str],
    opacity: float,
):
    if image is None:
        raise ValueError("Load a prepared slice or upload a CT image before predicting")
    if not visible_organs:
        visible_organs = []
    display_image, labels, confidence, epoch = predict_labels(image)
    overlay = create_overlay(display_image, labels, visible_organs, opacity)
    colored_mask = colorize_labels(filter_labels(labels, visible_organs))

    target = None
    target_overlay = None
    mask_path = case_state.get("mask_path", "") if case_state else ""
    if mask_path and Path(mask_path).is_file():
        with Image.open(mask_path) as mask_file:
            target = np.asarray(
                mask_file.convert("L").resize(IMAGE_SIZE, Image.Resampling.NEAREST),
                dtype=np.uint8,
            ).copy()
        target_overlay = create_overlay(display_image, target, visible_organs, opacity)
    metrics = calculate_per_class_metrics(labels, target) if target is not None else None

    PREDICTION_DIRECTORY.mkdir(parents=True, exist_ok=True)
    case_id = case_state.get("case_id", "uploaded") if case_state else "uploaded"
    safe_case_id = "".join(character for character in case_id if character.isalnum() or character in "_-")
    prediction_path = PREDICTION_DIRECTORY / f"{safe_case_id}_labels.png"
    Image.fromarray(labels, mode="L").save(prediction_path)
    prediction_state = {
        "image": np.asarray(display_image, dtype=np.uint8),
        "labels": labels,
        "target": target,
        "confidence": confidence,
        "epoch": epoch,
        "case_id": safe_case_id,
        "prediction_path": str(prediction_path),
    }
    status = (
        f"Prediction complete on **{DEVICE}**. The saved mask uses class values 0-5. "
        "Use the organ controls to inspect the result."
    )
    return (
        overlay,
        colored_mask,
        target_overlay,
        metrics_markdown(metrics, confidence, epoch),
        str(prediction_path),
        prediction_state,
        status,
    )


def update_prediction_display(
    prediction_state: dict,
    visible_organs: list[str],
    opacity: float,
):
    if not prediction_state:
        return None, None, None
    if not visible_organs:
        visible_organs = []
    image = Image.fromarray(np.asarray(prediction_state["image"], dtype=np.uint8), mode="L")
    labels = np.asarray(prediction_state["labels"], dtype=np.uint8)
    target_value = prediction_state.get("target")
    overlay = create_overlay(image, labels, visible_organs, opacity)
    colored_mask = colorize_labels(filter_labels(labels, visible_organs))
    target_overlay = None
    if target_value is not None:
        target_overlay = create_overlay(
            image, np.asarray(target_value, dtype=np.uint8), visible_organs, opacity
        )
    return overlay, colored_mask, target_overlay


def open_organ_editor(prediction_state: dict, organ: str):
    editor_value = make_organ_editor_value(prediction_state, organ)
    return editor_value, f"Editing **{organ}**. Use the brush or eraser, then save the correction."


def save_organ_correction(
    editor_value: dict,
    prediction_state: dict,
    organ: str,
    visible_organs: list[str],
    opacity: float,
):
    if not prediction_state:
        raise ValueError("Create a prediction before saving a correction")
    if organ not in ORGAN_NAMES:
        raise ValueError(f"Unknown organ: {organ}")
    corrected_binary = extract_editor_mask(editor_value)
    labels = np.asarray(prediction_state["labels"], dtype=np.uint8).copy()
    class_id = ORGAN_NAMES.index(organ) + 1
    labels[labels == class_id] = 0
    labels[corrected_binary] = class_id
    updated_state = dict(prediction_state)
    updated_state["labels"] = labels

    corrected_path = PREDICTION_DIRECTORY / f"{updated_state['case_id']}_corrected_labels.png"
    Image.fromarray(labels, mode="L").save(corrected_path)
    updated_state["prediction_path"] = str(corrected_path)
    image = Image.fromarray(np.asarray(updated_state["image"], dtype=np.uint8), mode="L")
    if not visible_organs:
        visible_organs = []
    overlay = create_overlay(image, labels, visible_organs, opacity)
    colored_mask = colorize_labels(filter_labels(labels, visible_organs))
    target_value = updated_state.get("target")
    metrics = None
    if target_value is not None:
        metrics = calculate_per_class_metrics(
            labels, np.asarray(target_value, dtype=np.uint8)
        )
    metric_text = metrics_markdown(
        metrics,
        float(updated_state["confidence"]),
        int(updated_state["epoch"]),
    )
    status = (
        f"Saved the corrected **{organ}** layer. The complete mask still uses "
        "class values 0-5."
    )
    return overlay, colored_mask, metric_text, str(corrected_path), updated_state, status


def build_multiorgan_tab(gr) -> None:
    initial_image, initial_case_state, initial_status = load_prepared_case(DEFAULT_CASE_NAME)
    gr.Markdown(
        "## Five-organ CT segmentation\n"
        "Load a prepared test slice or upload a preprocessed 256×256 grayscale CT PNG. "
        "The model predicts lungs, heart, liver, kidneys and spleen."
    )
    gr.Markdown(
        "**Colors:** 🔵 lungs · 🔴 heart · 🟠 liver · 🟢 kidneys · 🟣 spleen  \n"
        "Overall held-out result: **Dice 0.9005**, **IoU 0.8261**."
    )
    case_state = gr.State(initial_case_state)
    prediction_state = gr.State({})

    with gr.Row():
        case_selector = gr.Dropdown(
            choices=TEST_CASE_NAMES,
            value=DEFAULT_CASE_NAME,
            label="Prepared test slice",
            filterable=True,
        )
        load_button = gr.Button("Load prepared slice")

    input_image = gr.Image(
        value=initial_image,
        label="Input CT slice",
        type="pil",
        image_mode="L",
        sources=["upload"],
        height=420,
    )
    with gr.Row():
        visible_organs = gr.CheckboxGroup(
            choices=ORGAN_NAMES,
            value=ORGAN_NAMES,
            label="Visible organs",
        )
        opacity = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="Overlay opacity")
    predict_button = gr.Button("Predict five organs", variant="primary")
    status = gr.Markdown(initial_status)

    with gr.Row():
        prediction_overlay = gr.Image(label="Prediction overlay", image_mode="RGB", height=420)
        predicted_mask = gr.Image(label="Colored prediction mask", image_mode="RGB", height=420)
        reference_overlay = gr.Image(
            label="Reference overlay (prepared slices only)", image_mode="RGB", height=420
        )
    metrics = gr.Markdown("Run a prediction to display per-slice measurements.")
    raw_mask = gr.File(label="Download raw class-index mask (PNG labels 0-5)")

    with gr.Accordion("Correct one organ mask", open=False):
        gr.Markdown(
            "Select one organ, open its binary layer, and correct it with the brush "
            "or eraser. Saving updates the complete six-class mask."
        )
        with gr.Row():
            organ_to_edit = gr.Dropdown(
                choices=ORGAN_NAMES,
                value="lungs",
                label="Organ to edit",
            )
            open_editor_button = gr.Button("Open selected organ")
        organ_editor = gr.ImageEditor(
            label="Selected organ correction",
            type="pil",
            image_mode="RGBA",
            sources=(),
            transforms=(),
            brush=gr.Brush(
                default_size=12,
                colors=[("#ff0000", 0.55)],
                default_color=("#ff0000", 0.55),
                color_mode="fixed",
            ),
            eraser=gr.Eraser(default_size=12),
            layers=gr.LayerOptions(
                layers=["Selected organ"],
                allow_additional_layers=False,
            ),
            format="png",
            height=520,
            buttons=["fullscreen"],
        )
        save_correction_button = gr.Button("Save organ correction", variant="primary")

    load_button.click(
        load_prepared_case,
        inputs=case_selector,
        outputs=[input_image, case_state, status],
    )
    input_image.upload(
        mark_uploaded_image,
        inputs=input_image,
        outputs=[case_state, status],
    )
    predict_button.click(
        predict_for_website,
        inputs=[input_image, case_state, visible_organs, opacity],
        outputs=[
            prediction_overlay,
            predicted_mask,
            reference_overlay,
            metrics,
            raw_mask,
            prediction_state,
            status,
        ],
    )
    visible_organs.change(
        update_prediction_display,
        inputs=[prediction_state, visible_organs, opacity],
        outputs=[prediction_overlay, predicted_mask, reference_overlay],
    )
    opacity.change(
        update_prediction_display,
        inputs=[prediction_state, visible_organs, opacity],
        outputs=[prediction_overlay, predicted_mask, reference_overlay],
    )
    open_editor_button.click(
        open_organ_editor,
        inputs=[prediction_state, organ_to_edit],
        outputs=[organ_editor, status],
    )
    save_correction_button.click(
        save_organ_correction,
        inputs=[organ_editor, prediction_state, organ_to_edit, visible_organs, opacity],
        outputs=[
            prediction_overlay,
            predicted_mask,
            metrics,
            raw_mask,
            prediction_state,
            status,
        ],
    )
