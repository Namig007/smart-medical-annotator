"""Export the trained multi-organ U-Net for browser inference."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch


EXTENSION_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = EXTENSION_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from multiorgan_extension.web_interface import MultiOrganUNet  # noqa: E402


CHECKPOINT_PATH = (
    EXTENSION_ROOT / "outputs" / "colab_training" / "results" / "best_model.pt"
)
OUTPUT_PATH = PROJECT_ROOT / "docs" / "assets" / "model" / "multiorgan_unet.onnx"


def main() -> None:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model = MultiOrganUNet()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    example = torch.linspace(-1.0, 1.0, 256 * 256).reshape(1, 1, 256, 256)
    torch.onnx.export(
        model,
        example,
        OUTPUT_PATH,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    exported = onnx.load(OUTPUT_PATH)
    onnx.checker.check_model(exported)

    session = ort.InferenceSession(str(OUTPUT_PATH), providers=["CPUExecutionProvider"])
    input_array = example.numpy()
    with torch.inference_mode():
        pytorch_output = model(example).numpy()
    onnx_output = session.run(["logits"], {"input": input_array})[0]
    maximum_difference = float(np.max(np.abs(pytorch_output - onnx_output)))
    labels_match = bool(
        np.array_equal(np.argmax(pytorch_output, axis=1), np.argmax(onnx_output, axis=1))
    )

    print(f"Exported: {OUTPUT_PATH}")
    print(f"Checkpoint epoch: {int(checkpoint['epoch']) + 1}")
    print(f"Model size: {OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MiB")
    print(f"Maximum output difference: {maximum_difference:.8f}")
    print(f"Predicted labels match: {labels_match}")
    if not labels_match:
        raise RuntimeError("ONNX labels do not match the PyTorch model")


if __name__ == "__main__":
    main()
