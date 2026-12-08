# Smart Medical Annotator

[Try the live demo](https://namig007.github.io/smart-medical-annotator/)

Smart Medical Annotator is a local medical-image segmentation demonstration.
It contains a five-organ CT model and the original binary chest X-ray lung
workflow. Both models use 2D images.

The CT extension segments lungs, heart, liver, kidneys and spleen. The original
workflow creates editable lung masks from posterior-anterior chest X-rays.
This is not a diagnostic system.

## Main features

- Predict five organ classes on prepared axial CT slices.
- Show a colored prediction overlay and reference comparison.
- Hide or show individual organ classes.
- Correct one organ layer at a time and save a class-index mask.
- Download masks containing class values from 0 to 5.
- Manually annotate a 3D MRI volume and export a NIfTI mask.
- Keep the completed editable chest X-ray lung workflow in a separate tab.
- Record annotation time and the amount of correction.
- Rank validation images by prediction uncertainty.
- Evaluate both frozen models on separate test sets.

## Setup

Run these commands in PowerShell from the project directory:

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Prepare the Montgomery County chest X-ray data if it is not already present:

```powershell
python .\scripts\prepare_training_data.py
```

This creates a fixed case-level split containing 97 training, 21 validation
and 20 test images.

## Run the annotator

```powershell
python .\smart_annotator.py
```

The local website normally opens at `http://127.0.0.1:7860`.

In the **Five-organ CT** tab, load a prepared test slice or upload a
preprocessed grayscale CT PNG, then press **Predict five organs**. The result
can be filtered by organ and downloaded as a class-index PNG. To make a
correction, open the correction panel, select one organ and edit its binary
layer.

The **Original chest X-ray** tab retains the completed Montgomery workflow.
Select an image, load it, press **Predict lungs**, correct the red mask if
needed, and approve it. Stop the application with `Ctrl+C` in the terminal.

To create or update the uncertainty ranking, run:

```powershell
python .\rank_uncertain_cases.py
```

## Train and evaluate

The included checkpoint was trained for ten epochs. To train it again:

```powershell
python .\train_model.py --epochs 10
```

Run the final model and workflow evaluations with:

```powershell
python .\evaluate_model.py
python .\evaluate_annotation_workflow.py
```

The original X-ray model achieved a mean Dice score of **0.9551** on the 20
held-out test images. Detailed results are in
[`results/model_evaluation.md`](results/model_evaluation.md). The recorded
annotation measurements are in
[`results/annotation_workflow.md`](results/annotation_workflow.md).

The five-organ CT model achieved mean Dice **0.9005** and mean IoU **0.8261**
on 750 held-out slices from 17 patients. Its data preparation, Colab notebook,
evaluation and interface files are in `multiorgan_extension/`.

## Browser application

A working browser version is available in `docs/index.html`. It loads the
exported ONNX checkpoint and performs five-organ prediction directly in the
browser. It supports prepared test slices, uploaded PNG or JPEG images, organ
visibility controls, overlay opacity, per-slice metrics when a reference mask
is available, mask download, and brush/eraser correction. To run it locally:

```powershell
python -m http.server 8000 --directory docs
```

Open `http://127.0.0.1:8000`. GitHub Pages publication instructions are in
`docs/GITHUB_PAGES.md`. The prediction is processed on the user's device; an
uploaded image is not sent to a prediction server.

The separate `docs/mri_annotator.html` page provides manual annotation of
three-dimensional NIfTI MRI volumes. It supports axial, coronal and sagittal
slice views, five annotation labels, brush and eraser tools, undo, mask
opacity control and NIfTI mask export. This page does not use a prediction
model.

## Check the project

```powershell
python -m unittest discover -s tests -v
python .\scripts\check_final_project.py
```

The tests check the image loader, model, prediction utilities, annotation
records, uncertainty ranking and evaluation calculations.

## Project structure

```text
dataset/                         Images, masks, splits and annotation records
docs/                            Instructions for each main component
models/lung_unet.pt              Saved model checkpoint
outputs/                         Training history and review figures
results/                         Final metric tables and evaluation reports
scripts/                         Data preparation and checking scripts
smart_annotator.py               AI-assisted annotation website
multiorgan_extension/            Five-organ CT data, model results and code
train_model.py                   U-Net training program
evaluate_model.py                Held-out model evaluation
evaluate_annotation_workflow.py  Annotation workflow summary
```

## Limitations and possible improvements

The X-ray baseline uses one small public dataset. The CT extension contains
5,000 slices but only 112 patients and has no external hospital test set. The
CT model processes individual slices without 3D context. Uploaded CT images
must already use the same 8-bit grayscale preprocessing as the training data.
A larger study and clinical review would be needed before any practical use.
