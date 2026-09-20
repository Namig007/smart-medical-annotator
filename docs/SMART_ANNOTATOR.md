# Smart Medical Annotator

The interface contains two independent workflows. The default tab uses the
five-organ CT model. The second tab preserves the original editable chest
X-ray lung workflow.

## Run the website

Activate the virtual environment and run:

```powershell
python .\smart_annotator.py
```

The local website opens in a browser. The terminal displays its address,
normally:

```text
http://127.0.0.1:7860
```

If that port is already in use, Gradio chooses another one. Open the exact
address printed after `Running on local URL`.

## Five-organ CT workflow

1. Open the **Five-organ CT** tab.
2. Select a prepared test slice and press **Load prepared slice**. A
   preprocessed grayscale CT PNG can also be uploaded.
3. Press **Predict five organs**.
4. Inspect the colored prediction and, for prepared slices, compare it with
   the reference overlay and per-slice Dice/IoU table.
5. Use the organ checkboxes and opacity slider to inspect the classes.
6. Download the raw mask if no correction is required. Its pixel values are:
   background 0, lungs 1, heart 2, liver 3, kidneys 4 and spleen 5.
7. To correct a result, open **Correct one organ mask**, select an organ and
   press **Open selected organ**.
8. Use the brush or eraser and press **Save organ correction**. The corrected
   organ is merged back into the complete class-index mask.

CT predictions and corrections are saved in
`multiorgan_extension/outputs/web_predictions`.

Uploaded images do not have reference masks, so Dice and IoU cannot be shown.
The upload option expects a 2D CT image already prepared as an 8-bit grayscale
PNG. It does not read raw DICOM or NIfTI files.

## Original X-ray annotation workflow

1. Select a validation case and press **Load selected case**.
   Alternatively, press **Load most uncertain case** after creating the
   uncertainty ranking.
2. Press **Predict lungs** to create the red lung-mask suggestion.
3. Inspect the mask and use the brush or eraser to correct it.
4. If the suggestion is unsuitable, press **Reject and draw manually**.
5. Enter the annotator name and optional notes.
6. Press **Approve and save mask**.
7. Press **Next case** to continue.

The original prediction is saved in `dataset/predictions`. The final approved
mask is saved separately in `dataset/approved_masks`. Information about the
approval is stored in `dataset/assisted_annotations.csv`, including the model
version, annotation time, pixels added or removed, and whether the prediction
was accepted unchanged.

Stop the website by returning to the terminal and pressing `Ctrl+C`.
