# Manual Lung Annotation

Read `ANNOTATION_GUIDE.md` before drawing a mask. Do not open the files in
`dataset/reference_masks` until the corresponding manual mask has been saved.

## Start the annotation tool

Activate the Python environment and start the local application:

```powershell
.\.venv\Scripts\Activate.ps1
python .\manual_annotator.py
```

The application opens in the default browser. It runs locally and does not
upload the medical images to an external service.

## Draw and save a mask

1. Select a case and click `Load selected case`.
2. Use the red brush to cover both lung fields.
3. Change the brush size when working near a boundary.
4. Use the eraser to remove incorrect areas.
5. Enter the annotator name and select the image-quality status.
6. Add a note if any boundary is uncertain.
7. Click `Approve and save mask`.

The application converts the drawing into a binary PNG mask, restores it to the
original X-ray dimensions, saves it in `dataset/manual_masks`, and updates the
matching row in `dataset/metadata.csv`.

Repeat the process for all five case IDs listed in `dataset/README.md`.

## Recorded information

When a mask is approved, the application automatically updates its row in
`dataset/metadata.csv`. It records the annotator, approval status, annotation
date, elapsed time, image-quality status and notes.

## Validate the exported masks

After all five masks have been exported, run:

```powershell
python .\scripts\check_manual_masks.py
```

The checker confirms that all five files exist, are binary masks, and have the
same dimensions as their source X-rays.
