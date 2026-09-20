# Multi-organ extension

This folder contains the multi-organ extension of the Smart Medical Annotator.
The completed Montgomery chest X-ray baseline remains separate and unchanged.

The extension segments five organs on 2D CT slices:

- lungs (left and right lobes combined)
- heart (cardiac regions combined)
- liver
- kidneys (left and right combined)
- spleen

The data source is TotalSegmentator version 1.0. The dataset audit confirmed that the
required masks and positive slice counts are available. Examination `s0864`
is excluded because its CT file is corrupted in the official archive.

See `docs/DATASET_AUDIT_REPORT.md` for the completed audit and decision.

Data preparation produced 5,000 axial CT image/mask pairs at
256 x 256 pixels. The fixed patient-level split contains 78 training, 17
validation and 17 test patients, with no patient shared between splits. See
`docs/DATA_PREPARATION_REPORT.md` for the preparation method and validation results.

The Colab training notebook is stored at
`notebooks/Colab_Training.ipynb`, and the instructions are in
`docs/COLAB_TRAINING_GUIDE.md`. Training-only augmentation was used during
the 100-epoch run. The epoch-32 checkpoint was selected by validation Dice.

Independent test evaluation produced a mean Dice of
0.9005 and mean IoU of 0.8261. See `docs/MODEL_EVALUATION_REPORT.md` for the per-organ
results, patient-level analysis, visual examples and limitations.

The main `smart_annotator.py` website includes a
five-organ CT tab with prediction, overlays, per-slice metrics, mask download
and one-organ-at-a-time correction. The original X-ray tab remains available.
See `docs/WEBSITE_INTEGRATION_REPORT.md` for the interface description and limitations.
