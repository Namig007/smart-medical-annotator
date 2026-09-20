# Website Integration

## Aim

The aim was to add the five-organ CT model to the Smart Medical
Annotator without removing the completed chest X-ray baseline.

## Interface design

The website now contains two tabs.

### Five-organ CT

This is the default tab. It uses the epoch-32 checkpoint selected from the
completed 100-epoch training run and provides:

- selection from the 750 prepared test slices;
- upload of a preprocessed 2D grayscale CT image;
- inference using the saved epoch-32 model;
- colored overlays for lungs, heart, liver, kidneys and spleen;
- controls for visible organs and overlay opacity;
- reference overlays and per-slice Dice/IoU for prepared test slices;
- download of the raw class-index mask;
- correction of one organ at a time with a brush and eraser; and
- saving the corrected complete mask.

The colors used in the interface are blue for lungs, red for heart, orange for
liver, green for kidneys and purple for spleen.

The downloadable mask is a grayscale PNG containing class numbers rather than
display colors:

| Pixel value | Class |
|---:|---|
| 0 | background |
| 1 | lungs |
| 2 | heart |
| 3 | liver |
| 4 | kidneys |
| 5 | spleen |

For correction, the user selects one organ and edits a binary red layer. This
keeps manual editing simple and avoids drawing several class colors at the
same time. Saving the layer merges it into the full six-class mask.

### Original chest X-ray

The completed Montgomery lung annotation workflow remains in a separate tab.
Its prediction, correction, approval, uncertainty ranking and metadata
functions were preserved.

## Input limitation

The upload control accepts common image files through Gradio, but the model
expects the same input used during training: a 256 by 256, 8-bit grayscale CT
slice produced with the -1000 to 1000 HU window. The website does not yet
convert raw DICOM or NIfTI volumes.

## Verification

The following checks were completed:

- the complete Gradio interface builds successfully;
- the trained checkpoint loads on the available GPU;
- a prepared test slice produces a valid 256 by 256 class mask;
- the overlay and reference mask remain aligned;
- an organ layer can be opened and saved back into the class mask;
- the raw prediction and corrected mask can be downloaded; and
- all 43 automated project tests pass, including seven multi-organ interface
  tests.

## Main files

- `smart_annotator.py` - shared two-tab website
- `multiorgan_extension/web_interface.py` - CT inference and interface logic
- `tests/test_multiorgan_web.py` - interface utility tests
- `outputs/web_predictions/` - generated class-index masks

## Conclusion

The website now demonstrates five-organ CT segmentation
and correction while retaining the completed chest X-ray proof of concept.
