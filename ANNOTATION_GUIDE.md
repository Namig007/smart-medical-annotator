# Lung Field Annotation Guide

## Annotation target

Create one binary label named `Lungs` that contains both the left and right lung
fields on a frontal chest X-ray. The two fields may be disconnected but belong
to the same label.

## Boundary rules

- Follow the visible outer lung boundary inside the rib cage.
- Exclude the portion of the lung hidden behind the heart, following the
  convention used for the Montgomery County reference masks.
- Follow the visible heart border, aortic line and pericardial line on the
  medial boundary.
- Follow the diaphragm and retain the sharp costophrenic angles at the lower
  outer corners of the lungs.
- When disease obscures a boundary, draw a smooth inferred boundary using the
  surrounding anatomy.

## Exclusions

Do not label the heart, mediastinum, ribs, clavicles, diaphragm, abdomen, image
background, text markers or medical devices. Abnormalities inside the lung are
not separate labels because the target is the complete lung field.

## Difficult images

- Use `uncertain` in the metadata when a boundary can be estimated but is not
  clearly visible, and briefly describe the uncertain area in `notes`.
- Use `not_assessable` when the image is corrupted or the lung boundaries
  cannot be estimated reliably. Do not approve a mask for that image.
- Do not omit small visible parts of a lung. Zoom in and follow the same boundary
  rules used for the rest of the image.

## Output requirements

- Save one mask for each image in `dataset/manual_masks`.
- Use the same case ID as the source image, for example
  `MCUCXR_0001_0.png`.
- The mask width and height must match the source image exactly.
- Background is the logical label `0` and lung is the logical label `1`. In the
  saved PNG file these are stored as pixel values `0` and `255`; the data loader
  will convert every value above zero back to label `1`.
- Record the annotator, status, date, time and any uncertainty in
  `dataset/metadata.csv`.

## Review

Compare each completed practice mask with the supplied left and right reference
masks only after finishing the manual annotation. This avoids copying the
reference while drawing.
