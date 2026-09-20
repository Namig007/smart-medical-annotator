# Smart Medical Annotator: Project Scope

## Project definition

The first version will be an AI-assisted tool for annotating lung fields in
frontal chest X-ray images.

The system suggests a lung mask. A human annotator remains responsible for
correcting and approving the final mask.

## Project parameters

| Item | Choice |
| --- | --- |
| Medical-image modality | 2D posterior-anterior chest X-ray (PNG) |
| Organ or abnormality | Left and right lung fields |
| Desired label type | Binary semantic-segmentation mask |
| Public dataset | Montgomery County Chest X-ray Set |
| GPU access | Yes: NVIDIA GeForce RTX 3050 Laptop GPU, 4 GB VRAM |

Manual masks are created with a small local Gradio image editor suited to the
dataset's 2D PNG images.

## Label convention

- `0`: background
- `1`: lung field (left or right lung)

Both lungs will be combined into one binary target class. Every saved mask must
have exactly the same width and height as its source image.

## Dataset choice

The Montgomery County Chest X-ray Set is published by the U.S. National Library
of Medicine. It contains 138 de-identified frontal chest X-rays in PNG format,
including 80 normal cases and 58 cases with tuberculosis manifestations. Manual
left- and right-lung masks are provided.

Official resources:

- Dataset information: https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html
- Dataset files: https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/

The supplied expert masks will be kept as reference labels. Five images will be
annotated independently and compared with these references to check that the
annotation and export process works correctly.

## User workflow

1. Open one chest X-ray.
2. Display the image and any existing mask.
3. Create or edit a binary lung mask manually.
4. Request an AI-suggested mask.
5. Accept, reject, or correct the suggestion.
6. Save the approved mask and simple annotation metadata.
7. Continue to the next image.

## Scope limitations

The first version will not include 3D images, multiple organs or diseases,
diagnosis, user accounts, cloud deployment, hospital integration, or automatic
clinical decision-making.
