# Montgomery County Chest X-ray Dataset

This directory uses de-identified frontal chest X-rays from the Montgomery
County Chest X-ray Set published by the U.S. National Library of Medicine.

Source: https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/

## Directory structure

```text
dataset/
  images/                  138 source chest X-rays
  reference_masks/
    left/                  supplied left-lung masks
    right/                 supplied right-lung masks
  expert_masks/            combined left and right lung masks
  manual_masks/            masks created for this project
  predictions/             binary masks produced by the model
  approved_masks/          final masks approved in the assisted interface
  metadata.csv             records for the five manual annotations
  predictions.csv          information about saved model predictions
  assisted_annotations.csv records for final assisted annotations
  uncertainty_ranking.csv  validation cases ranked by model uncertainty
  user_study.csv           annotator usability and trust ratings
  splits.csv               training, validation and test assignments
```

The separate reference masks are combined into one binary mask for model
training. Image and mask files are excluded from Git because the original
dataset remains available from the source above. Run the preparation script to
download and rebuild them.

The five cases used to practise manual annotation are:

- `MCUCXR_0001_0`
- `MCUCXR_0002_0`
- `MCUCXR_0003_0`
- `MCUCXR_0004_0`
- `MCUCXR_0005_0`

The dataset contains one image per case, so the case ID is also used as the
anonymous patient ID. The split is stratified by the diagnosis encoded in the
file name and uses a fixed random seed. This makes the split reproducible and
prevents the same patient from appearing in more than one group.
