# Dataset Audit Plan

## Purpose

This audit checks whether TotalSegmentator version 1.0 is suitable for a
simple 2D five-organ segmentation extension. Model training is outside the
scope of this document.

## Proposed data

- Source: TotalSegmentator dataset, version 1.0
- DOI: 10.5281/zenodo.6802614
- Modality: CT
- Published size: 1,204 CT examinations
- Download size: 28.4 GB
- Target amount: approximately 1,000 2D images per organ

## Target definitions

| Output class | Source masks |
| --- | --- |
| Lungs | Five left and right lung-lobe masks combined |
| Heart | Myocardium and four chamber masks combined |
| Liver | Liver mask |
| Kidneys | Left and right kidney masks combined |
| Spleen | Spleen mask |

Background will be class 0. Organ labels will be mutually exclusive in the
prepared multi-class masks. Any overlap discovered during the audit must be
reported and resolved before preparation.

## Required checks

- Verify the archive checksum after download.
- Inspect the real archive directory structure.
- Count CT examinations and identify the patient or examination ID.
- Confirm that every required source mask is present.
- Count positive axial slices for each target organ.
- Confirm that approximately 1,000 usable slices can be selected per organ.
- Check image dimensions, voxel spacing and CT intensity ranges.
- Estimate extracted and prepared-data storage requirements.
- Define patient-level training, validation and test groups before selecting
  any slices.
- Check the dataset licence and record the required citation.

## Split rule

All slices from one CT examination must stay in one split. The intended ratio
is approximately 70% training, 15% validation and 15% test. The split will use
a fixed random seed and will be saved in a CSV file.

## Acceptance criteria

Dataset audit passes only if:

1. the images and required masks can be read correctly;
2. patient-level identifiers can be retained;
3. there are enough positive slices for all five targets;
4. the data can fit safely on the local disk; and
5. the licence permits use in this university project.

If any criterion fails, a smaller or better-suited public dataset will be
selected before model code is changed.

## Audit status

| Check | Current result |
| --- | --- |
| Baseline isolation | Passed; extension files are in `multiorgan_extension/` |
| Free disk space before download | 163.35 GB |
| Official archive size | 28.4 GB |
| Required mask names documented | Passed |
| Archive checksum | Passed |
| Source examinations | 1,204 |
| Usable examinations | 1,203; `s0864` excluded |
| Required files present | Passed; 18,061 files |
| Patient and positive-slice threshold | Passed for all five targets |
| Selected extracted size | 27.07 GiB |
| Free disk space after extraction | 111.78 GiB |
| Dataset audit decision | Passed with the conditions in `DATASET_AUDIT_REPORT.md` |
