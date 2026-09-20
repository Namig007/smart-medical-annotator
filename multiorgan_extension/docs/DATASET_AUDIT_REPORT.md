# Dataset Audit Report

## Result

The dataset audit passed. TotalSegmentator version 1.0 contains enough masked 2D slices
for the proposed five-organ project.

One source examination, `s0864`, must be excluded because its CT file is
corrupted in the official archive. The full downloaded archive has the correct
official MD5 checksum, so this is not a download error.

## Source verification

| Check | Result |
| --- | --- |
| Source examinations | 1,204 |
| Usable examinations after exclusion | 1,203 |
| Archive size | 26.45 GiB |
| Official MD5 | `f0fbb3f91d9d99f2169863545f577b30` |
| Calculated MD5 | `f0fbb3f91d9d99f2169863545f577b30` |
| Required extracted files | 18,061 |
| Required files present | Yes |
| Selected extracted size | 27.07 GiB |
| Free disk space after extraction | 111.78 GiB |

Only CT volumes, `meta.csv` and the masks needed for the five targets were
extracted. Unrelated masks remain available in the original ZIP archive.

## Feasibility audit

The audit prioritised examinations covering both the thorax and abdomen. It
stopped after every target had at least 1,000 positive slices from at least 100
patients. The threshold was reached after 112 patients.

| Target | Patients with positive masks | Positive slices |
| --- | ---: | ---: |
| Lungs | 112 | 16,457 |
| Heart | 112 | 6,298 |
| Liver | 112 | 10,773 |
| Kidneys | 100 | 6,863 |
| Spleen | 111 | 6,406 |

These counts are from the feasibility subset, not the full dataset. They are
already sufficient to prepare approximately 1,000 examples per target.

## Geometry and intensity check

The 112 audited examinations use 1.5 mm spacing in all three dimensions. Their
in-plane dimensions vary because the volumes are stored at a consistent
physical spacing rather than a fixed pixel size. The number of axial slices
ranges from 62 to 835.

Ten representative CT volumes were checked for intensity values. The observed
values include air, soft tissue and dense material. A fixed clipping range will
therefore be applied during Data preparation before normalization. The initial simple
setting will be `-1000` to `1000` Hounsfield units.

## Patient-level split

Each folder ID represents one CT examination. Data preparation will assign examination
IDs to training, validation and test groups before any 2D slices are selected.
All slices from one examination will remain in the same group.

## Source and use

- Dataset: TotalSegmentator version 1.0
- DOI: 10.5281/zenodo.6802614
- Associated paper: *TotalSegmentator: robust segmentation of 104 anatomical
  structures in CT images*

The version 1.0 Zenodo record is publicly downloadable but does not display a
specific data licence in its licence field. The raw CT data will not be
redistributed with the project. The dataset and associated paper must be cited
in the report.

## Decision for Data preparation

Proceed with the dataset under these conditions:

1. exclude `s0864`;
2. create the patient-level split before slice selection;
3. retain only de-identified examination IDs in generated manifests;
4. do not redistribute the raw dataset; and
5. cite the dataset and paper.
