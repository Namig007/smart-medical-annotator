# 2D Dataset Preparation

## Aim

The aim was to prepare a larger five-organ dataset for 2D
semantic segmentation. The completed chest X-ray baseline was not changed.

## Input data

The preparation used the 112 usable TotalSegmentator cases selected during
the dataset audit. Case `s0864` was not used because its CT file is corrupted in the
official archive.

The five target classes are:

| Label | Class | Source masks combined |
|---:|---|---|
| 0 | background | none |
| 1 | lungs | five lung lobes |
| 2 | heart | myocardium and four heart chambers |
| 3 | liver | liver |
| 4 | kidneys | left and right kidney |
| 5 | spleen | spleen |

## Patient-level split

A fixed random seed of 42 was used. Patients were split before choosing any
2D slices.

| Split | Patients | Slices |
|---|---:|---:|
| Training | 78 | 3,500 |
| Validation | 17 | 750 |
| Test | 17 | 750 |
| **Total** | **112** | **5,000** |

There are no patients shared between the three splits.

## Slice selection and preprocessing

Only axial slices containing at least one target organ were considered. An
organ was treated as present during selection when it occupied at least 25
pixels in the source mask. Selection was balanced so that every organ has at
least 700 positive training slices, 150 validation slices and 150 test
slices. A slice can contain several organs and therefore count toward several
organ totals.

For each selected slice:

1. CT intensity was clipped to -1000 to 1000 HU.
2. The clipped image was scaled to an 8-bit grayscale range of 0 to 255.
3. The CT image and mask were rotated together into the same axial view.
4. Both were resized to 256 by 256 pixels.
5. Bilinear interpolation was used for CT images and nearest-neighbour
   interpolation for masks.

The masks are single-channel PNG files containing integer class labels from 0
to 5. Augmentation was not applied here. It will be applied only to training
samples during Model training.

## Validation result

The saved PNG files were read again and checked independently.

- 5,000 image/mask pairs were found.
- Every image and mask is 256 by 256 pixels.
- Every mask contains only labels 0 to 5.
- There are no duplicate output names.
- There is no patient leakage between splits.
- Every organ exceeds the required number of positive slices in every split.

Positive mask counts after resizing are:

| Organ | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Lungs | 2,567 | 535 | 501 | 3,603 |
| Heart | 972 | 183 | 182 | 1,337 |
| Liver | 1,615 | 332 | 374 | 2,321 |
| Kidneys | 966 | 223 | 264 | 1,453 |
| Spleen | 965 | 208 | 222 | 1,395 |

The source masks had 26,557 overlapping pixels across the selected
full-resolution slices. These small source overlaps were resolved using the
fixed class order shown above so that every saved pixel has one class only.

## Outputs

- `data/prepared/images/` - grayscale CT slices
- `data/prepared/masks/` - multi-class masks
- `data/subject_splits.csv` - fixed patient assignments
- `data/prepared_manifest.csv` - one row per image/mask pair
- `data/label_map.json` - class numbers
- `data/data_preparation_summary.json` - preparation summary
- `data/prepared_dataset_validation.json` - independent validation result
- `outputs/prepared_data_samples.png` - visual examples
- `data/multiorgan_2d_colab.zip` - package for Google Colab

## Conclusion

The dataset preparation is complete. The resulting data was used for
training with augmentation in Google Colab on a T4 GPU.
