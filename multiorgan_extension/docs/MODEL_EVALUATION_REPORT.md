# Five-organ Model Evaluation

## Aim

The aim was to evaluate the trained five-organ segmentation
model on the fixed test set. The test patients were not used for training or
model selection.

The evaluated model is the checkpoint from epoch 32. It was selected because
it had the highest validation Dice during the 100-epoch training run.

## Test set

The test set contains 750 axial CT slices from 17 patients. All metrics in the
main result include every test slice. The images are 256 by 256 pixels and the
six classes are background, lungs, heart, liver, kidneys and spleen.

## Evaluation method

Dice and Intersection over Union (IoU) were calculated separately for each
organ. Pixels from all test slices were first combined for the main result.
The mean score is the unweighted average of the five organ scores; background
is not included.

A second analysis calculated the metrics separately for each patient. The
patient results were averaged, and 95% confidence intervals were estimated by
10,000 bootstrap samples of the 17 test patients. A normalized pixel confusion
matrix and visual good/failure examples were also created.

The model evaluation code independently loaded the saved checkpoint and repeated
inference over all 750 slices. The largest difference from the Colab result
was 0.000007 Dice, which is normal numerical variation between GPUs and mixed
precision runs.

## Main test result

| Organ | Dice | IoU |
|---|---:|---:|
| Lungs | 0.9750 | 0.9512 |
| Heart | 0.7756 | 0.6334 |
| Liver | 0.9451 | 0.8958 |
| Kidneys | 0.9300 | 0.8691 |
| Spleen | 0.8768 | 0.7807 |
| **Mean** | **0.9005** | **0.8261** |

The lungs produced the best result. Liver and kidneys also had Dice scores
above 0.92. The heart remained the most difficult organ and had the lowest
Dice and IoU.

## Patient-level result

The mean patient-level macro Dice was 0.8924 with a 95% bootstrap confidence
interval from 0.8175 to 0.9428. The mean patient-level macro IoU was 0.8411
with a confidence interval from 0.7639 to 0.8976.

| Organ | Patients containing organ | Mean patient Dice | Standard deviation | 95% CI |
|---|---:|---:|---:|---:|
| Lungs | 17 | 0.9601 | 0.0755 | 0.9190-0.9875 |
| Heart | 17 | 0.8589 | 0.2049 | 0.7489-0.9319 |
| Liver | 17 | 0.9013 | 0.2329 | 0.7857-0.9634 |
| Kidneys | 15 | 0.9136 | 0.0849 | 0.8667-0.9468 |
| Spleen | 16 | 0.8876 | 0.1555 | 0.8059-0.9508 |

Some CT scans do not cover the complete abdominal region. Therefore, kidneys
were present in 15 test patients and the spleen was present in 16.

## Confusion and visual analysis

The confusion matrix shows that approximately 98% of true lung pixels, 94% of
liver pixels, 94% of kidney pixels and 95% of spleen pixels received the
correct class. The heart had a lower correct pixel fraction of approximately
69%; about 30% of true heart pixels were classified as background.

The good examples show close agreement between the manual masks and model
predictions for all five organs. The failure examples mainly occur at boundary
slices where only a small part of an organ is visible. These small regions are
sometimes missed completely. One lung boundary example also contains a large
false-positive prediction outside the body.

The error images use green for true-positive pixels, red for false-positive
pixels and blue for false-negative pixels.

## Data quality check

Two test images (`s0192_z0294` and `s0212_z0326`) are completely black after
CT windowing even though their source masks contain an organ. Inspection of
the original volumes showed that these are end-of-volume slices containing
almost only -1024 HU values. Two similar slices occur in the training set.

The primary result includes these test slices. As a sensitivity check, their
exclusion changes mean Dice from 0.9005 to 0.9014 and mean IoU from 0.8261 to
0.8277. The effect on the reported performance is therefore small. These
slices were excluded only when selecting the main visual failure examples, so
the figure shows model failures on usable CT images.

## Limitations

- The dataset contains 5,000 slices but only 112 patients.
- The evaluation uses one fixed test split and no external hospital dataset.
- The model processes each slice independently and cannot use information from
  neighbouring slices.
- Left and right lungs are combined, and left and right kidneys are combined.
- The cardiac masks are combined into one heart class.
- Small organ regions on boundary slices remain difficult for the model.
- Four source boundary slices have masks but no usable CT content.

The model is a university proof of concept and is not intended for clinical
diagnosis or treatment decisions.

## Output files

- `data/evaluation_summary.json` - full evaluation summary
- `data/evaluation_per_patient.csv` - one row per test patient
- `data/evaluation_per_slice.csv` - one row per test slice
- `data/evaluation_confusion_matrix.csv` - raw pixel confusion counts
- `outputs/evaluation/per_organ_metrics.png` - Dice and IoU chart
- `outputs/evaluation/confusion_matrix.png` - normalized confusion matrix
- `outputs/evaluation/good_examples.png` - one good example per organ
- `outputs/evaluation/failure_examples.png` - one failure example per organ

## Conclusion

The final mean test Dice is 0.9005 and the mean test IoU is 0.8261. The model
segments lungs, liver and kidneys well, while heart and small boundary regions
need the most improvement. The verified epoch-32 model is used by the website.
