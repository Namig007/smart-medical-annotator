# Model Evaluation

Model: `lung_unet_epoch_9`  
Threshold: `0.5`  
Image size: `256 x 256`  
Evaluation set: `20 held-out test cases`

The test set was not used for model training, checkpoint selection or uncertainty ranking.

## Segmentation results

| Group | Cases | Dice | IoU | Precision | Sensitivity |
| --- | ---: | ---: | ---: | ---: | ---: |
| All test cases | 20 | 0.9551 | 0.9160 | 0.9841 | 0.9295 |
| Normal | 12 | 0.9627 | 0.9286 | 0.9847 | 0.9422 |
| Tuberculosis | 8 | 0.9436 | 0.8971 | 0.9831 | 0.9105 |

## Lowest-Dice cases

| Case | Class | Dice |
| --- | --- | ---: |
| MCUCXR_0258_1 | tuberculosis | 0.8142 |
| MCUCXR_0072_0 | normal | 0.9180 |
| MCUCXR_0162_1 | tuberculosis | 0.9474 |

Failure figures are stored in `outputs/failure_cases`. Red pixels are false-positive regions and blue pixels are missed lung regions.

These results evaluate lung-mask segmentation only. They do not measure tuberculosis diagnosis or clinical decision-making.
