# Model Prediction

The prediction program applies the trained U-Net to one chest X-ray. It uses
the same grayscale conversion, normalization and 256 by 256 image size used
during training.

The model produces a probability for every pixel. Probabilities of 0.5 or more
become lung pixels in the binary prediction. The predicted mask is then resized
to the original X-ray dimensions with nearest-neighbour interpolation.

## Run a prediction

Use a validation case while checking the program:

```powershell
python .\predict.py MCUCXR_0019_0
```

The command saves:

```text
dataset/predictions/MCUCXR_0019_0.png
outputs/MCUCXR_0019_0_ai_review.png
dataset/predictions.csv
```

The review figure opens in the default Windows image application. It contains
the original X-ray, expert mask, AI-predicted mask and a red prediction overlay.
`predictions.csv` records the case, model version, threshold, date, data split
and Dice score.

The review uses the 256 by 256 arrays processed by the model so it can be
created quickly. The separate binary prediction is still saved at the full
original X-ray resolution.

To create the files without opening the review figure, run:

```powershell
python .\predict.py MCUCXR_0019_0 --no-show
```

The test cases are kept for the final evaluation and should not be used while
adjusting the model or prediction threshold.
