# U-Net Training

The lung segmentation model is a small two-level U-Net. It uses one grayscale
input channel and produces one output value for each pixel. The output values
are logits, which are converted to lung probabilities with the sigmoid
function.

The loss is an equal combination of binary cross-entropy and Dice loss. Binary
cross-entropy evaluates individual pixels, while Dice loss compares the overlap
between the predicted and expert masks.

## Train the model

Activate the virtual environment and run:

```powershell
python .\train_model.py --epochs 10
```

The script automatically uses an NVIDIA GPU when CUDA is available. It prints
the training loss, validation loss and validation Dice score after every epoch.
The resized images and masks are kept in memory during training so the original
large PNG files only need to be read once.

The best model is saved to:

```text
models/lung_unet.pt
```

The measurements from every epoch are saved to:

```text
outputs/training_history.csv
```

The test set is not used during training. It remains separate for the final
evaluation.

## Quick check

A one-epoch run can be used to check that the complete training process works:

```powershell
python .\train_model.py --epochs 1
```

This should identify the GPU, load 97 training cases and 21 validation cases,
complete one epoch, and save a checkpoint.

To check an existing checkpoint without training again, run:

```powershell
python .\scripts\check_trained_model.py
```

The command loads the saved weights and runs one validation image through the
model. The input and output should both have shape `(1, 1, 256, 256)`.
