# Google Colab Training Guide

## Files needed

Use these two files:

- `notebooks/Colab_Training.ipynb`
- `data/multiorgan_2d_colab.zip`

The ZIP is approximately 137 MB. The original TotalSegmentator download is
not needed for training.

## Prepare Google Drive

1. Open Google Drive.
2. Create a folder named `smart_medical_annotator` directly inside My Drive.
3. Upload `multiorgan_2d_colab.zip` into that folder.

The expected location is:

`MyDrive/smart_medical_annotator/multiorgan_2d_colab.zip`

## Open the notebook

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File > Upload notebook**.
3. Upload `Colab_Training.ipynb`.
4. Select **Runtime > Change runtime type**.
5. Choose **T4 GPU** and save.
6. Run the notebook cells in order, starting from the top.
7. Accept the Google Drive permission request in the first cell.

Do not change the train, validation or test split. The notebook checks that
the patient groups remain separate before training starts.

## During training

The extended experiment is configured for a maximum of 100 epochs and batch
size 12. Early stopping is disabled for this run. The checkpoint with the
highest validation Dice is always saved as `best_model.pt`, even when a later
epoch has a worse validation result. Training-only augmentation uses small
rotations, translations, scaling, brightness and contrast changes.

The training cell prints one line after each epoch containing training and
validation loss, Dice and IoU. Results and checkpoints are saved in:

`MyDrive/smart_medical_annotator/training_results/`

If a partial run is stored in a differently named output folder, rename that
folder to `training_results` before running the updated notebook. With
`RESUME = True`, the notebook resumes from the epoch following the most recent
saved checkpoint. If it unexpectedly starts from epoch 1, stop the cell and
check the folder name and `last_checkpoint.pt` location.

If a CUDA out-of-memory error appears, change `BATCH_SIZE = 12` to
`BATCH_SIZE = 8`, reconnect the runtime and run the notebook again.

## Continue after a disconnection

The notebook saves `last_checkpoint.pt` after every completed epoch. To
continue:

1. Reopen the notebook and select a T4 GPU.
2. Leave `RESUME = True` in the configuration cell.
3. Run all cells again from the beginning.

The dataset will be extracted again into the new Colab session, and training
will continue from the last saved epoch.

## When training finishes

Check that `training_results` contains:

- `best_model.pt`
- `last_checkpoint.pt`
- `training_history.csv`
- `training_curves.png`
- `test_metrics.json`
- `test_good_and_failure_examples.png`

Download the whole `training_results` folder and copy its contents into
`multiorgan_extension/outputs/colab_training/results/` in the local project.
These files are used for the independent model evaluation and the website.
