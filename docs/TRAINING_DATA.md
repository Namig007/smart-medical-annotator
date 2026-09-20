# Training Data

The model uses all 138 chest X-rays and the expert lung outlines supplied with
the Montgomery County dataset. The supplied left and right lung masks are
combined into one binary mask where 0 is background and 255 is lung.

## Prepare the files

From the project directory, with the virtual environment active, run:

```powershell
python .\scripts\prepare_training_data.py
```

The script downloads missing files, creates the combined masks and writes
`dataset/splits.csv`. Existing downloads are kept, so the command can be run
again after an interrupted download.

## Data split

The split uses a fixed random seed and keeps normal and tuberculosis cases in
similar proportions:

- 97 training cases
- 21 validation cases
- 20 test cases

There is one X-ray per anonymous case in this dataset. Therefore, assigning a
case to only one split also prevents patient overlap.

## Loader output

`LungDataset` reads one paired image and mask at a time. Both are resized to
256 by 256 pixels. It returns:

- `case_id`: anonymous case name
- `image`: grayscale NumPy array with shape `(1, 256, 256)` and values from 0
  to 1
- `mask`: binary NumPy array with shape `(1, 256, 256)` and values 0 or 1

Nearest-neighbour resizing is used for masks so no extra label values are
created.

## Check the prepared data

```powershell
python .\scripts\check_training_data.py
python -m unittest discover -s tests -v
```

The first command checks all image-mask pairs, dimensions, mask values and
split counts. The second command runs the automated code tests.

To inspect one prepared image and expert mask visually, run:

```powershell
python .\visualize_annotation.py MCUCXR_0104_1 --expert
```

The browser opens a three-panel figure containing the original X-ray, the
binary mask and a red overlay.
