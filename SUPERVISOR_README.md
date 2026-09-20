# Smart Medical Annotator: Supervisor Package

This package contains the completed chest X-ray proof of concept and its
five-organ 2D CT extension. The extension segments lungs, heart, liver,
kidneys and spleen. It is an academic demonstration and is not intended for
clinical use.

## Main results

- CT data preparation: 5,000 axial slices from 112 patients
- Patient-level CT split: 78 training, 17 validation and 17 test patients
- CT training: 100 epochs in Google Colab with training-only augmentation
- Selected checkpoint: epoch 32, chosen using validation Dice
- CT test set: 750 slices from 17 held-out patients
- CT mean Dice: 0.9005
- CT mean IoU: 0.8261
- Original X-ray test Dice: 0.9551 on 20 held-out images

The full per-organ results, patient-level analysis and limitations are in
`multiorgan_extension/docs/MODEL_EVALUATION_REPORT.md`. Training curves and good/failure
examples are under `multiorgan_extension/outputs/`.

## Run the website

Use Python 3.12 or a compatible recent Python version. From the extracted
project folder, run:

```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python .\smart_annotator.py
```

Open `http://127.0.0.1:7860` if the browser does not open automatically.
The five-organ CT tab contains prepared examples with reference masks. The
original chest X-ray tab is kept as a separate workflow.

Both trained model files are included:

- `multiorgan_extension/outputs/colab_training/results/best_model.pt`
- `models/lung_unet.pt`

The program uses a CUDA GPU when one is available and otherwise uses the CPU.

## Suggested review order

1. Read `README.md` for the complete project overview.
2. Read the dataset, preparation, training, evaluation and website reports in
   `multiorgan_extension/docs/`.
3. Inspect `training_curves.png` and the model evaluation figures.
4. Open `notebooks/Colab_Training.ipynb` to review the Colab training.
5. Run `smart_annotator.py` to test both interface tabs.
6. Start a local server for `docs/` or open the GitHub Pages address to test
   browser-based prediction and mask correction.

## Data included in this package

To keep the package suitable for sending, it contains a small set of prepared
CT demonstration slices with their masks, the 21 X-ray validation cases used
by the website and two additional X-ray fixtures required by the automated
tests. The complete 5,000-slice prepared CT archive, the 28.4 GB raw
TotalSegmentator download, the Python virtual environment, caches and the
large resumable-training checkpoint are not included.

The complete CT manifest is retained as
`multiorgan_extension/data/prepared_manifest_full.csv`, while
`prepared_manifest.csv` lists only the packaged demonstration slices used by
the website. The full evaluation tables from all 750 CT test slices are also
included. Data preparation can be reproduced with the scripts in
`multiorgan_extension/scripts/`, and training can be repeated with the Colab
notebook after preparing the complete dataset.

## Important limitations

- The CT model works on individual 2D slices and does not use 3D context.
- Uploaded CT images must use the same 256 by 256 grayscale preprocessing as
  the training data.
- The data comes from public research datasets and does not provide an
  external hospital test set.
- The application is for education and research, not diagnosis.
