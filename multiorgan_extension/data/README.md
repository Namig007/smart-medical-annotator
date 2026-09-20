# Data directory

This directory contains the audit tables, patient split, prepared-data
manifest and validation summaries.

The generated `prepared/` directory contains 5,000 image/mask pairs. The
`multiorgan_2d_colab.zip` archive contains the same prepared data and metadata
for model training. Both large generated outputs are ignored by Git.

The original extracted medical volumes remain under the ignored `.downloads/`
directory so they are not accidentally committed with the application source
code.

Model evaluation tables are stored as `evaluation_summary.json`,
`evaluation_per_patient.csv`, `evaluation_per_slice.csv` and
`evaluation_confusion_matrix.csv`.
