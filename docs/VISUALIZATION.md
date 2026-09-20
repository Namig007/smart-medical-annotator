# Annotation Visualization

The visualization program reloads one source X-ray and its saved manual mask.
It checks that their dimensions match and displays three views:

1. the original grayscale X-ray;
2. the binary lung mask;
3. the mask as a transparent red overlay on the X-ray.

## Display an annotation

Activate the project environment and provide one of the case IDs from
`dataset/metadata.csv`:

```powershell
.\.venv\Scripts\Activate.ps1
python .\visualize_annotation.py MCUCXR_0001_0
```

The program saves the review figure in `outputs` and opens it in the default web
browser. This avoids requiring a separate desktop graphics toolkit.

## Save a review figure

A figure can also be saved without opening a window:

```powershell
python .\visualize_annotation.py MCUCXR_0001_0 --save outputs\MCUCXR_0001_0_review.png --no-show
```

The same command can be used with cases `MCUCXR_0002_0` through
`MCUCXR_0005_0`.
