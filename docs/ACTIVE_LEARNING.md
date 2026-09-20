# Uncertainty Ranking and Correction Measurements

The model can rank validation images by prediction uncertainty. A pixel is
most uncertain when its lung probability is close to 0.5. The image score is
the average uncertainty over all pixels, and larger scores are ranked first.

Create the ranking with:

```powershell
python .\rank_uncertain_cases.py
```

The results are saved in `dataset/uncertainty_ranking.csv`. After creating this
file, the website button **Load most uncertain case** selects the highest-ranked
case that has not already been approved.

The ranking uses only model probabilities. It does not use expert masks or test
cases to choose the next image.

## Correction measurements

When a final mask is approved, the application compares it with the original
AI prediction and records:

- pixels added by the annotator;
- pixels removed by the annotator;
- total changed pixels;
- percentage of image pixels changed;
- annotation time;
- whether the prediction was accepted unchanged.

Check the saved records with:

```powershell
python .\scripts\check_assisted_annotations.py
```

These measurements help determine whether the AI suggestion reduces manual
annotation work.
