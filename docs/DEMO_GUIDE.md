# Demonstration Guide

A short screen recording can show the complete workflow in about three
minutes. Keep the terminal visible when starting the program, then switch to
the browser.

## Suggested recording order

1. Briefly state that the project segments five organs on 2D CT slices and
   retains the original chest X-ray lung annotator. It does not make a
   diagnosis.
2. Run `python .\smart_annotator.py` and open the local address shown in the
   terminal.
3. In the five-organ tab, leave the default prepared CT slice selected and
   press **Predict five organs**.
4. Point out the colors for lungs, heart, liver, kidneys and spleen. Mention
   the held-out mean Dice of 0.9005 and mean IoU of 0.8261.
5. Turn one organ off and move the opacity slider to demonstrate inspection.
6. Open the correction panel, select one organ, make a small brush or eraser
   correction and save it.
7. Show the downloadable class-index mask and explain the labels 0 to 5.
8. Open the original chest X-ray tab, predict one lung mask and briefly show
   that the previous editable workflow is still available.
9. Show `multiorgan_extension/docs/MODEL_EVALUATION_REPORT.md` and its good/failure
   examples.

Stop the website by pressing `Ctrl+C` in its terminal. If the X-ray approval
workflow is demonstrated, use a validation case that has not already been
approved to avoid replacing an existing annotation record.
