# Annotation Workflow Evaluation

The timing values come from annotations completed in the web interface. Dice compares each saved mask with the dataset expert mask.

## Recorded results

| Method | Approved masks | Timed masks | Mean time | Median time | Mean Dice |
| --- | ---: | ---: | ---: | ---: | ---: |
| Manual | 5 | 5 | 13.0 min | 9.4 min | 0.9291 |
| AI-assisted | 5 | 5 | 5.9 min | 2.5 min | 0.9709 |

## AI correction record

- Mean changed image area: 0.4530%
- Accepted without editing: 0 of 5

## Interpretation

In this recorded sample, AI assistance reduced mean annotation time by 54.3% and increased mean Dice from 0.9291 to 0.9709. The result suggests that the tool helped this annotator complete these lung masks faster without reducing mask quality.

This is a small study with one annotator. The manual and AI-assisted groups also contain different X-rays, so image difficulty may affect the result and it should not be treated as a general clinical claim.

## Usability feedback

- Ease of use: 4/5
- Helpfulness of predictions: 5/5
- Trust before checking: 3/5
- Felt faster: Yes
- Comment: The predictions were useful, but small incorrect areas still needed checking.
