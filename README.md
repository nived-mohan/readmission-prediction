# Hospital readmission prediction

This repository contains an educational project that predicts 30-day readmission for diabetic hospital encounters. The full project, notebooks, API, Docker setup, tests, results, and dataset citation are in [`readmission-prediction/README.md`](readmission-prediction/README.md).

## Current results

- Patient-grouped held-out test ROC-AUC: **0.681**
- Patient-grouped held-out test PR-AUC: **0.249** (test base rate: 0.114)
- Cost-assumption threshold: **0.56**, selected from training-only out-of-fold predictions

This is a learning project, not a clinical tool. It has not been validated for use in patient care.

The raw dataset and trained model files are excluded from Git. Follow the project README to place the UCI data locally, train the model, run the API, and build the container.
