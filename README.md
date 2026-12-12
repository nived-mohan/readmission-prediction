# Hospital readmission prediction

This repository contains an educational project that predicts 30-day readmission for diabetic hospital encounters. The full project, notebooks, API, Docker setup, tests, results, and dataset citation are in [`readmission-prediction/README.md`](readmission-prediction/README.md).

## Run it locally

The raw UCI CSV files are excluded from Git. Place `diabetic_data.csv` and `IDS_mapping.csv` in `readmission-prediction/data/raw/`, then open the `readmission-prediction` folder in VS Code. In its terminal, create/activate the environment and install packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-api.txt
```

Select `.venv` as the notebook kernel and run `01_eda.ipynb`, `02_cleaning.ipynb`, `03_baseline.ipynb`, and `04_evaluation.ipynb` in order. The full setup, API, Docker, and troubleshooting steps are in the [project README](readmission-prediction/README.md).

## Current results

- Patient-grouped held-out test ROC-AUC: **0.681**
- Patient-grouped held-out test PR-AUC: **0.249** (test base rate: 0.114)
- Cost-assumption threshold: **0.56**, selected from training-only out-of-fold predictions

This is a learning project, not a clinical tool. It has not been validated for use in patient care.

The raw dataset and trained model files are excluded from Git. Follow the project README to set up the data and model locally, run the API, and build the container. This is an educational project, not a clinical tool.
