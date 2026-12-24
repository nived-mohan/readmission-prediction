# Hospital readmission prediction

An educational machine-learning project that ranks hospital encounters by the chance of a diabetes patient being readmitted within 30 days. This page has the full method and results. For a quick overview and the [live demo](https://nived-mohan.github.io/readmission-prediction/demo/), see the [main README](../README.md).

## Problem

The target is `readmitted == "<30"`. Only about 11% of encounters are positive, so this project reports PR-AUC and ROC-AUC rather than accuracy. It is a learning project, not a clinical tool.

## Data

The project uses the UCI Diabetes 130-US Hospitals dataset (1999–2008), containing 101,766 encounters and 50 columns. After removing expired/hospice discharges, invalid gender rows, and uninformative columns, 99,340 rows and 46 columns remain. The data is licensed CC BY 4.0. The raw CSVs belong in `data/raw/` and are intentionally excluded from Git.

Citation: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. [https://doi.org/10.24432/C5230J](https://doi.org/10.24432/C5230J).

## Approach

- Cleaning is shared by the notebooks and API in `src/cleaning.py`. Only `?` is missing; `None` is preserved as a meaningful category.
- Patients, not rows, are assigned to the 80/20 split. The training set has 79,567 encounters from 55,989 patients; the test set has 19,773 encounters from 13,998 patients. Patient overlap is zero.
- `patient_nbr` is used only for grouping and never as a feature. Admission, discharge, and source ID codes are treated as categories.
- Feature engineering adds age midpoint, prior visit totals, medication counts, lab-tested flags, and broad ICD-9 diagnosis groups.
- Models are compared with five-fold patient-grouped cross-validation on training data. The LightGBM pipeline uses one-hot encoding, scaling, class weights, and `subsample_freq=1`.
- A 5:1 false-negative-to-false-positive cost assumption selects the decision threshold from training out-of-fold scores. The test set is kept out of tuning and threshold selection.

## Results

Five-fold patient-grouped CV comparison on the training set:

| Model | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| Dummy (prior) | 0.500 | 0.114 |
| Logistic Regression (original features) | 0.653 | 0.210 |
| Logistic Regression (engineered features) | 0.661 | 0.213 |
| Random Forest (engineered) | 0.670 | 0.217 |
| LightGBM (engineered) | 0.675 | 0.228 |
| LightGBM with saved Optuna parameters (OOF) | 0.676 | 0.230 |

The earlier 25-trial Optuna search recorded a best PR-AUC of 0.2278. The saved parameters were then applied to the corrected feature matrix with categorical ID codes; that fixed model produced OOF PR-AUC 0.230. No further parameter search was performed after the test results were seen.

The corrected final model scored **ROC-AUC 0.681** and **PR-AUC 0.249** on the held-out test set (test positive rate 0.114). This PR-AUC is about 2.2 times the positive-class base rate.

The training-only cost threshold is **0.56**. At that threshold, OOF precision is 0.228 and recall is 0.394; on the test set, precision is 0.232 and recall is 0.406, with about 19.9% of encounters flagged. This threshold is an assumption-driven illustration, not a clinical policy.

The class-weighted scores are far too high to read as chances: on the test set they are off by 32.1 percentage points on average. `src/train.py` fits Platt scaling on the training out-of-fold scores, which cuts that to 0.9 points and the Brier score from 0.205 to 0.095 (always predicting the base rate scores 0.101). Calibration does not change the ranking, so ROC-AUC, PR-AUC, and the flagged patients stay the same. The API returns both numbers.

The 95% intervals on the test set, from resampling whole patients 1,000 times, are 0.669–0.694 for ROC-AUC and 0.225–0.275 for PR-AUC. All of these numbers are in [`docs/metrics.json`](docs/metrics.json).

Leaving out race does not change cross-validated performance (ROC-AUC 0.676 and PR-AUC 0.230 with and without it). Run `python -m src.without_race` to check.

SHAP ranks prior inpatient visits, discharge disposition, and total prior visits among the most influential features. SHAP values describe model behavior, not causes.

Subgroup results are saved in [`docs/subgroup_results.csv`](docs/subgroup_results.csv). Results vary across age and race groups; for example, the 90–100 age bracket has ROC-AUC 0.536 and threshold recall 0.235 (547 encounters, 68 positives), while the `race=Unknown` group has recall 0.250 (447 encounters, 32 positives). These small groups have noisy estimates and should not be used to make eligibility or care decisions.

Analysis plots:

- [EDA missingness](docs/eda_missingness.png)
- [EDA readmission rate by age](docs/eda_age.png)
- [EDA readmission rate by prior visits](docs/eda_prior_visits.png)
- [EDA readmission rate by length of stay](docs/eda_length_of_stay.png)
- [EDA repeat encounters](docs/eda_repeat_encounters.png)
- [Precision-recall curve](docs/pr_curve.png)
- [Calibration curve before calibration, training OOF](docs/calibration.png)
- [Calibration before and after, test set](docs/calibration_test.png)
- [SHAP summary](docs/shap_summary.png)

## Limitations

- Data comes from 130 US hospitals during 1999–2008; care practices and coding have changed.
- Performance is modest, and tuning added little. Available fields carry limited signal.
- Calibration was checked on the same 1999–2008 data. It may not hold for other hospitals or years.
- The threshold uses an assumed 5:1 cost ratio, not a clinical finding.
- Subgroup estimates can be noisy, especially for smaller groups.
- The model has not been validated on any hospital's current data and must not be used for clinical decisions.

## Run the notebooks in VS Code

Open the `readmission-prediction` folder in VS Code. The raw data files must be in `data/raw/`:

```text
data/raw/diabetic_data.csv
data/raw/IDS_mapping.csv
```

In the VS Code terminal, run these commands from this folder. Create the virtual environment only if `.venv` does not already exist:

```bash
# Run this line only if .venv does not exist yet:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-api.txt
```

On Windows PowerShell, activate the environment with `\.venv\Scripts\Activate.ps1` instead. In each notebook, select the `.venv` Python interpreter as its kernel, then run notebooks in order: `01_eda.ipynb`, `02_cleaning.ipynb`, `03_baseline.ipynb`, and `04_evaluation.ipynb`.

The baseline notebook runs 25 Optuna trials only when `models/best_params.json` is absent. When that file exists, it loads `best_params` and skips the search. If you see `NameError: name 'study' is not defined` in a separate artifact-save cell, do not reference `study.best_params`; `study` exists only during a fresh search. The notebook's final-fit cell reloads the saved parameters and saves the model. Keep the held-out test set locked after final evaluation.

## Setup and run

From this directory, create and activate the environment, then install the pinned dependencies:

```bash
# Run this line only if .venv does not exist yet:
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-api.txt
```

Download `diabetic_data.csv` and `IDS_mapping.csv` from the [UCI dataset page](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) into `data/raw/`. Do not commit the source data.

The notebook steps above assume you have already installed the dependencies and selected the `.venv` kernel. For a fresh environment or another machine, follow the setup commands here first.

Start the API locally:

```bash
uvicorn app.main:app --reload
```

Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs), or send the synthetic example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d @sample_request.json
```

Run every test with `pytest -q`. The trained model is in the repository, so the API tests run without the dataset.

To retrain, calibrate, and test the model without the notebooks, run `python -m src.train`. Then `python -m src.export_demo` updates the browser demo.

Build and start the local container with:

```bash
docker build -t readmission-api .
docker run --rm -p 7860:7860 readmission-api
```

Then open [http://127.0.0.1:7860/docs](http://127.0.0.1:7860/docs). The raw data is not tracked by Git, and the image does not need it.

## Repository layout

```text
readmission-prediction/
├── app/                     # FastAPI service
├── data/raw/                # local source data; ignored by Git
├── docs/                    # analysis plots and subgroup results
├── models/                  # trained model, parameters, and settings
├── notebooks/               # EDA, cleaning, baseline, and evaluation
├── src/                     # cleaning, features, training, demo export
├── tests/                   # cleaning and API tests
├── Dockerfile
├── requirements-api.txt
└── requirements.txt
```
