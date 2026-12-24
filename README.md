# Hospital readmission prediction

Which patients with diabetes will be back in hospital within 30 days? This project cleans 101,766 real hospital visits, trains a LightGBM model on them, and serves it through a tested API and a browser demo.

**[Try the live demo](https://nived-mohan.github.io/readmission-prediction/demo/)**

[![The demo: change a hospital visit and see the estimated chance of readmission](readmission-prediction/docs/demo.png)](https://nived-mohan.github.io/readmission-prediction/demo/)

This is a learning project on data from 1999–2008. It isn't validated for patient care and isn't medical advice.

## Results

Tested on 19,773 visits by 13,998 patients the model had never seen:

| Measure | Result | For comparison |
|---|---|---|
| ROC-AUC | **0.681** (95% interval 0.669–0.694) | 0.500 is guessing |
| PR-AUC | **0.249** (95% interval 0.225–0.275) | 0.114 is guessing |
| Readmissions caught by flagging the riskiest 20% | **41%** | 20% if flagged at random |
| Calibration error | **0.9 percentage points** | 32.1 before calibration |

The model is modest, and most readmissions still go unflagged. These records only explain part of why people return.

## What I took care with

- **No patient in both sets.** One person can have many visits. Splitting by patient, not by row, stops the model from being tested on people it has already seen.
- **Scores you can read as chances.** Class weights help the model rank patients, but push its scores far too high. Platt scaling, fitted on out-of-fold training predictions, brings them back in line with what really happened.
- **A locked test set.** The threshold, calibration, and parameters were all chosen on training patients. The 95% intervals resample whole patients, because visits by one person are related.
- **Race isn't needed.** In cross-validation the model scores the same without it (PR-AUC 0.230 both ways). It's still in this version so that the published results stay comparable, and it's the first thing I'd remove from a real one.

![Calibration before and after](readmission-prediction/docs/calibration_test.png)

## How it works

```mermaid
flowchart LR
    A[101,766 visits] --> B[Clean and add features]
    B --> C[Split by patient]
    C --> D[Compare models with 5-fold CV]
    D --> E[Tune LightGBM with Optuna]
    E --> F[Calibrate and pick threshold]
    F --> G[Test once]
    F --> H[FastAPI service]
    F --> I[Browser demo]
```

The browser demo runs the real model, all 489 trees, in plain JavaScript. A test checks that it gives the same answers as Python.

## Run it

The trained model is included, so the API works straight after cloning:

```bash
git clone https://github.com/nived-mohan/readmission-prediction.git
cd readmission-prediction/readmission-prediction
python3 -m venv .venv
.venv/bin/pip install -r requirements-api.txt pytest
.venv/bin/pytest -q
.venv/bin/uvicorn app.main:app
```

Open http://127.0.0.1:8000/docs, or send the sample visit:

```bash
curl -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d @sample_request.json
```

```json
{
  "risk_score": 0.3826,
  "readmission_probability": 0.084,
  "average_probability": 0.114,
  "flagged": false,
  "threshold": 0.56,
  "top_factors": [{"input": "number_inpatient", "effect": "lowers"}, "..."],
  "note": "Educational model, not validated for patient care. Not medical advice."
}
```

Impossible values, such as an unknown age bracket or −5 visits, get a 422 reply that says what to fix.

**To retrain,** put the [UCI files](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) in `readmission-prediction/data/raw/`, install `requirements.txt`, then run `python -m src.train` (about 2 minutes) and `python -m src.export_demo`.

## Where things are

| Part | Files |
|---|---|
| Exploration and model comparison | `readmission-prediction/notebooks/` |
| Cleaning, features, training, calibration | `readmission-prediction/src/` |
| API and Dockerfile | `readmission-prediction/app/`, `readmission-prediction/Dockerfile` |
| Tests, run on every push | `readmission-prediction/tests/`, `demo/parity.test.mjs` |
| Browser demo | `demo/` |
| Full method, model comparison, and subgroup results | [`readmission-prediction/README.md`](readmission-prediction/README.md) |

## About

Built by [Nived Mohan](https://www.linkedin.com/in/nived-mohan-23170432b/) to learn machine learning.

Data: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J (CC BY 4.0).
