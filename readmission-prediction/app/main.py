"""Inference API for the 30-day readmission learning project."""

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cleaning import CAT_FILL_COLS  # noqa: E402
from features import add_features  # noqa: E402

MODEL = joblib.load(ROOT / "models" / "lgbm_pipeline.joblib")
with (ROOT / "models" / "meta.json").open() as file:
    META = json.load(file)

app = FastAPI(
    title="30-day readmission risk API",
    description=(
        "Educational inference service for the UCI Diabetes 130-US Hospitals "
        "dataset. Scores are not calibrated probabilities or clinical advice."
    ),
    version="1.0.0",
)


class Patient(BaseModel):
    """A cleaned model-input record without target or patient identifiers."""

    record: dict[str, Any]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient) -> dict[str, Any]:
    missing = [column for column in META["input_columns"] if column not in patient.record]
    if missing:
        raise HTTPException(status_code=422, detail={"missing_fields": missing})

    frame = pd.DataFrame(
        [{column: patient.record[column] for column in META["input_columns"]}],
        columns=META["input_columns"],
    )
    for column in CAT_FILL_COLS:
        if column in frame:
            frame[column] = frame[column].fillna("Unknown")
    for column in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        frame[column] = frame[column].astype(str)

    engineered = add_features(frame)
    features = engineered.reindex(columns=META["model_columns"])
    if features.isna().any().any():
        raise HTTPException(status_code=422, detail="Record contains unusable missing values")

    score = float(MODEL.predict_proba(features)[0, 1])
    threshold = float(META["threshold"])
    return {
        "risk_score": round(score, 4),
        "flagged": score >= threshold,
        "threshold": round(threshold, 4),
        "note": "Score is not a calibrated probability. This educational model is not medical advice.",
    }
