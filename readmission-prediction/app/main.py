"""Inference API for the 30-day readmission learning project."""

import json
import re
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.cleaning import CAT_FILL_COLS, EXCLUDE_DISCHARGE
from src.features import add_features
from src.modeling import ID_COLS, MODELS, calibrate, feature_sources

MODEL = joblib.load(MODELS / "lgbm_pipeline.joblib")
META = json.loads((MODELS / "meta.json").read_text())

DIAGNOSES = ["diag_1", "diag_2", "diag_3"]
ICD9 = re.compile(r"\d{1,3}(\.\d+)?|[VE]\d+(\.\d+)?|Unknown")
OPEN_LISTS = ["payer_code", "medical_specialty"]  # new values here count as "rare"

app = FastAPI(
    title="30-day readmission risk API",
    description=(
        "Educational inference service for the UCI Diabetes 130-US Hospitals "
        "dataset. Not validated for patient care and not medical advice."
    ),
    version="2.0.0",
)


class Patient(BaseModel):
    """A cleaned model-input record without target or patient identifiers."""

    record: dict[str, Any]


def check(column: str, value: Any) -> tuple[Any, str | None]:
    """Return the tidied value, and what is wrong with it (None if it is fine)."""
    if value is None and column in CAT_FILL_COLS:
        return "Unknown", None
    if column in DIAGNOSES:
        value = str(value)
        return value, None if ICD9.fullmatch(value) else "must be an ICD-9 code, such as '250.00'"
    if column in ID_COLS:
        value = str(value)
        if value in map(str, EXCLUDE_DISCHARGE) and column == "discharge_disposition_id":
            return value, "the model does not cover patients who died or went to hospice"
    if column in OPEN_LISTS:
        return value, None if isinstance(value, str) else "must be text"
    if column in META["categories"]:
        allowed = META["categories"][column]
        return value, None if value in allowed else f"must be one of {allowed}"
    whole = isinstance(value, int) and not isinstance(value, bool) and value >= 0
    return value, None if whole else "must be a whole number, 0 or more"


def top_factors(features: pd.DataFrame, limit: int = 5) -> list[dict[str, str]]:
    """The inputs that moved this score the most (LightGBM's SHAP values)."""
    prep, model = MODEL.named_steps["prep"], MODEL.named_steps["clf"]
    effects = model.booster_.predict(prep.transform(features), pred_contrib=True)
    effects = effects.toarray()[0] if hasattr(effects, "toarray") else effects[0]

    # Add up the pieces of each one-hot column, so each input is listed once.
    totals = {}
    for name, effect in zip(feature_sources(MODEL), effects):
        totals[name] = totals.get(name, 0.0) + float(effect)
    ranked = sorted(totals.items(), key=lambda item: -abs(item[1]))[:limit]
    return [{"input": name, "effect": "raises" if effect > 0 else "lowers"}
            for name, effect in ranked]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient) -> dict[str, Any]:
    missing = [c for c in META["input_columns"] if c not in patient.record]
    if missing:
        raise HTTPException(status_code=422, detail={"missing_fields": missing})

    checked = {c: check(c, patient.record[c]) for c in META["input_columns"]}
    problems = {c: problem for c, (_, problem) in checked.items() if problem}
    if problems:
        raise HTTPException(status_code=422, detail={"invalid_fields": problems})

    frame = pd.DataFrame([{c: value for c, (value, _) in checked.items()}])
    features = add_features(frame)[META["model_columns"]]
    score = float(MODEL.predict_proba(features)[0, 1])
    return {
        "risk_score": round(score, 4),
        "readmission_probability": round(float(calibrate(score, META["calibration"])), 4),
        "average_probability": META["base_rate"],
        "flagged": score >= META["threshold"],
        "threshold": round(META["threshold"], 4),
        "top_factors": top_factors(features),
        "note": "Educational model, not validated for patient care. Not medical advice.",
    }
