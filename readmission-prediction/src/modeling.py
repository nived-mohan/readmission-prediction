"""Shared pieces for training, evaluation, the API, and the browser demo."""

import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cleaning import clean, load_raw
from src.features import add_features

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "data" / "raw" / "diabetic_data.csv"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

# These columns hold ID codes, so they are categories rather than quantities.
ID_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]


def load_split():
    """Return X, y, and patient groups for the train and locked test sets."""
    data = add_features(clean(load_raw(RAW_CSV)))
    data[ID_COLS] = data[ID_COLS].astype(str)
    X = data.drop(columns=["target", "patient_nbr"])
    y, groups = data["target"].astype(int), data["patient_nbr"]

    # Split by patient, so nobody appears in both sets.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(X, y, groups))
    return tuple((X.iloc[i], y.iloc[i], groups.iloc[i]) for i in (train, test))


def build_pipeline(X):
    """Preprocessing plus LightGBM, with the parameters Optuna saved."""
    params = json.loads((MODELS / "best_params.json").read_text())
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), categorical),
        ("num", StandardScaler(), numeric),
    ])
    model = LGBMClassifier(
        **params, subsample_freq=1, class_weight="balanced",
        random_state=42, n_jobs=2, verbose=-1,
    )
    return Pipeline([("prep", prep), ("clf", model)])


def logit(score):
    score = np.clip(score, 1e-6, 1 - 1e-6)
    return np.log(score / (1 - score))


def calibrate(score, calibration):
    """Turn a raw model score into a probability (Platt scaling)."""
    z = calibration["slope"] * logit(score) + calibration["intercept"]
    return 1 / (1 + np.exp(-z))


def feature_sources(model):
    """For every column the trees see, the name of the input it came from.

    One-hot encoding turns one input into several columns, and puts rare
    categories together in one extra column at the end.
    """
    prep = model.named_steps["prep"]
    (_, _, categorical), (_, _, numeric) = prep.transformers_[:2]
    encoder = prep.named_transformers_["cat"]
    sources = []
    for name, values, rare in zip(categorical, encoder.categories_, encoder.infrequent_categories_):
        size = len(values) if rare is None else len(values) - len(rare) + 1
        sources += [name] * size
    return sources + list(numeric)
