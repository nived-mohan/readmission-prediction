"""Train, calibrate, and test the model with one command: python -m src.train

Every choice (threshold, calibration) uses out-of-fold training predictions.
The locked test set is only used for the final report.
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GroupKFold, cross_val_predict

from src.cleaning import clean, load_raw
from src.modeling import DOCS, MODELS, RAW_CSV, build_pipeline, calibrate, load_split, logit

COST_FN, COST_FP = 5, 1  # an assumption: a missed readmission costs 5 false alarms


def pick_threshold(y, score):
    thresholds = np.linspace(0.05, 0.95, 91)
    costs = [
        COST_FN * ((score < t) & (y == 1)).sum() + COST_FP * ((score >= t) & (y == 0)).sum()
        for t in thresholds
    ]
    return float(thresholds[int(np.argmin(costs))])


def calibration_error(y, probability, bins=10):
    """Average gap between predicted and observed rates, over equal-sized bins."""
    parts = np.array_split(np.argsort(probability, kind="stable"), bins)
    return sum(len(p) * abs(y[p].mean() - probability[p].mean()) for p in parts) / len(y)


def patient_intervals(y, score, groups, rounds=1000, seed=42):
    """95% intervals from resampling whole patients, since their visits are related."""
    rng = np.random.default_rng(seed)
    _, patient = np.unique(groups, return_inverse=True)
    rows = np.split(np.argsort(patient, kind="stable"), np.cumsum(np.bincount(patient))[:-1])
    results = []
    for _ in range(rounds):
        i = np.concatenate([rows[p] for p in rng.integers(len(rows), size=len(rows))])
        results.append((roc_auc_score(y[i], score[i]), average_precision_score(y[i], score[i])))
    low, high = np.percentile(results, [2.5, 97.5], axis=0)
    return {name: [round(float(low[k]), 3), round(float(high[k]), 3)]
            for k, name in enumerate(["roc_auc", "pr_auc"])}


def plot_calibration(y, raw, calibrated):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, 0.8], [0, 0.8], "--", color="#888888", label="Perfect")
    for score, label, color in [(raw, "Before", "#B8BFC7"), (calibrated, "After", "#0B6E99")]:
        observed, predicted = calibration_curve(y, score, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", color=color, label=label)
    ax.set(xlabel="Predicted chance of readmission", ylabel="Observed readmission rate",
           title="Calibration on the held-out test set")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(DOCS / "calibration_test.png", dpi=160)


def main():
    (X, y, groups), (X_test, y_test, test_groups) = load_split()
    y, y_test = y.to_numpy(), y_test.to_numpy()
    print(f"Train: {len(X):,} encounters. Test: {len(X_test):,}.")

    # 1. Make every choice on out-of-fold training predictions.
    oof = cross_val_predict(build_pipeline(X), X, y, groups=groups,
                            cv=GroupKFold(n_splits=5), method="predict_proba")[:, 1]
    threshold = pick_threshold(y, oof)
    platt = LogisticRegression(C=1e6).fit(logit(oof)[:, None], y)
    calibration = {"slope": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0])}

    # 2. Fit on all the training data.
    model = build_pipeline(X).fit(X, y)
    joblib.dump(model, MODELS / "lgbm_pipeline.joblib")

    # 3. Report once on the locked test set.
    raw = model.predict_proba(X_test)[:, 1]
    calibrated, flagged = calibrate(raw, calibration), raw >= threshold
    metrics = {
        "test_roc_auc": roc_auc_score(y_test, raw),
        "test_pr_auc": average_precision_score(y_test, raw),
        "test_base_rate": y_test.mean(),
        "threshold": threshold,
        "test_precision": precision_score(y_test, flagged),
        "test_recall": recall_score(y_test, flagged),
        "test_flagged_rate": flagged.mean(),
        "calibration_error_before": calibration_error(y_test, raw),
        "calibration_error_after": calibration_error(y_test, calibrated),
        "brier_before": brier_score_loss(y_test, raw),
        "brier_after": brier_score_loss(y_test, calibrated),
        "brier_always_base_rate": y_test.mean() * (1 - y_test.mean()),
    }
    metrics = {name: round(float(value), 4) for name, value in metrics.items()}
    metrics["test_95_intervals"] = patient_intervals(y_test, raw, test_groups.to_numpy())
    (DOCS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot_calibration(y_test, raw, calibrated)

    # 4. Save what the API needs to check its input and explain its output.
    encoder = model.named_steps["prep"].named_transformers_["cat"]
    columns = model.named_steps["prep"].transformers_[0][2]
    inputs = [c for c in clean(load_raw(RAW_CSV)).columns if c not in ("target", "patient_nbr")]
    meta = {
        "threshold": threshold,
        "calibration": calibration,
        "base_rate": round(float(y.mean()), 4),
        "input_columns": inputs,
        "model_columns": X.columns.tolist(),
        "categories": {c: v.tolist() for c, v in zip(columns, encoder.categories_) if c in inputs},
    }
    (MODELS / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
