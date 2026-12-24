"""Does the model need race? Compare both versions with patient-grouped CV.

Run: python -m src.without_race (training patients only, about a minute)
"""

from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from src.modeling import build_pipeline, load_split


def main():
    (X, y, groups), _ = load_split()
    for name, data in [("with race", X), ("without race", X.drop(columns="race"))]:
        score = cross_val_predict(build_pipeline(data), data, y, groups=groups,
                                  cv=GroupKFold(n_splits=5), method="predict_proba")[:, 1]
        print(f"{name:13} ROC-AUC {roc_auc_score(y, score):.3f}"
              f"  PR-AUC {average_precision_score(y, score):.3f}")


if __name__ == "__main__":
    main()
