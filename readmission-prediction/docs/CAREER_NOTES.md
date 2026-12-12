# Resume and interview notes

## Resume bullets

- Built a 30-day hospital readmission ranking model on 99,340 cleaned encounters; prevented patient leakage with grouped train/test splitting and five-fold GroupKFold validation.
- Compared logistic regression, random forest, and LightGBM; the fixed LightGBM model reached test ROC-AUC 0.681 and PR-AUC 0.249 against a 0.114 positive-class rate.
- Added interpretable feature engineering and a FastAPI inference service; used out-of-fold predictions for a cost-assumption-based threshold and examined calibration, SHAP, and subgroup metrics.

## Interview questions

**Why split by patient?** Patients can have multiple encounters. A row-level random split could put the same patient in training and test and inflate scores.

**Why PR-AUC rather than accuracy?** Only about 11% of rows are positive. An always-negative classifier would have high accuracy while missing every readmission.

**Why did tuning add little?** The selected LightGBM parameters produced an OOF PR-AUC around 0.230, close to the baseline LightGBM result of 0.228. The available features limit performance more than the search space.

**How was the threshold chosen?** It minimizes a stated 5:1 false-negative-to-false-positive cost on training out-of-fold predictions. The ratio is an assumption, not a clinical recommendation.

**Are the scores probabilities?** No. The calibration curve shows the class-weighted model tends to overstate observed rates. The scores are useful for ranking, but are not calibrated probabilities.

**What are the risks?** The data is old, subgroup estimates can be noisy, and the model has not been externally or clinically validated. It is an educational project only.
