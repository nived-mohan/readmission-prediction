import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import add_features, icd9_group
from src.modeling import calibrate

SAMPLE = Path(__file__).resolve().parents[1] / "sample_request.json"


@pytest.mark.parametrize(("code", "group"), [
    ("250.83", "Diabetes"), ("428", "Circulatory"), ("785", "Circulatory"),
    ("486", "Respiratory"), ("577", "Digestive"), ("599", "Genitourinary"),
    ("197", "Neoplasms"), ("715", "Musculoskeletal"), ("996", "Injury"),
    ("V57", "Other"), ("E888", "Other"), ("276", "Other"), ("Unknown", "Unknown"),
])
def test_icd9_groups(code, group):
    assert icd9_group(code) == group


def test_engineered_features():
    record = json.loads(SAMPLE.read_text())["record"]
    record.update(age="[50-60)", number_outpatient=1, number_emergency=2, number_inpatient=3,
                  insulin="Up", metformin="Steady", A1Cresult=">8")
    row = add_features(pd.DataFrame([record])).iloc[0]
    assert row["age_num"] == 55
    assert row["total_prior_visits"] == 6
    assert (row["n_meds_changed"], row["n_meds_taken"]) == (1, 2)
    assert (row["a1c_tested"], row["glu_tested"]) == (1, 0)
    assert "diag_1" not in row


def test_calibration_keeps_the_ranking():
    scores = np.linspace(0.01, 0.99, 50)
    probabilities = calibrate(scores, {"slope": 1.0, "intercept": -1.9})
    assert (np.diff(probabilities) > 0).all()
    assert (probabilities < scores).all()
