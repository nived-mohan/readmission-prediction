import pandas as pd

from src.cleaning import clean


def make_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "encounter_id": [1, 2, 3, 4],
            "patient_nbr": [10, 11, 12, 13],
            "weight": [None] * 4,
            "gender": ["Male", "Female", "Unknown/Invalid", "Male"],
            "discharge_disposition_id": [1, 11, 1, 1],
            "readmitted": ["<30", "NO", ">30", "NO"],
            "race": [None, "Asian", "Asian", "Asian"],
            "payer_code": ["MC"] * 4,
            "medical_specialty": [None, "Clinic", "Clinic", "Clinic"],
            "diag_1": ["250"] * 4,
            "diag_2": ["401"] * 4,
            "diag_3": [None, "401", "401", "401"],
            "number_inpatient": [0, 1, 2, 3],
        }
    )


def test_removes_expired_and_invalid_gender_rows() -> None:
    assert len(clean(make_df())) == 2


def test_target_and_identifier_handling() -> None:
    out = clean(make_df())
    assert out["target"].tolist() == [1, 0]
    assert "weight" not in out
    assert "readmitted" not in out
    assert "encounter_id" not in out
    assert "patient_nbr" in out


def test_clean_output_has_no_missing_values() -> None:
    assert clean(make_df()).isna().sum().sum() == 0
