import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import META, app

SAMPLE = Path(__file__).resolve().parents[1] / "sample_request.json"
client = TestClient(app)


def predict(**changes):
    record = json.loads(SAMPLE.read_text())["record"]
    return client.post("/predict", json={"record": {**record, **changes}})


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_with_synthetic_sample():
    response = predict()
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["readmission_probability"] < body["risk_score"] <= 1
    assert body["flagged"] == (body["risk_score"] >= META["threshold"])
    assert len(body["top_factors"]) == 5


def test_more_prior_inpatient_visits_raise_the_risk():
    few, many = predict(number_inpatient=0).json(), predict(number_inpatient=5).json()
    assert many["readmission_probability"] > few["readmission_probability"]
    assert "raises" in [f["effect"] for f in many["top_factors"]]


def test_predict_rejects_missing_fields():
    response = client.post("/predict", json={"record": {"gender": "Female"}})
    assert response.status_code == 422
    assert "age" in response.json()["detail"]["missing_fields"]


@pytest.mark.parametrize(("field", "value"), [
    ("age", "75"),
    ("gender", "banana"),
    ("insulin", None),
    ("diag_1", "abc"),
    ("diag_1", ""),
    ("number_inpatient", "two"),
    ("number_inpatient", -5),
    ("number_inpatient", True),
    ("time_in_hospital", None),
    ("medical_specialty", 7),
    ("discharge_disposition_id", 11),
])
def test_predict_explains_bad_values(field, value):
    response = predict(**{field: value})
    assert response.status_code == 422
    assert list(response.json()["detail"]["invalid_fields"]) == [field]


@pytest.mark.parametrize(("field", "value"), [
    ("race", None),
    ("diag_1", 250),
    ("diag_2", "V45"),
    ("medical_specialty", "A specialty the model never saw"),
])
def test_predict_accepts_reasonable_variations(field, value):
    assert predict(**{field: value}).status_code == 200
