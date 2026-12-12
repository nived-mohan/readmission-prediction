import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "models" / "lgbm_pipeline.joblib").exists():
    pytest.skip("Train the model locally before running API tests", allow_module_level=True)

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_with_synthetic_sample() -> None:
    payload = json.loads((ROOT / "sample_request.json").read_text())
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["risk_score"] <= 1
    assert isinstance(body["flagged"], bool)
    assert body["threshold"] == round(body["threshold"], 4)


def test_predict_rejects_missing_fields() -> None:
    response = client.post("/predict", json={"record": {"gender": "Female"}})
    assert response.status_code == 422
    assert "missing_fields" in response.json()["detail"]
