"""
test_api.py
-----------
Unit and integration tests for the Absenteeism Predictor API.

Run with:
    pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Shared sample payload
# ---------------------------------------------------------------------------
VALID_RECORD = {
    "Reason for Absence": 15,
    "Date": "07/07/2015",
    "Transportation Expense": 289,
    "Distance to Work": 36,
    "Age": 33,
    "Daily Work Load Average": 239.554,
    "Body Mass Index": 30.0,
    "Education": 1,
    "Children": 2,
    "Pets": 1,
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_model():
    """Mock AbsenteeismModel that always predicts High Risk."""
    model = MagicMock()
    model.predict_single.return_value = {
        "probability": 0.83,
        "prediction":  1,
        "risk_label":  "High Risk",
    }
    return model


@pytest.fixture
def client(mock_model):
    """Test client with the model monkey-patched (no file I/O needed)."""
    with patch("src.api.main.get_model", return_value=mock_model), \
         patch("src.models.absenteeism_model.get_model", return_value=mock_model):
        from src.api.main import app
        yield TestClient(app)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert "version" in body


# ---------------------------------------------------------------------------
# Single prediction
# ---------------------------------------------------------------------------

class TestPredictSingle:
    def test_valid_record_returns_200(self, client):
        response = client.post("/predict", json=VALID_RECORD)
        assert response.status_code == 200
        body = response.json()
        assert body["prediction"] in (0, 1)
        assert 0.0 <= body["probability"] <= 1.0
        assert body["risk_label"] in ("High Risk", "Low Risk")

    def test_missing_field_returns_422(self, client):
        incomplete = {k: v for k, v in VALID_RECORD.items() if k != "Age"}
        response = client.post("/predict", json=incomplete)
        assert response.status_code == 422

    def test_invalid_reason_code_rejected(self, client):
        bad = {**VALID_RECORD, "Reason for Absence": 99}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_invalid_age_rejected(self, client):
        bad = {**VALID_RECORD, "Age": 150}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422

    def test_invalid_education_rejected(self, client):
        bad = {**VALID_RECORD, "Education": 5}
        response = client.post("/predict", json=bad)
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------------------------

class TestPredictBatch:
    def test_batch_returns_correct_structure(self, client, mock_model):
        mock_model.predict_single.side_effect = [
            {"probability": 0.83, "prediction": 1, "risk_label": "High Risk"},
            {"probability": 0.21, "prediction": 0, "risk_label": "Low Risk"},
        ]
        response = client.post("/predict/batch", json={"records": [VALID_RECORD, VALID_RECORD]})
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert body["high_risk_count"] + body["low_risk_count"] == body["total"]
        assert len(body["results"]) == 2

    def test_empty_batch_rejected(self, client):
        response = client.post("/predict/batch", json={"records": []})
        assert response.status_code == 422

    def test_batch_over_limit_rejected(self, client):
        response = client.post("/predict/batch", json={"records": [VALID_RECORD] * 201})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Preprocessing unit tests
# ---------------------------------------------------------------------------

class TestPreprocess:
    def test_encode_education_high_school(self):
        import pandas as pd
        from src.data.preprocess import encode_education
        df = pd.DataFrame({"Education": [1, 2, 3, 4]})
        result = encode_education(df)
        assert list(result["Education"]) == [0, 1, 1, 1]

    def test_drop_id_removes_column(self):
        import pandas as pd
        from src.data.preprocess import drop_id
        df = pd.DataFrame({"ID": [1, 2], "Age": [30, 40]})
        result = drop_id(df)
        assert "ID" not in result.columns
        assert "Age" in result.columns
