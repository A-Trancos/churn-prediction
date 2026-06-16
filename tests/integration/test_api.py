"""Integration tests for the churn prediction API.

Assumes the API is already running (started externally, e.g. via docker compose).
Set API_URL env var to override the default http://localhost:8000.
"""

import requests

# ── Shared fixtures ────────────────────────────────────────────────────────────

# High-churn-risk profile: new customer, fiber optic, month-to-month, no add-ons
HIGH_RISK = {
    "SeniorCitizen": 0,
    "tenure": 1,
    "MonthlyCharges": 80.0,
    "TotalCharges": 80.0,
    "gender": "Male",
    "Partner": "No",
    "Dependents": "No",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}

# Low-churn-risk profile: long-tenure, 2-year contract, DSL, protected services
LOW_RISK = {
    "SeniorCitizen": 0,
    "tenure": 60,
    "MonthlyCharges": 55.0,
    "TotalCharges": 3300.0,
    "gender": "Female",
    "Partner": "Yes",
    "Dependents": "Yes",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
}


# ── Tests ──────────────────────────────────────────────────────────────────────


def test_health_returns_ok(base_url: str) -> None:
    r = requests.get(f"{base_url}/health", timeout=5)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_returns_valid_response(base_url: str) -> None:
    r = requests.post(f"{base_url}/predict", json=HIGH_RISK, timeout=5)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert isinstance(body["churn_prediction"], bool)
    assert body["model_name"] == "churn-gbm"
    assert isinstance(body["model_version"], str)


def test_predict_high_risk_profile(base_url: str) -> None:
    """New customer on fiber optic + month-to-month = high churn per EDA."""
    r = requests.post(f"{base_url}/predict", json=HIGH_RISK, timeout=5)
    assert r.status_code == 200
    assert r.json()["churn_prediction"] is True


def test_predict_low_risk_profile(base_url: str) -> None:
    """60-month tenure + 2-year contract + DSL + all protections = low churn per EDA."""
    r = requests.post(f"{base_url}/predict", json=LOW_RISK, timeout=5)
    assert r.status_code == 200
    assert r.json()["churn_prediction"] is False


def test_predict_invalid_input(base_url: str) -> None:
    """Pydantic rejects an invalid Literal value before the model is called."""
    bad_payload = {**HIGH_RISK, "Contract": "Invalid"}
    r = requests.post(f"{base_url}/predict", json=bad_payload, timeout=5)
    assert r.status_code == 422


def test_model_info_returns_metrics(base_url: str) -> None:
    r = requests.get(f"{base_url}/model-info", timeout=5)
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] is not None
    assert "test_roc_auc" in body["metrics"]
