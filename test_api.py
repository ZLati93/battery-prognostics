import pytest
import numpy as np
from fastapi.testclient import TestClient
from unittest.mock import MagicMock
from main import app, soh_model, rul_model, StatusResponse, PredictionResponse, PredictionRequest
from pydantic import BaseModel
from typing import List, Optional

class BatteryData(BaseModel):
    cycle: float
    soh: Optional[float] = None
    voltage: float
    temperature: float
    capacity: float

# Sample valid data
VALID_FEATURES = [
    BatteryData(cycle=1.0, voltage=3.7, temperature=25.0, capacity=2.0),
    BatteryData(cycle=10.0, voltage=3.6, temperature=26.0, capacity=1.95),
]

EMPTY_FEATURES = []

INVALID_FEATURES = [BatteryData(cycle=1.0, voltage=1.0, temperature=25.0, capacity=2.0)]  # Low voltage may trigger outlier

@pytest.fixture
def mock_soh_model():
    mock = MagicMock()
    mock.predict.return_value = np.array([0.95, 0.92])
    return mock

@pytest.fixture
def mock_rul_model():
    mock = MagicMock()
    mock.predict.return_value = np.array([150.0, 140.0])
    return mock

@pytest.fixture
def client(mock_soh_model, mock_rul_model):
    # Start with lifespan off to control globals
    test_client = TestClient(app, lifespan="off")
    # Set mocks for happy paths
    app.state.soh_model = mock_soh_model  # Note: globals are module-level, but lifespan sets them
    app.state.rul_model = mock_rul_model
    yield test_client
    test_client.close()

@pytest.fixture
def error_client():
    test_client = TestClient(app, lifespan="off")
    # No models set for 500 tests
    yield test_client
    test_client.close()

def test_status_endpoint(client):
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert data["soh_loaded"] is True  # Since mocked
    assert data["rul_loaded"] is True
    assert "uptime" in data
    assert data["version"] == "1.0.0"

def test_predict_soh_valid(client):
    request_data = {"features": [f.dict() for f in VALID_FEATURES]}
    response = client.post("/predict/soh", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert len(data["predictions"]) == 2
    assert abs(data["mean"] - 0.935) < 0.1  # Approx from mock
    assert data["std"] > 0

def test_predict_rul_valid(client):
    request_data = {"features": [f.dict() for f in VALID_FEATURES]}
    response = client.post("/predict/rul", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert len(data["predictions"]) == 2
    assert data["mean"] == 145.0  # Exact from mock
    assert data["std"] == 7.07  # Approx sqrt(50)

def test_predict_soh_empty(client):
    request_data = {"features": []}
    response = client.post("/predict/soh", json=request_data)
    assert response.status_code == 422  # ValueError: Empty input data
    assert "Validation error" in response.json()["detail"]

def test_predict_soh_no_model(error_client):
    request_data = {"features": [VALID_FEATURES[0].dict()]}
    response = error_client.post("/predict/soh", json=request_data)
    assert response.status_code == 500
    assert "SOH model not loaded" in response.json()["detail"]

def test_predict_rul_no_model(error_client):
    request_data = {"features": [VALID_FEATURES[0].dict()]}
    response = error_client.post("/predict/rul", json=request_data)
    assert response.status_code == 500
    assert "RUL model not loaded" in response.json()["detail"]

def test_predict_soh_invalid_data(client):
    request_data = {"features": [f.dict() for f in INVALID_FEATURES]}
    response = client.post("/predict/soh", json=request_data)
    # May be 422 if outlier detected, or 200 if not (depending on threshold)
    # Test for success or specific error, but pipeline may handle
    assert response.status_code in (200, 422)
    if response.status_code == 422:
        assert "Validation error" in response.json()["detail"]

def test_predict_batch_multiple(client):
    batch_features = VALID_FEATURES * 2  # 4 items
    request_data = {"features": [f.dict() for f in batch_features]}
    response = client.post("/predict/soh", json=request_data)
    assert response.status_code == 200
    data = response.json()
    assert len(data["predictions"]) == 4
