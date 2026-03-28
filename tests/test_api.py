import pytest
from fastapi.testclient import TestClient
from api.main import app
from src.utils.config import CONFIG

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_type": CONFIG['model']['type']}

def test_predict_invalid_sequence():
    response = client.post("/predict", json={"sequence": "ATXGC"})
    assert response.status_code == 422
    assert "invalid characters" in response.text.lower()
