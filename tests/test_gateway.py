from fastapi.testclient import TestClient

from gateway.main import app

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_predict_valid_payload() -> None:
    response = client.post("/v1/predict", json={"query": "Reset my account password"})
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["intent"], str)
    assert isinstance(data["confidence"], float)
    assert data["route"] in {
        "exact_cache",
        "onnx_fast_path",
        "semantic_cache",
        "llm_escalation",
    }


def test_predict_rejects_empty_query() -> None:
    response = client.post("/v1/predict", json={"query": ""})
    assert response.status_code == 422
