import numpy as np
from fastapi.testclient import TestClient

from drift_monitor.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_analyze_ok():
    rng = np.random.default_rng(7)
    data = rng.normal(loc=0.0, scale=1.0, size=200).tolist()

    response = client.post(
        "/analyze",
        json={"features": {"age": {"reference": data, "current": data}}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["overall_status"] == "OK"
    assert body["features"]["age"]["status"] == "OK"


def test_analyze_detects_drift():
    rng = np.random.default_rng(7)
    ref = rng.normal(loc=0.0, scale=1.0, size=300).tolist()
    cur = rng.normal(loc=2.0, scale=1.0, size=300).tolist()

    response = client.post(
        "/analyze",
        json={"features": {"income": {"reference": ref, "current": cur}}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["overall_status"] == "DRIFT"
    assert body["features"]["income"]["psi"] > 0.25


def test_analyze_rejects_invalid_thresholds():
    response = client.post(
        "/analyze",
        json={
            "features": {"x": {"reference": [1.0, 2.0], "current": [1.0, 2.0]}},
            "psi_warning": 0.3,
            "psi_drift": 0.2,
        },
    )
    assert response.status_code == 422


def test_analyze_rejects_short_sample():
    response = client.post(
        "/analyze",
        json={"features": {"x": {"reference": [1.0], "current": [1.0, 2.0]}}},
    )
    assert response.status_code == 422
