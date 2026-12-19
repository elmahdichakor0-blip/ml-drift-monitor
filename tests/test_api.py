import httpx
import numpy as np
import pytest

from drift_monitor.api import app


@pytest.mark.anyio
async def test_health_endpoint():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.anyio
async def test_analyze_ok():
    rng = np.random.default_rng(7)
    data = rng.normal(loc=0.0, scale=1.0, size=200).tolist()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/analyze",
            json={"features": {"age": {"reference": data, "current": data}}},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["overall_status"] == "OK"
    assert body["features"]["age"]["status"] == "OK"


@pytest.mark.anyio
async def test_analyze_detects_drift():
    rng = np.random.default_rng(7)
    ref = rng.normal(loc=0.0, scale=1.0, size=300).tolist()
    cur = rng.normal(loc=2.0, scale=1.0, size=300).tolist()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/analyze",
            json={"features": {"income": {"reference": ref, "current": cur}}},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["overall_status"] == "DRIFT"
    assert body["features"]["income"]["psi"] > 0.25


@pytest.mark.anyio
async def test_analyze_rejects_invalid_thresholds():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/analyze",
            json={
                "features": {"x": {"reference": [1.0, 2.0], "current": [1.0, 2.0]}},
                "psi_warning": 0.3,
                "psi_drift": 0.2,
            },
        )
    assert response.status_code == 422


@pytest.mark.anyio
async def test_analyze_rejects_short_sample():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/analyze",
            json={"features": {"x": {"reference": [1.0], "current": [1.0, 2.0]}}},
        )
    assert response.status_code == 422
