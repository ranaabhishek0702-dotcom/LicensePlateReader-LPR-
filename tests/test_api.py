"""API contract tests for FastAPI backend (app.py)."""

from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "detector_backend" in body
    assert "ocr_backend" in body


def test_metrics(client):
    r = client.get("/api/metrics")
    assert r.status_code == 200
    body = r.json()
    assert "detector_comparison" in body
    assert "ultralytics_test" in body
    assert body["ultralytics_test"]["map50"] > 0.9


def test_detect_image_and_history_export(client):
    sample = Path("data/sample_car.jpg")
    if not sample.exists():
        pytest.skip("data/sample_car.jpg missing")

    with sample.open("rb") as f:
        r = client.post(
            "/api/detect/image",
            files={"file": ("sample_car.jpg", f, "image/jpeg")},
            data={"require_valid": "false"},
        )
    assert r.status_code == 200
    body = r.json()
    assert len(body["detections"]) == 1
    assert body["detections"][0]["text"] == "DL01AB1234"
    assert body["detections"][0]["is_valid"] is True
    assert body["metrics"]["total_ms"] > 0

    # History endpoint includes the newly detected plate
    h = client.get("/api/detections?q=DL01AB1234&valid_only=true")
    assert h.status_code == 200
    assert any(item["plate_text"] == "DL01AB1234" for item in h.json()["items"])

    # CSV export returns valid text/csv
    c = client.get("/api/detections/export.csv")
    assert c.status_code == 200
    assert "PlateText" in c.text
    assert "DL01AB1234" in c.text
