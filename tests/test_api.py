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


def test_detect_image_privacy_and_cleanup(client, tmp_path, monkeypatch):
    import time
    import app as app_mod

    sample = Path("data/sample_car.jpg")
    if not sample.exists():
        pytest.skip("data/sample_car.jpg missing")

    # save_history=false should NOT log a new DB row
    before = len(client.get("/api/detections").json()["items"])
    with sample.open("rb") as f:
        r = client.post(
            "/api/detect/image",
            files={"file": ("private_car.jpg", f, "image/jpeg")},
            data={"save_history": "false"},
        )
    assert r.status_code == 200
    body = r.json()
    assert "used_tiling" in body
    assert "hint" in body
    after = len(client.get("/api/detections").json()["items"])
    assert after == before

    # cleanup_old_media should remove stale files and respect max_files cap
    fake_media = tmp_path / "web_media"
    fake_crops = fake_media / "crops"
    fake_crops.mkdir(parents=True)
    old_f = fake_media / "old.jpg"
    new_f = fake_crops / "new.jpg"
    old_f.write_bytes(b"old")
    new_f.write_bytes(b"new")
    stale_time = time.time() - 7200
    import os
    os.utime(old_f, (stale_time, stale_time))

    monkeypatch.setattr(app_mod, "MEDIA_DIR", fake_media)
    monkeypatch.setattr(app_mod, "CROPS_DIR", fake_crops)
    removed = app_mod.cleanup_old_media(ttl_seconds=3600, max_files=10)
    assert removed == 1
    assert not old_f.exists()
    assert new_f.exists()
