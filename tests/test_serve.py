"""Smoke tests for the FastAPI serve layer.

These tests do NOT require ultralytics or GPU weights — they exercise the
HTTP surface and the ``ready`` gate path.
"""

from fastapi.testclient import TestClient

from anima_whippet import serve


def test_health_returns_ok():
    client = TestClient(serve.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "backend" in body
    assert "version" in body


def test_ready_returns_503_when_no_model():
    serve.state.model = None
    client = TestClient(serve.app)
    resp = client.get("/ready")
    assert resp.status_code == 503


def test_info_exposes_paper_metadata():
    client = TestClient(serve.app)
    resp = client.get("/info")
    assert resp.status_code == 200
    body = resp.json()
    assert body["paper"]["arxiv"] == "2501.05885"
    assert body["paper"]["date"] == "2025-01-10"
    assert body["paper"]["recipe"]["loss"] == "WIoUv3"


def test_predict_rejects_bad_conf():
    client = TestClient(serve.app)
    resp = client.post(
        "/predict",
        params={"conf": 2.0},
        files={"file": ("x.jpg", b"not-a-real-image", "image/jpeg")},
    )
    assert resp.status_code == 400
