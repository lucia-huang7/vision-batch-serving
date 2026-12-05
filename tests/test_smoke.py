"""Smoke tests for the prediction API and the stratified split."""

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.data import split_indices
from src.serve import app


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setenv("PLACEHOLDER_PRETRAINED", "0")
    monkeypatch.setenv("MODEL_PATH", "missing.pt")
    monkeypatch.setenv("DRIFT_REFERENCE", "missing_drift_reference.json")
    with TestClient(app) as test_client:
        yield test_client


def jpeg_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (320, 240), color=(180, 90, 40)).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_predict_returns_top3(client):
    response = client.post("/predict", files={"file": ("food.jpg", jpeg_bytes(), "image/jpeg")})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 3
    assert all({"label", "score"} == set(item) for item in body["predictions"])
    assert body["model_version"] == "placeholder"
    assert body["latency_ms"] > 0


def test_predict_rejects_invalid_image(client):
    response = client.post("/predict", files={"file": ("bad.jpg", b"not an image", "image/jpeg")})
    assert response.status_code == 400


def test_health_and_metrics(client):
    assert client.get("/health").json()["status"] == "ok"
    client.post("/predict", files={"file": ("food.jpg", jpeg_bytes(), "image/jpeg")})
    text = client.get("/metrics").text
    assert "inference_requests_total" in text
    assert "inference_request_latency_seconds" in text
    assert "inference_queue_depth" in text
    assert "image_quality_images_total" in text
    assert "image_brightness_count" in text
    assert "image_sharpness_count" in text
    assert "prediction_confidence_count" in text


def test_split_is_stratified_and_disjoint():
    labels = [label for label in range(101) for _ in range(750)]
    train_indices, val_indices = split_indices(labels)
    assert len(train_indices) == 68175
    assert len(val_indices) == 7575
    assert not set(train_indices) & set(val_indices)
    assert split_indices(labels) == (train_indices, val_indices)
