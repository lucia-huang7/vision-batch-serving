"""Tests for batch assembly, wait timeout, queue overflow and batched prediction parity."""

import asyncio
import io
import threading
import time

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from prometheus_client import REGISTRY

from src.batcher import BatchConfig, DynamicBatcher, QueueFullError
from src.model import build_model


def run(coroutine):
    return asyncio.run(coroutine)


class Recorder:
    def __init__(self, delay=0.0):
        self.sizes = []
        self.delay = delay

    def __call__(self, tensors):
        self.sizes.append(len(tensors))
        time.sleep(self.delay)
        return [float(tensor.sum()) for tensor in tensors]


async def submit_all(batcher, values):
    return await asyncio.gather(*(batcher.submit(torch.full((2,), float(v))) for v in values))


def test_from_env_reads_overrides(monkeypatch):
    monkeypatch.setenv("MAX_BATCH_SIZE", "4")
    monkeypatch.setenv("MAX_WAIT_MS", "20")
    monkeypatch.setenv("QUEUE_CAPACITY", "16")
    assert BatchConfig.from_env() == BatchConfig(4, 20.0, 16)


def test_batches_fill_to_max_size():
    async def scenario():
        recorder = Recorder()
        batcher = DynamicBatcher(recorder, BatchConfig(4, 200.0, 64))
        await batcher.start()
        results = await submit_all(batcher, range(8))
        await batcher.stop()
        return recorder.sizes, results

    sizes, results = run(scenario())
    assert sizes == [4, 4]
    assert results == [2.0 * v for v in range(8)]


def test_wait_window_flushes_partial_batch():
    async def scenario():
        recorder = Recorder()
        batcher = DynamicBatcher(recorder, BatchConfig(8, 30.0, 64))
        await batcher.start()
        start = time.perf_counter()
        await submit_all(batcher, range(3))
        elapsed = time.perf_counter() - start
        await batcher.stop()
        return recorder.sizes, elapsed

    sizes, elapsed = run(scenario())
    assert sizes == [3]
    assert 0.025 <= elapsed < 0.5


def test_batch_size_one_skips_wait():
    async def scenario():
        recorder = Recorder()
        batcher = DynamicBatcher(recorder, BatchConfig(1, 1000.0, 64))
        await batcher.start()
        start = time.perf_counter()
        await submit_all(batcher, range(3))
        elapsed = time.perf_counter() - start
        await batcher.stop()
        return recorder.sizes, elapsed

    sizes, elapsed = run(scenario())
    assert sizes == [1, 1, 1]
    assert elapsed < 0.5


def test_queue_overflow_rejects_and_counts():
    release = threading.Event()

    def blocking(tensors):
        release.wait(5)
        return [0.0] * len(tensors)

    async def scenario():
        batcher = DynamicBatcher(blocking, BatchConfig(1, 0.0, 2))
        await batcher.start()
        before = REGISTRY.get_sample_value("inference_rejected_total") or 0.0
        pending = [asyncio.create_task(batcher.submit(torch.zeros(2)))]
        await asyncio.sleep(0.05)
        pending += [asyncio.create_task(batcher.submit(torch.zeros(2))) for _ in range(2)]
        await asyncio.sleep(0.01)
        with pytest.raises(QueueFullError):
            await batcher.submit(torch.zeros(2))
        after = REGISTRY.get_sample_value("inference_rejected_total")
        release.set()
        await asyncio.gather(*pending)
        await batcher.stop()
        return after - before

    assert run(scenario()) == 1.0


def test_inference_error_reaches_every_request():
    def failing(tensors):
        raise RuntimeError("boom")

    async def scenario():
        batcher = DynamicBatcher(failing, BatchConfig(4, 50.0, 64))
        await batcher.start()
        results = await asyncio.gather(
            *(batcher.submit(torch.zeros(2)) for _ in range(3)), return_exceptions=True
        )
        await batcher.stop()
        return results

    assert all(isinstance(result, RuntimeError) for result in run(scenario()))


def test_batched_logits_match_unbatched():
    torch.manual_seed(0)
    model = build_model(pretrained=False).eval()
    images = torch.randn(4, 3, 224, 224)
    with torch.inference_mode():
        batched = model(images)
        single = torch.cat([model(image.unsqueeze(0)) for image in images])
    assert torch.allclose(batched, single, atol=1e-4)


def test_api_returns_503_when_queue_full(monkeypatch):
    monkeypatch.setenv("PLACEHOLDER_PRETRAINED", "0")
    monkeypatch.setenv("MODEL_PATH", "missing.pt")
    monkeypatch.setenv("DRIFT_REFERENCE", "missing_drift_reference.json")
    from src.serve import app, state

    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="JPEG")
    with TestClient(app) as client:

        async def full(tensor):
            raise QueueFullError

        monkeypatch.setattr(state["batcher"], "submit", full)
        response = client.post(
            "/predict", files={"file": ("x.jpg", buffer.getvalue(), "image/jpeg")}
        )
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"


def test_stage_metrics_record_queue_wait_and_model_time():
    def count(name):
        return REGISTRY.get_sample_value(f"{name}_count") or 0.0

    async def scenario():
        batcher = DynamicBatcher(Recorder(), BatchConfig(4, 50.0, 64))
        await batcher.start()
        before = (count("inference_queue_wait_seconds"), count("inference_model_seconds"))
        await submit_all(batcher, range(4))
        after = (count("inference_queue_wait_seconds"), count("inference_model_seconds"))
        await batcher.stop()
        return before, after

    (wait_before, model_before), (wait_after, model_after) = run(scenario())
    assert wait_after - wait_before == 4
    assert model_after - model_before == 1
