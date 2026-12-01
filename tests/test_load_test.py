"""Tests for the closed-loop load test and the results summary."""

import asyncio
import importlib.util
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi import FastAPI, Response, UploadFile

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


load_test = load_script("load_test")
summarize_results = load_script("summarize_results")


def fake_api(reject_every=0, delay=0.005):
    """A stand-in for the inference API that can reject every Nth request with 503."""
    app = FastAPI()
    counter = {"n": 0}

    @app.post("/predict")
    async def predict(file: UploadFile):
        await file.read()
        counter["n"] += 1
        await asyncio.sleep(delay)
        if reject_every and counter["n"] % reject_every == 0:
            return Response(status_code=503, headers={"Retry-After": "1"})
        return {"predictions": [], "model_version": "test", "latency_ms": delay * 1000}

    @app.get("/metrics")
    def metrics():
        return Response("# HELP x\ngpu_memory_allocated_bytes 104857600.0\n")

    return app, counter


def run(app, **kwargs):
    transport = httpx.ASGITransport(app=app)
    return asyncio.run(load_test.run_load_test(url="http://test", transport=transport, **kwargs))


def test_closed_loop_reports_throughput_and_latency():
    app, _ = fake_api()
    result = run(app, concurrency=4, warmup=0.2, duration=0.5, images=[b"x"])
    assert result.requests_ok > 0
    assert result.rejected == 0 and result.errors == 0
    assert result.throughput_rps == pytest.approx(result.requests_ok / result.duration_s)
    assert 0 < result.p50_ms <= result.p95_ms <= result.p99_ms <= result.max_ms
    assert result.peak_gpu_mem_mb == pytest.approx(100.0)


def test_warmup_requests_are_excluded():
    app, counter = fake_api()
    result = run(app, concurrency=2, warmup=0.3, duration=0.3, images=[b"x"])
    assert result.requests_ok < counter["n"]


def test_rejections_are_counted_separately():
    app, _ = fake_api(reject_every=3)
    result = run(app, concurrency=3, warmup=0.0, duration=0.5, images=[b"x"])
    assert result.rejected > 0
    assert result.errors == 0
    assert result.requests_ok > result.rejected


def test_summarize_ignores_samples_outside_window():
    samples = [
        load_test.Sample(0.0, 0.5, 200),  # warm-up
        load_test.Sample(0.9, 1.1, 200),
        load_test.Sample(1.0, 1.3, 503),
        load_test.Sample(1.5, 1.6, 0),
        load_test.Sample(1.8, 2.5, 200),  # finished after the window
    ]
    result = load_test.summarize(samples, 1.0, 2.0, concurrency=2, warmup_s=1.0)
    assert (result.requests_ok, result.rejected, result.errors) == (1, 1, 1)
    assert result.throughput_rps == pytest.approx(1.0)
    assert result.p95_ms == pytest.approx(200.0)


def test_synthetic_images_are_jpeg():
    images = load_test.synthetic_images(count=2)
    assert len(images) == 2
    assert all(image[:2] == b"\xff\xd8" for image in images)


def test_append_csv_writes_header_once(tmp_path):
    path = tmp_path / "runs.csv"
    result = load_test.summarize([load_test.Sample(0, 0.1, 200)], 0, 1, 1, 0)
    result.tags = {"run_id": "b1_w5_c1_r1", "max_batch_size": "1"}
    load_test.append_csv(path, result)
    load_test.append_csv(path, result)
    lines = path.read_text().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("run_id,max_batch_size,concurrency")


def test_summary_aggregates_repeats_and_flags_slo(tmp_path):
    rows = []
    for batch in (1, 8):
        for repeat in (1, 2):
            rows.append(
                {
                    "run_id": f"b{batch}_w5_c32_r{repeat}",
                    "max_batch_size": batch,
                    "max_wait_ms": 5,
                    "repeat": repeat,
                    "concurrency": 32,
                    "throughput_rps": 100.0 * batch + repeat,
                    "p50_ms": 50.0,
                    "p95_ms": 700.0 if batch == 1 else 120.0,
                    "p99_ms": 900.0,
                    "mean_ms": 60.0,
                    "peak_gpu_mem_mb": 300.0,
                    "rejected": 1,
                    "errors": 0,
                    "requests_ok": 1000,
                }
            )
    runs_path = tmp_path / "runs.csv"
    pd.DataFrame(rows).to_csv(runs_path, index=False)
    summarize_results.main(["--runs", str(runs_path), "--out-dir", str(tmp_path)])

    table = pd.read_csv(tmp_path / "batching_results.csv")
    assert len(table) == 2
    best = table.loc[table["throughput_rps"].idxmax()]
    assert best["max_batch_size"] == 8
    assert best["throughput_rps"] == pytest.approx(801.5)
    assert best["rejected"] == 2
    assert list(table["p95_under_slo"]) == [False, True]

    summary = (tmp_path / "batching_summary.md").read_text()
    assert "Highest throughput" in summary
    assert "1 of 2 configurations keep P95 below 500 ms" in summary
    assert (tmp_path / "figures" / "batching_throughput.png").exists()
    assert (tmp_path / "figures" / "batching_p95_latency.png").exists()
