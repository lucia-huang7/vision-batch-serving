"""FastAPI inference service that routes requests through the dynamic batcher."""

import io
import time
from contextlib import asynccontextmanager
from dataclasses import asdict

import torch
from fastapi import FastAPI, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.batcher import BatchConfig, DynamicBatcher, QueueFullError
from src.metrics import GPU_MEMORY, LATENCY, PREPROCESS_TIME, REQUESTS
from src.model import get_device, load_model
from src.preprocess import eval_transform
from src.quality import QualityMonitor

TOP_K = 3
state = {}


@torch.inference_mode()
def predict_batch(tensors):
    logits = state["model"](tensors.to(state["device"], non_blocking=True))
    scores, indices = torch.softmax(logits, dim=1).topk(TOP_K, dim=1)
    if state["device"].type == "cuda":
        GPU_MEMORY.set(torch.cuda.max_memory_allocated())
    return [
        [
            {"label": state["classes"][index], "score": score}
            for score, index in zip(row_scores, row_indices)
        ]
        for row_scores, row_indices in zip(scores.tolist(), indices.tolist())
    ]


@asynccontextmanager
async def lifespan(app):
    device = get_device()
    model, classes, version = load_model(device=device)
    state.update(
        model=model,
        classes=classes,
        version=version,
        device=device,
        transform=eval_transform(),
        quality=QualityMonitor(version),
    )
    batcher = DynamicBatcher(predict_batch, BatchConfig.from_env())
    await batcher.start()
    state["batcher"] = batcher
    yield
    await batcher.stop()
    state.clear()


app = FastAPI(title="Vision Batch Serving", lifespan=lifespan)


def preprocess(data):
    start = time.perf_counter()
    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("invalid image") from error
    quality = state["quality"].observe_image(image)
    tensor = state["transform"](image)
    PREPROCESS_TIME.observe(time.perf_counter() - start)
    return tensor, quality


@app.post("/predict")
async def predict(file: UploadFile):
    start = time.perf_counter()
    data = await file.read()
    try:
        tensor, quality = await run_in_threadpool(preprocess, data)
    except ValueError:
        REQUESTS.labels(status="400").inc()
        raise HTTPException(status_code=400, detail="invalid image") from None
    try:
        predictions = await state["batcher"].submit(tensor)
    except QueueFullError:
        REQUESTS.labels(status="503").inc()
        raise HTTPException(
            status_code=503, detail="queue full", headers={"Retry-After": "1"}
        ) from None
    except Exception:
        REQUESTS.labels(status="500").inc()
        raise
    state["quality"].observe_prediction(quality, predictions[0])
    elapsed = time.perf_counter() - start
    LATENCY.observe(elapsed)
    REQUESTS.labels(status="200").inc()
    return {
        "predictions": predictions,
        "model_version": state["version"],
        "latency_ms": elapsed * 1000,
    }


@app.get("/health")
def health():
    batcher = state.get("batcher")
    return {
        "status": "ok",
        "model_version": state.get("version"),
        "batching": asdict(batcher.config) if batcher else None,
    }


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
