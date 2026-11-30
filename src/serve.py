"""FastAPI inference service with a pass-through prediction path."""

import io
import time
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.metrics import LATENCY, REQUESTS
from src.model import get_device, load_model
from src.preprocess import eval_transform

TOP_K = 3
state = {}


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
    )
    yield
    state.clear()


app = FastAPI(title="Vision Batch Serving", lifespan=lifespan)


def decode(data):
    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("invalid image") from error


@torch.inference_mode()
def predict_one(image):
    tensor = state["transform"](image).unsqueeze(0).to(state["device"])
    probabilities = torch.softmax(state["model"](tensor), dim=1)[0]
    scores, indices = probabilities.topk(TOP_K)
    return [
        {"label": state["classes"][index], "score": score}
        for score, index in zip(scores.tolist(), indices.tolist())
    ]


@app.post("/predict")
async def predict(file: UploadFile):
    start = time.perf_counter()
    data = await file.read()
    try:
        image = await run_in_threadpool(decode, data)
    except ValueError:
        REQUESTS.labels(status="400").inc()
        raise HTTPException(status_code=400, detail="invalid image") from None
    predictions = await run_in_threadpool(predict_one, image)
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
    return {"status": "ok", "model_version": state.get("version")}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
