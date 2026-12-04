"""Quality observations and a bounded rolling PSI window for the API."""

import json
import os
from collections import deque
from pathlib import Path

from src.drift import all_psi
from src.image_stats import measure
from src.metrics import (
    BRIGHTNESS,
    DRIFT_PSI,
    DRIFT_WINDOW_SIZE,
    OUT_OF_RANGE,
    PREDICTION_CONFIDENCE,
    QUALITY_IMAGES,
    SHARPNESS,
)

DEFAULT_QUALITY_REFERENCE = "monitoring/quality_reference.json"
DEFAULT_MODEL_REFERENCE = "artifacts/drift_reference.json"
QUALITY_METRICS = ("brightness", "sharpness")


def load_quality_reference(path=None):
    path = path or os.environ.get("QUALITY_REFERENCE", DEFAULT_QUALITY_REFERENCE)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def out_of_range(values, thresholds):
    return {name: not (low <= values[name] <= high)
            for name, (low, high) in thresholds.items()}


class QualityMonitor:
    def __init__(self, version, window_size=1010, min_samples=100, update_every=25):
        config = load_quality_reference()
        self.thresholds = config["thresholds"]
        self.references = dict(config["references"])
        model_path = Path(os.environ.get("DRIFT_REFERENCE", DEFAULT_MODEL_REFERENCE))
        if model_path.exists():
            model_ref = json.loads(model_path.read_text(encoding="utf-8"))
            if model_ref["model_version"] != version:
                raise ValueError("Drift reference model version does not match deployed model")
            self.references.update(model_ref["references"])
        self.rows = deque(maxlen=window_size)
        self.min_samples = min_samples
        self.update_every = update_every
        self.seen = 0
        DRIFT_PSI.clear()
        DRIFT_WINDOW_SIZE.set(0)
        for metric in self.thresholds:
            OUT_OF_RANGE.labels(metric=metric)

    def observe_image(self, image):
        values = measure(image)
        BRIGHTNESS.observe(values["brightness"])
        SHARPNESS.observe(values["sharpness"])
        for name, outside in out_of_range(values, self.thresholds).items():
            if outside:
                OUT_OF_RANGE.labels(metric=name).inc()
        QUALITY_IMAGES.inc()
        return {name: values[name] for name in QUALITY_METRICS}

    def observe_prediction(self, values, prediction):
        confidence = float(prediction["score"])
        PREDICTION_CONFIDENCE.observe(confidence)
        self.rows.append({**values, "prediction_confidence": confidence,
                          "predicted_class": prediction["label"]})
        self.seen += 1
        DRIFT_WINDOW_SIZE.set(len(self.rows))
        if len(self.rows) >= self.min_samples and (
            self.seen % self.update_every == 0 or self.seen % self.rows.maxlen == 0
        ):
            for name, value in all_psi(self.references, self.rows).items():
                DRIFT_PSI.labels(metric=name).set(value)
