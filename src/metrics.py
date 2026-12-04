"""Prometheus metric definitions shared by serving and monitoring."""

from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("inference_requests", "Inference requests by response status", ["status"])
for status in ("200", "400", "503", "500"):
    REQUESTS.labels(status=status)

LATENCY = Histogram(
    "inference_request_latency_seconds",
    "End-to-end request latency in seconds",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
BATCH_SIZE = Histogram(
    "inference_batch_size",
    "Number of requests per inference batch",
    buckets=(1, 2, 4, 8, 16),
)
QUEUE_DEPTH = Gauge("inference_queue_depth", "Requests waiting in the batching queue")
REJECTED = Counter("inference_rejected", "Requests rejected because the queue was full")
GPU_MEMORY = Gauge("gpu_memory_allocated_bytes", "Peak GPU memory allocated by the model")
BRIGHTNESS = Histogram(
    "image_brightness",
    "Mean grayscale brightness of request images",
    buckets=tuple(range(16, 256, 16)),
)
SHARPNESS = Histogram(
    "image_sharpness",
    "Laplacian variance of request images",
    buckets=(10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000),
)
OUT_OF_RANGE = Counter(
    "image_quality_out_of_range",
    "Request images outside the clean validation range",
    ["metric"],
)
STAGE_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
PREPROCESS_TIME = Histogram(
    "inference_preprocess_seconds",
    "Image decode and transform time per request",
    buckets=STAGE_BUCKETS,
)
QUEUE_WAIT = Histogram(
    "inference_queue_wait_seconds",
    "Time a request waits in the batching queue before its batch is dispatched",
    buckets=STAGE_BUCKETS,
)
MODEL_TIME = Histogram(
    "inference_model_seconds",
    "Model forward and postprocessing time per batch",
    buckets=STAGE_BUCKETS,
)
QUALITY_IMAGES = Counter("image_quality_images", "Successfully decoded images assessed for quality")
PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence", "Top-1 softmax confidence", buckets=tuple(i / 10 for i in range(1, 11))
)
DRIFT_PSI = Gauge("drift_psi", "Rolling PSI against clean validation", ["metric"])
DRIFT_WINDOW_SIZE = Gauge("drift_window_size", "Successful predictions in rolling PSI window")
