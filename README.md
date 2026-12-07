# Vision Batch Serving

## Project Goal

Build a food image classification API with automated training, deployment, and monitoring. Evaluate whether dynamic batching improves single-GPU inference throughput while keeping P95 end-to-end latency below a 500 ms target.

## Course Rubric

| Category | Points |
| :--- | ---: |
| Problem Statement & System Architecture | 5 |
| Data Ingestion and Baselines | 5 |
| Pipeline Automation and Experiment Tracking | 5 |
| Containerization and Deployment | 5 |
| Monitoring & Drift Engineering | 5 |
| GitHub Usage and Repository Structure | 5 |
| Challenges and Future Work | 5 |
| Presentation & Team Collaboration | 5 |

## Dataset

[Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) contains 101,000 images across 101 food categories. The model will classify an uploaded food image and return its top three predicted categories and scores.

## Tech Stack

- PyTorch / EfficientNet-B0
- Airflow / MLflow
- FastAPI / Docker
- Single-GPU dynamic batching
- Prometheus / Grafana
- GitHub Actions

## Repository Structure

```
src/                 data split, preprocessing, model, training, serving, batching, EDA, image quality metrics
tests/               unit and API tests (run in CI)
scripts/             load testing and batching experiments
notebooks/           executed EDA notebook
reports/eda/         EDA figures, summary, validation rules and the monitoring baseline
monitoring/          Prometheus configuration
dags/                Airflow pipeline
data/, artifacts/    dataset, model weights and intermediate outputs (not tracked in Git)
```

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
pytest -q
```

Run every command from the repository root.

## Data and EDA

```bash
python -m src.data
```

Downloads Food-101 (about 5 GB) into `data/` and prints the split sizes. The official training set is split 90/10 by class with seed 42 (68,175 train, 7,575 validation); the official test set (25,250 images) is kept for the final evaluation and the drift replay.

```bash
python -m src.eda
jupyter nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
```

`src.eda` measures every image in parallel (size, color mode, brightness, contrast, sharpness) and writes:

| Output | Content |
| :--- | :--- |
| `reports/eda/overview.png` | class balance, image sizes, aspect ratios, quality distributions by split |
| `reports/eda/correlation.png`, `class_brightness.png` | feature correlations, darkest and brightest classes |
| `reports/eda/samples.png`, `quality_extremes.png` | sample images and quality outliers |
| `reports/eda/summary.md` | dataset statistics |
| `reports/eda/validation_rules.json` | data validation rules: allowed modes, size range, p1 to p99 quality ranges |
| `reports/eda/split_psi.csv` | PSI of each quality metric, train against validation and test |
| `reports/eda/quality_stats.csv` | per-image quality of the clean validation set, the drift monitoring baseline |

Per-image statistics for all splits go to `artifacts/eda/image_stats.csv`; `python -m src.eda --reuse-stats` redraws the figures from it without re-reading the images. Brightness, contrast, sharpness and PSI are defined once in `src/image_stats.py` and shared by EDA, serving and drift monitoring.

Key findings:

- 101 balanced classes (675 train, 75 validation, 250 test images per class), so top-1 accuracy and macro-F1 are comparable
- The longer side is 512 px for almost every image and only 0.01% have a shorter side below 224 px, so Resize 256 and CenterCrop 224 rarely upsample
- 3 images are grayscale; serving converts every input to RGB
- PSI between train, validation and test is below 0.003 for every quality metric, so drift in production is not an artifact of the splits
- Median brightness ranges from 95 (mussels) to 138 (spaghetti carbonara), so a shift in class mix also moves the brightness distribution

## AutoML and Training

All runs log to MLflow (`MLFLOW_TRACKING_URI`, default `sqlite:///mlruns/mlflow.db`). Run commands from the repository root with `PYTHONPATH=.` or as modules (`python -m src.train`).

```bash
# 1. AutoML: at least 12 Optuna trials over ResNet-18 / MobileNetV3-Large / EfficientNet-B0
python -m src.automl --trials 15
#    writes reports/automl_results.md and artifacts/automl_best.json

# 2. Baseline: frozen AutoML-winner backbone, 1 epoch (version 0.1.0).
#    The winner's backbone is used; lr and weight decay stay at the defaults
#    because the AutoML values were tuned for full fine-tuning.
python -m src.train --automl-config artifacts/automl_best.json \
    --lr 3e-4 --weight-decay 1e-4 --freeze-backbone --epochs 1 \
    --version 0.1.0 --run-name baseline --output artifacts/baseline.pt

# 3. Final: full fine-tune of the AutoML winner, 5 epochs (version 1.0.0)
python -m src.train --automl-config artifacts/automl_best.json --epochs 5 \
    --version 1.0.0 --run-name final --output artifacts/model.pt
```

Use `--limit N` and a smaller `--batch-size` for a quick check on a small GPU. Explicit flags such as `--lr` override values read from `--automl-config`.

## Evaluation and Registry

```bash
# 4. Score both models: validation, and the official test set once per model
python -m src.evaluate --checkpoint artifacts/baseline.pt --name baseline --splits val test
python -m src.evaluate --checkpoint artifacts/model.pt --name final --splits val test
#    writes reports/model_metrics.md and reports/model_metrics.json

# 5. Register both runs as food101-classifier (semver tags 0.1.0 and 1.0.0),
#    point the champion alias at the highest semver and write MODEL_CARD.md
python -m src.register
```

Registering twice does not create duplicate versions. To serve the champion instead of a local file, set a registry URI; the API downloads the checkpoint and reports its `model_version` in every response:

```bash
MODEL_URI="models:/food101-classifier@champion" uvicorn src.serve:app --port 8000
```

`MODEL_URI` uses `MLFLOW_TRACKING_URI` (default `sqlite:///mlruns/mlflow.db`). Without it the API loads `MODEL_PATH` (default `artifacts/model.pt`).

## Airflow Pipeline

`dags/food101_training.py` chains the five stages in one DAG: `preprocess` (Food-101 download and split check), `automl`, `train` (baseline then final), `evaluate` and `register`. Airflow does not run natively on Windows; use Linux, WSL or the GPU host.

```bash
# Airflow 3.x in its own environment (see the Airflow install guide for the constraints file)
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags" AIRFLOW__CORE__LOAD_EXAMPLES=False
export FOOD101_PYTHON=/path/to/training-env/bin/python   # interpreter that has requirements.txt
airflow standalone                                        # UI on http://localhost:8080
airflow dags unpause food101_training
airflow dags trigger food101_training                     # quick mode, a few minutes on a CPU
airflow dags trigger food101_training --conf '{"mode": "full", "out_dir": "."}'
```

`mode` is `quick` (3 trials, 1 epoch, small data limits; a smoke run that proves every stage) or `full` (the README settings above). Each run writes to `runs/airflow/<run id>` unless `out_dir` is set, so the test set is scored once per run directory; `out_dir` `.` with `full` produces the project artifacts. A successful run is in `reports/airflow_dag_run.png`.

## Serving API and Dynamic Batching

```bash
uvicorn src.serve:app --host 0.0.0.0 --port 8000
```

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `MODEL_PATH` | `artifacts/model.pt` | Checkpoint to serve; without it, an ImageNet ResNet-18 with a 101-class head is used as a placeholder |
| `MODEL_URI` | unset | Registry URI such as `models:/food101-classifier@champion`; takes precedence over `MODEL_PATH` (see Evaluation and Registry) |
| `PLACEHOLDER_PRETRAINED` | `1` | Set to `0` to skip downloading ImageNet weights for the placeholder |
| `MAX_BATCH_SIZE` | `8` | Largest batch sent to the model |
| `MAX_WAIT_MS` | `5` | Longest time the first request in a batch waits for others |
| `QUEUE_CAPACITY` | `64` | Requests that can wait for the model before new ones are rejected |

Each request is decoded and preprocessed in a worker thread, then placed on a bounded asyncio queue. The batcher sends a batch as soon as it holds `MAX_BATCH_SIZE` requests or the first request has waited `MAX_WAIT_MS`, whichever comes first, and runs the model in a single dedicated inference thread so the event loop keeps accepting requests. When the queue is full, the API returns 503 with `Retry-After: 1` instead of letting latency grow without bound. `MAX_BATCH_SIZE=1` gives the unbatched baseline.

| Endpoint | Description |
| :--- | :--- |
| `POST /predict` | Multipart image upload in field `file`; returns the top 3 labels with scores, the model version and the latency |
| `GET /health` | Status, model version and the active batching configuration |
| `GET /metrics` | Prometheus metrics |

```bash
curl -F "file=@some_food.jpg" http://localhost:8000/predict
```

```json
{"predictions": [{"label": "ramen", "score": 0.91}, {"label": "pho", "score": 0.04}, {"label": "miso_soup", "score": 0.02}], "model_version": "1.0.0", "latency_ms": 18.4}
```

Serving metrics: `inference_requests_total{status}`, `inference_request_latency_seconds`, `inference_batch_size`, `inference_queue_depth`, `inference_rejected_total` and `gpu_memory_allocated_bytes`.

## Load Testing and Batching Experiments

**Single load test** (API already running on port 8000). Prints throughput, P50/P95/P99 latency, rejected requests (503) and peak GPU memory:

```bash
python scripts/load_test.py --concurrency 32 --warmup 10 --duration 60
```

The test is closed-loop: each of `--concurrency` clients sends a request, waits for the response, then sends the next. Requests completed during the warm-up are discarded. Images come from `data/food-101/images` if present (or `--images-dir`), otherwise synthetic JPEGs. Add `--csv <file> --tag key=value` to append the result to a CSV.

**Full experiment matrix** on the GPU host: max batch size 1/4/8 x wait limit 5/20 ms x concurrency 1/8/32/64, 10 s warm-up, 60 s measurement, 3 repeats (72 runs, about 90 minutes). The API is restarted with `MAX_BATCH_SIZE` and `MAX_WAIT_MS` before each run.

```bash
scripts/run_experiments.sh                 # API started with uvicorn from the local environment
MODE=docker scripts/run_experiments.sh     # API started from the vision-batch-serving image with --gpus all
```

Raw runs go to `reports/batching_runs.csv`; finished runs are skipped, so an interrupted matrix can be resumed. At the end, `scripts/summarize_results.py` writes `reports/batching_results.csv` (one row per configuration, mean over repeats), `reports/batching_summary.md` (configurations under the 500 ms P95 target and the highest-throughput configuration) and plots in `reports/figures/`. Matrix dimensions and timings can be overridden for a quick check, e.g. `DURATION=5 WARMUP=2 REPEATS=1 RUNS_CSV=/tmp/smoke.csv OUT_DIR=/tmp/smoke scripts/run_experiments.sh`.

## Container

The production image uses a CUDA base (`nvidia/cuda:12.6.3-base-ubuntu24.04`, Python 3.12) with pinned dependencies from `requirements-serve.txt`. It needs the NVIDIA Container Toolkit on the host.

```bash
docker build -t vision-batch-serving .
docker run --gpus all -p 8000:8000 -v "$PWD/artifacts:/artifacts:ro" \
    -e MAX_BATCH_SIZE=8 -e MAX_WAIT_MS=5 vision-batch-serving
curl -F "file=@some_food.jpg" http://localhost:8000/predict

# or the whole stack with the API on the GPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

CI (`.github/workflows/ci.yml`) runs `ruff check`, `pytest` and a container build with a CPU smoke test of `/health` and `/predict` on every pull request and on `main`.

## Monitoring and drift (Person D)

The serving API measures brightness and Laplacian variance after the same resize/center crop as Person A's EDA (`src/image_stats.py`). `python -m scripts.build_quality_reference` regenerates `monitoring/quality_reference.json` from the 7,575-image clean validation CSV. The 1st/99th percentile bounds are brightness **46.407–178.519**, sharpness **45.185–1516.610**. Each decoded image contributes to quality counts; successful predictions also contribute to the bounded PSI window (last 1,010 successful requests, updated every 25 requests and every 1,010 requests, starting at 100). Model confidence is top-1 softmax score. Numeric PSI uses fixed validation deciles, categorical PSI uses all 101 labels plus an unknown bucket, and zero shares are floored and renormalized. PSI <0.1 is stable, 0.1–0.25 watch, >0.25 alarm. PSI is sample-size sensitive, especially for predicted class; a failed clean criterion is reported rather than hidden.

Prometheus scrapes every five seconds; Grafana is provisioned automatically at <http://localhost:3000/d/vision-serving>. Alert state: <http://localhost:9090/alerts>. Alerts use a five-minute lookback for P95 latency (>500 ms), error rate (>5%), and individual quality out-of-range shares (>10%, minimum 100 assessed images); PSI alerts above 0.25. The error-rate threshold and minimum sample guard are implementation choices. PSI represents the latest completed window, not necessarily recent wall-clock traffic when idle. No external notification receiver is configured; alerts appear in Prometheus and Grafana. Keep the replay isolated from unrelated traffic.

### GPU host replay (PowerShell or bash)

1. Obtain the real `artifacts/model.pt` (champion version 1.0.0) from Person C and the Food-101 dataset (`data/food-101/`). Do not commit them. `python -m src.data` downloads the data if necessary. Install project requirements in the host environment. If an old `artifacts/drift_reference.json` belongs to another model, move it aside before startup.
2. Start the stack using `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build`. Check `http://localhost:8000/health` reports the real model version (not `placeholder`). Check that the `api` target is UP at `http://localhost:9090/targets`. If using a host-native API, change the Prometheus scrape target to `host.docker.internal:8000` in a local config on Docker Desktop and start only Prometheus/Grafana; don't run two APIs on the same port.
3. Calibrate the model-layer reference through the deployed API:

   ```sh
   python -m scripts.replay --calibrate --concurrency 4
   docker compose restart api
   ```

   Calibration submits all 7,575 validation images, not test images. It saves `artifacts/drift_reference.json` locally, mounted into the API container. The restart loads the model-layer reference and clears the rolling window. Confirm the same checkpoint/version is used throughout. Allow at least two Prometheus scrapes after restarting before the clean replay.
4. Open Grafana and the Prometheus alert page. Record the dashboard and replay terminal during each demo. Run:

   ```sh
   python -m scripts.replay --scenario clean --pause
   python -m scripts.replay --scenario changed --pause
   ```

   Each scenario reuses the same seed-42, class-balanced test subset (1,010 images), paced over at least 310 seconds to cover the five-minute alert lookback. Clean uses original JPEG bytes; A multiplies brightness by 0.4; A+B also blurs with Gaussian radius 2; A+B+C also re-encodes as JPEG quality 10. A and A+B use lossless PNG to avoid accidental JPEG corruption. Accuracy is computed from actual `/predict` top-1 labels. Any HTTP failure stops the run rather than silently omitting examples. The script captures live firing alerts after a scrape/evaluation wait, writes `reports/drift_results.md` and `reports/drift_results.json` incrementally, and pauses for screenshots. Keep pauses short to retain meaningful five-minute rates. If needed, `--scenario a`, `ab`, or `abc` reruns an individual changed scenario after clean; do not use a short `--duration` for final alert evidence. Only the same model version and deterministic subset may be combined in a report.
5. Capture screenshots showing clean PSI/no image-quality alert and each changed scenario's PSI/alert, plus two videos (clean and changed-data). Include the replay terminal showing actual/predicted labels and running top-1, and Grafana. Verify report completion checks before committing the reports/screenshots; share videos by the course-approved method.

### Local checks

```sh
python -m pytest -q tests/test_drift_monitoring.py tests/test_replay.py tests/test_image_stats.py tests/test_smoke.py
ruff check .
```

The clean and corrupted accuracy values cannot be inferred from the full test set score in the model report. They must come from these replay requests. Adding per-request quality monitoring can also affect serving performance: older batching results were collected without this added monitoring, so do not claim identical throughput without rerunning a representative configuration.
