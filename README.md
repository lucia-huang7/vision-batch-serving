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

- PyTorch / ResNet-18
- Airflow / MLflow
- FastAPI / Docker
- Single-GPU dynamic batching
- Prometheus / Grafana
- GitHub Actions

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
