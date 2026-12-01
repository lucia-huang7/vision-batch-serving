# Vision Batch Serving: Project Plan

ADSP 32021 final project. Four roles, one owner each. The skeleton is merged to `main`; every role develops on its own branch without waiting on another.

## Timeline

| Date | Milestone |
| :--- | :--- |
| Mon Nov 30 | Skeleton merged to `main` (done). Roles picked. |
| Wed Dec 2 | Round 1 (MVP): every role meets its completion criteria below. |
| Thu Dec 3 to Sat Dec 5 | Round 2: fixes and refinements from the Round 1 results. |
| Sun Dec 6 | Slides, video demos, `CONTRIBUTIONS.md`, one rehearsal. |
| Mon Dec 7 | Presentation. |

## Final Project Requirements (Canvas)

| Requirement | Owner |
| :--- | :--- |
| Dataset with an outcome variable, train/test split, evaluation metric | Skeleton (done), C |
| Training pipeline in Airflow or MLflow, with AutoML to refine the algorithm category | C |
| Model deployed for inference | A, B |
| Model monitoring with a dashboard | D |
| Test data replayed through the deployed model; metric and monitoring validated | D |
| At least 2 feature changes to the test data; metric and monitoring validated again | D |
| Slides: EDA, metric, pipeline, AutoML results and chosen algorithm, monitoring, test data changes, GitHub link, who did what | B (integration), everyone |
| Video demos of the clean replay and the changed-data replay | D |

## Person A: Dynamic Batching and EDA

**Tasks**

1. Dynamic batching: asyncio request queue (capacity 64), wait window, rejection when the queue is full, inference in a dedicated thread.
2. Serving metrics: latency, batch size, queue depth, rejections, GPU memory.
3. EDA: class balance, image size distribution, brightness and sharpness distributions, sample grid.
4. Per-image brightness and sharpness on the clean validation set, saved for D as the monitoring reference.
5. README integration: setup, training, deployment and load testing instructions.

**Deliverables**

`src/batcher.py`, `src/serve.py`, `tests/test_batcher.py`, `notebooks/eda.ipynb`, `reports/eda/`, `reports/eda/quality_stats.csv`, `README.md`

**Completion criteria**

- [ ] `MAX_BATCH_SIZE` and `MAX_WAIT_MS` change behavior without code edits
- [ ] At concurrency 32 with `MAX_BATCH_SIZE=8`, the `inference_batch_size` histogram shows batches larger than 1
- [ ] With the queue full, the API returns 503 with `Retry-After` and `inference_rejected_total` increases
- [ ] Batched and unbatched predictions match for the same image
- [ ] Unit tests cover batch assembly, wait timeout and queue overflow
- [ ] EDA figures saved in `reports/eda/`
- [ ] `reports/eda/quality_stats.csv` has brightness and sharpness for all 7,575 validation images
- [ ] A new clone can reproduce training, deployment and load testing from the README

## Person B: Load Testing, Experiments and Slides

**Tasks**

1. Closed-loop load test script (asyncio + httpx) with configurable concurrency, warm-up and duration.
2. Experiment matrix: max batch size 1 / 4 / 8 x wait limit 5 / 20 ms x concurrency 1 / 8 / 32 / 64, 10 s warm-up and 60 s measurement each, 3 repeats per run.
3. Results table and plots: throughput, P50 / P95 / P99 latency, peak GPU memory, rejected requests.
4. Production Dockerfile (CUDA base image, pinned dependencies) and GitHub Actions container build.
5. Slides integration.

**Deliverables**

`scripts/load_test.py`, `scripts/run_experiments.sh`, `reports/batching_results.csv`, `reports/batching_summary.md` with plots, `Dockerfile`, `.github/workflows/ci.yml`, slide deck

**Completion criteria**

- [ ] One command runs a single load test and prints throughput, P95 latency and rejection count
- [ ] The results CSV has all 24 configurations from runs on the GPU host
- [ ] Summary states which configurations keep P95 below 500 ms and which gives the highest throughput
- [ ] At least two plots: throughput and P95 latency by configuration
- [ ] `docker build` succeeds from a clean clone and the container serves `/predict` on the GPU
- [ ] CI runs ruff, pytest and a container build on every PR and passes on `main`
- [ ] Slide deck covers every Canvas presentation item with one section per role

## Person C: Pipeline, AutoML, Training and Registry

**Tasks**

1. AutoML: Optuna search over backbone (ResNet-18, MobileNetV3-Large, EfficientNet-B0), learning rate and weight decay on a 10% training subset, 2 epochs per trial, each trial logged to MLflow.
2. Training: baseline (frozen backbone, 1 epoch) and final model (full fine-tune of the AutoML winner, 5 epochs), both logged to MLflow.
3. Evaluation: top-1 accuracy and macro-F1 on validation, and once on the official test set.
4. Registration: semantic version tag, `champion` alias, and a model card.
5. Airflow DAG: preprocess, AutoML, train, evaluate, register.

**Deliverables**

`src/automl.py`, `src/train.py`, `src/evaluate.py`, `src/register.py`, `dags/food101_training.py`, `MODEL_CARD.md`, `reports/automl_results.md`, `reports/model_metrics.md`

**Completion criteria**

- [ ] MLflow shows at least 12 AutoML trials across all three backbones
- [ ] `reports/automl_results.md` has the leaderboard (accuracy and inference time per trial) and the chosen algorithm with its reason
- [ ] MLflow shows the baseline and final runs with parameters, per-epoch metrics and artifacts
- [ ] Final model reaches at least 70% validation top-1 and beats the baseline
- [ ] `food101-classifier` is registered with `semver` tags `0.1.0` and `1.0.0`, and `champion` points to `1.0.0`
- [ ] The API loads the champion model and reports the model version in its response
- [ ] The Airflow DAG completes all five tasks in one triggered run, with a screenshot in `reports/`
- [ ] `reports/model_metrics.md` lists validation and test top-1 and macro-F1

## Person D: Monitoring and Drift

**Tasks**

1. Image-quality monitor: brightness (grayscale mean) and sharpness (Laplacian variance) per request, exported as metrics.
2. Thresholds: 1st and 99th percentiles of each metric, computed from `reports/eda/quality_stats.csv` (from A).
3. PSI against the clean validation reference for brightness and sharpness (data layer) and for prediction confidence and predicted class (model layer).
4. Prometheus alert rules: high P95 latency, error rate, out-of-range image share above 10% over 5 minutes. Grafana dashboard: request volume, latency percentiles, errors, batch size, queue depth, brightness, sharpness, PSI.
5. Replay on 1,010 test images (10 per class, seed 42), in four instances: clean; A (brightness x0.4); A + B (plus Gaussian blur radius 2); A + B + C (plus JPEG quality 10).
6. Video demos of the clean replay and the changed-data replays.

**Deliverables**

`src/quality.py`, `src/corruptions.py`, `src/drift.py`, `scripts/replay.py`, `monitoring/prometheus.yml`, `monitoring/alerts.yml`, `monitoring/grafana/dashboard.json`, `reports/drift_results.md`, two demo videos

**Completion criteria**

- [ ] Thresholds are saved in a config file with the script that produced them
- [ ] Grafana dashboard loads automatically from the compose setup and shows live data during a load test
- [ ] Clean replay: PSI below 0.1 and no image-quality alert
- [ ] Each changed instance: PSI above 0.25 for at least one metric and the alert fires, with screenshots in `reports/`
- [ ] `reports/drift_results.md` has one row per instance: PSI per metric, out-of-range share, alert state, top-1 accuracy, change from clean
- [ ] Two demo videos recorded: clean replay and changed-data replay, each showing predictions, metric and dashboard

## Shared Completion Criteria

- [ ] Each person has commits and at least two merged PRs under their own GitHub account
- [ ] Each person has filled in their row of `CONTRIBUTIONS.md` with PR links
- [ ] Each person has written the README section and slides for their role

## Shared Contracts

These are fixed so that roles can work independently. Changes need a message in the group chat.

**Environment**: Python 3.12, `requirements.txt`, ruff, pytest. Laptops for development, one shared single-GPU host for training, AutoML, load tests and replay. Airflow runs on the GPU host with `airflow standalone`; all other services run in docker-compose.

**Ports**: API 8000, MLflow 5001, Airflow 8080, Prometheus 9090, Grafana 3000

**Data**: `torchvision.datasets.Food101`. Official train set split 90/10 by class with seed 42 (68,175 train, 7,575 validation). Official test set (25,250) used once for the final evaluation; the replay subset is drawn from it.

**Transforms**: training uses RandomResizedCrop 224 and horizontal flip. Evaluation, serving and replay use Resize 256, CenterCrop 224 and ImageNet normalization, all imported from `src/preprocess.py`.

**Training**: AdamW, cosine schedule, mixed precision. Final model: learning rate and weight decay from AutoML, batch size 128, 5 epochs.

**API**

```
POST /predict        multipart form, field "file"
  200  {"predictions": [{"label": str, "score": float}, x3],
        "model_version": str, "latency_ms": float}
  400  invalid image
  503  queue full, header Retry-After: 1

GET /health
GET /metrics
```

**Metric names**

```
inference_requests_total{status}
inference_request_latency_seconds      histogram
inference_batch_size                   histogram
inference_queue_depth                  gauge
inference_rejected_total
gpu_memory_allocated_bytes             gauge
image_brightness                       histogram
image_sharpness                        histogram
image_quality_out_of_range_total{metric}
prediction_confidence                  histogram   (added by D)
drift_psi{metric}                      gauge       (added by D)
```

**PSI bands**: below 0.1 stable, 0.1 to 0.25 watch, above 0.25 alarm.

**Git**: commit history is reviewed for grading.

- One branch per person, named `<name>-<part>`, for example `lucia-batching`
- Small, frequent commits from your own account
- Open PRs into `main` and merge with "Create a merge commit", not squash, so every commit stays in the history
- After any PR is merged, run `git pull origin main` on your branch before continuing
- No datasets, model weights or credentials in Git

## Open Items

1. Role picks for B, C and D
2. GPU host: whose account or cluster allocation the shared GPU runs on
