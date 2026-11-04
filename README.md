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
