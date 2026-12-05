# Team contributions

Owners and work assignments are to be agreed by the team. Record completed engineering work and links to issues/PRs rather than planned work as completed contributions.

| Member | Engineering contribution | Issues / PRs | Verification / evidence |
| --- | --- | --- | --- |
| Amulya Rayasam | TBD | TBD | TBD |
| Lucia Huang | TBD | TBD | TBD |
| Nathan Joseph | Role C (pipeline, AutoML, training, registry). Optuna AutoML over ResNet-18, MobileNetV3-Large and EfficientNet-B0 (`src/automl.py`); baseline and final training from the AutoML winner (`src/train.py`); validation and once-only test evaluation (`src/evaluate.py`); Intel XPU support; MLflow registration with semver tags, `champion` alias and model card (`src/register.py`, `MODEL_CARD.md`); API loading the champion via `MODEL_URI`; Airflow DAG with preprocess, AutoML, train, evaluate and register (`dags/food101_training.py`). | Merged: [#5](https://github.com/lucia-huang7/vision-batch-serving/pull/5), [#6](https://github.com/lucia-huang7/vision-batch-serving/pull/6), [#7](https://github.com/lucia-huang7/vision-batch-serving/pull/7), [#11](https://github.com/lucia-huang7/vision-batch-serving/pull/11), [#12](https://github.com/lucia-huang7/vision-batch-serving/pull/12), [#13](https://github.com/lucia-huang7/vision-batch-serving/pull/13). | `reports/automl_results.md` (15 trials, winner EfficientNet-B0); `reports/model_metrics.md` (final val top-1 0.8222, test top-1 0.8661, baseline val 0.4048); `MODEL_CARD.md`; `reports/airflow_dag_run.png` (all five tasks succeeded in a quick-mode run); `ruff` and `pytest` pass. |
| Asher Silverglade | Role D (monitoring and drift): validation-derived quality thresholds, per-request quality/confidence metrics, rolling PSI, Prometheus alerts and Grafana provisioning, stratified clean/corrupted replay and report generation. | Pending own-account PR links | Unit/API smoke tests; real replay, dashboard screenshots and video evidence pending. |
