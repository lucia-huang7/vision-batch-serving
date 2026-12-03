"""Food-101 training pipeline: preprocess, AutoML, train, evaluate, register.

Trigger it with a run mode:

- ``quick`` (default): tiny AutoML search, 1 epoch, small data limits. Finishes in minutes on a
  CPU and proves every stage works end to end.
- ``full``: the real settings from the README (15 trials, 1-epoch baseline, 5-epoch final,
  full validation and test sets).

Each run writes to its own directory (``runs/airflow/<run id>`` unless ``out_dir`` is set), so
a run never overwrites earlier checkpoints or MLflow history, and the test set is scored once per
run directory. Use ``out_dir`` = ``.`` with ``mode`` = ``full`` to produce the project artifacts
(``artifacts/``, ``reports/``, ``MODEL_CARD.md``).

Environment:

- ``FOOD101_PYTHON``: interpreter of the training environment (default ``python``).
- ``DATA_DIR``: Food-101 location (default ``data`` in the repository).
"""

import os
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

PROJECT_DIR = Path(__file__).resolve().parent.parent
PYTHON = os.environ.get("FOOD101_PYTHON", "python")

# Shell prologue shared by every task: resolve the run directory and the settings for the mode.
PROLOGUE = """
set -euo pipefail
export PYTHONPATH=.
export MLFLOW_DISABLE_AGENT_HINT=1
OUT="$OUT_DIR"
mkdir -p "$OUT/artifacts" "$OUT/reports"
export MLFLOW_TRACKING_URI="sqlite:///$(realpath "$OUT")/mlflow.db"
if [ "$MODE" = "full" ]; then
  AUTOML_ARGS="--trials 15"
  BASELINE_ARGS="--epochs 1"
  FINAL_ARGS="--epochs 5"
  EVAL_ARGS=""
else
  AUTOML_ARGS="--trials 3 --epochs 1 --subset-fraction 0.01 --val-limit 200 --batch-size 32"
  BASELINE_ARGS="--epochs 1 --limit 256 --batch-size 32"
  FINAL_ARGS="--epochs 1 --limit 256 --batch-size 32"
  EVAL_ARGS="--limit 200 --batch-size 32"
fi
PY="__PYTHON__"
""".replace("__PYTHON__", PYTHON)

ENV = {
    "MODE": "{{ params.mode }}",
    # Manual runs have no logical date (so no ts_nodash); the run id is unique and always set.
    "OUT_DIR": (
        "{{ params.out_dir or ('runs/airflow/' ~ run_id.replace(':', '').replace('+', '_')) }}"
    ),
}

TASKS = {
    "preprocess": """
# Download Food-101 if needed and check the stratified 90/10 split.
$PY -m src.data
""",
    "automl": """
$PY -m src.automl $AUTOML_ARGS --num-workers 2 \\
  --best-output "$OUT/artifacts/automl_best.json" --report "$OUT/reports/automl_results.md"
""",
    "train": """
# Baseline: frozen AutoML-winner backbone. Final: full fine-tune with the AutoML lr and wd.
$PY -m src.train --automl-config "$OUT/artifacts/automl_best.json" \\
  --lr 3e-4 --weight-decay 1e-4 --freeze-backbone $BASELINE_ARGS --num-workers 2 \\
  --version 0.1.0 --run-name baseline --output "$OUT/artifacts/baseline.pt"
$PY -m src.train --automl-config "$OUT/artifacts/automl_best.json" $FINAL_ARGS --num-workers 2 \\
  --version 1.0.0 --run-name final --output "$OUT/artifacts/model.pt"
""",
    "evaluate": """
# Validation, and the official test set once per model (the guard refuses a second scoring).
for NAME in baseline final; do
  CKPT="$OUT/artifacts/baseline.pt"
  [ "$NAME" = "final" ] && CKPT="$OUT/artifacts/model.pt"
  $PY -m src.evaluate --checkpoint "$CKPT" --name "$NAME" --splits val test $EVAL_ARGS \\
    --num-workers 2 --metrics-json "$OUT/reports/model_metrics.json" \\
    --metrics-md "$OUT/reports/model_metrics.md"
done
""",
    "register": """
$PY -m src.register --automl-json "$OUT/artifacts/automl_best.json" \\
  --metrics-json "$OUT/reports/model_metrics.json" --model-card "$OUT/MODEL_CARD.md"
""",
}

with DAG(
    dag_id="food101_training",
    description="Food-101: preprocess, AutoML, train, evaluate, register",
    schedule=None,
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=8),
    default_args={"owner": "nathan", "retries": 0},
    params={
        "mode": Param("quick", enum=["quick", "full"], description="quick smoke run or full run"),
        "out_dir": Param("", type="string", description="run directory; default per run"),
    },
    tags=["food101", "training"],
) as dag:
    tasks = {
        name: BashOperator(
            task_id=name,
            bash_command=PROLOGUE + script,
            cwd=str(PROJECT_DIR),
            env=ENV,
            append_env=True,
        )
        for name, script in TASKS.items()
    }
    for upstream, downstream in pairwise(TASKS):
        tasks[upstream] >> tasks[downstream]
