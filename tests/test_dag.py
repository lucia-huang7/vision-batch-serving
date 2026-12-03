"""Structure checks for the Airflow DAG; skipped where Airflow is not installed."""

from itertools import pairwise

import pytest

pytest.importorskip("airflow")

from dags.food101_training import dag

ORDER = ["preprocess", "automl", "train", "evaluate", "register"]


def test_dag_has_the_five_stages_in_order():
    assert [task.task_id for task in dag.topological_sort()] == ORDER
    for upstream, downstream in pairwise(ORDER):
        assert dag.get_task(upstream).downstream_task_ids == {downstream}


def test_dag_is_manual_with_a_quick_default():
    assert dag.schedule is None
    assert dag.params["mode"] == "quick"
    assert dag.params["out_dir"] == ""
