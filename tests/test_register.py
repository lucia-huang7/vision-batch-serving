"""Tests for model registration, the champion alias, the model card and registry loading."""

import json

import mlflow
import pytest
from mlflow import MlflowClient

from src.model import resolve_registry_checkpoint
from src.register import CHAMPION_ALIAS, MODEL_NAME, main, semver_key
from src.train import EXPERIMENT_NAME


@pytest.fixture
def tracked(tmp_path, monkeypatch):
    """Tracking store with a finished baseline run and a finished final run."""
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    for run_name, semver, checkpoint, top1 in [
        ("baseline", "0.1.0", "baseline.pt", 0.40),
        ("final", "1.0.0", "model.pt", 0.82),
    ]:
        weights = tmp_path / checkpoint
        weights.write_bytes(run_name.encode())
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({"output": f"artifacts/{checkpoint}", "backbone": "resnet18"})
            mlflow.set_tag("semver", semver)
            mlflow.log_metric("best_val_top1", top1)
            mlflow.log_artifact(str(weights))
    metrics = {
        "baseline": {"version": "0.1.0", "val": {"top1": 0.4, "macro_f1": 0.38}},
        "final": {
            "version": "1.0.0",
            "val": {"top1": 0.82, "macro_f1": 0.81},
            "test": {"top1": 0.86, "macro_f1": 0.85},
        },
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    automl = {"trial": 3, "backbone": "resnet18", "lr": 1e-3, "weight_decay": 1e-5}
    (tmp_path / "automl.json").write_text(json.dumps(automl), encoding="utf-8")
    return tmp_path


def register(tmp_path):
    main(
        [
            "--automl-json",
            str(tmp_path / "automl.json"),
            "--metrics-json",
            str(tmp_path / "metrics.json"),
            "--model-card",
            str(tmp_path / "CARD.md"),
        ]
    )


def test_semver_ordering_is_numeric():
    assert semver_key("1.10.0") > semver_key("1.9.0")
    assert semver_key("1.0.0") > semver_key("0.1.0")


def test_registers_both_versions_and_champion_points_to_final(tracked):
    register(tracked)
    client = MlflowClient()
    versions = {v.tags["semver"]: v for v in client.search_model_versions(f"name = '{MODEL_NAME}'")}
    assert set(versions) == {"0.1.0", "1.0.0"}
    champion = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert champion.tags["semver"] == "1.0.0"


def test_registering_twice_does_not_duplicate_versions(tracked):
    register(tracked)
    register(tracked)
    assert len(MlflowClient().search_model_versions(f"name = '{MODEL_NAME}'")) == 2


def test_model_card_lists_metrics_and_champion(tracked):
    register(tracked)
    card = (tracked / "CARD.md").read_text(encoding="utf-8")
    assert "version **1.0.0**" in card
    assert "0.8600" in card
    assert "| 2 | 1.0.0 | resnet18 | 0.8200 | champion |" in card


def test_registry_uri_resolves_to_the_champion_checkpoint(tracked):
    register(tracked)
    path = resolve_registry_checkpoint(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    assert path.name == "model.pt"
    assert path.read_bytes() == b"final"
