"""Register the baseline and final checkpoints in MLflow, point `champion` at the best one,
and write the model card."""

import argparse
import json
import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from src.train import DEFAULT_TRACKING_URI, EXPERIMENT_NAME

MODEL_NAME = "food101-classifier"
CHAMPION_ALIAS = "champion"
AUTOML_JSON = "artifacts/automl_best.json"
METRICS_JSON = "reports/model_metrics.json"
MODEL_CARD = "MODEL_CARD.md"


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["baseline", "final"], help="MLflow run names")
    parser.add_argument("--name", default=MODEL_NAME)
    parser.add_argument("--automl-json", default=AUTOML_JSON)
    parser.add_argument("--metrics-json", default=METRICS_JSON)
    parser.add_argument("--model-card", default=MODEL_CARD)
    return parser.parse_args(argv)


def semver_key(version):
    return tuple(int(part) for part in version.split("."))


def find_run(client, run_name):
    """Most recent finished training run with this name."""
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise SystemExit(f"MLflow experiment '{EXPERIMENT_NAME}' not found; train first")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.run_name = '{run_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise SystemExit(f"no finished run named '{run_name}' in '{EXPERIMENT_NAME}'")
    return runs[0]


def register_run(client, name, run):
    """Create a model version for the run's checkpoint; skip it if its semver is registered."""
    semver = run.data.tags["semver"]
    for existing in client.search_model_versions(f"name = '{name}'"):
        if existing.tags.get("semver") == semver:
            return existing
    top1 = run.data.metrics.get("best_val_top1")
    return client.create_model_version(
        name,
        # The run's artifact folder, not the file: MLflow cannot download a single local file
        # source on Linux. The folder holds only this run's checkpoint.
        source=run.info.artifact_uri,
        run_id=run.info.run_id,
        tags={
            "semver": semver,
            "run_name": run.data.tags.get("mlflow.runName", ""),
            "backbone": run.data.params["backbone"],
            "best_val_top1": "" if top1 is None else f"{top1:.4f}",
        },
        description=f"{run.data.params['backbone']} fine-tuned on Food-101, version {semver}.",
    )


def set_champion(client, name):
    """Point the champion alias at the highest semver."""
    versions = client.search_model_versions(f"name = '{name}'")
    best = max(versions, key=lambda version: semver_key(version.tags["semver"]))
    client.set_registered_model_alias(name, CHAMPION_ALIAS, best.version)
    return best


def model_card_markdown(name, champion, versions, automl, metrics):
    final = metrics.get("final", {})

    def cell(entry, split, key):
        value = entry.get(split, {}).get(key)
        return "n/a" if value is None else f"{value:.4f}"

    lines = [
        f"# Model Card: {name}",
        "",
        "## Overview",
        "",
        (
            f"Food image classifier for the 101 Food-101 categories. The registry alias "
            f"`{CHAMPION_ALIAS}` points to version **{champion.tags['semver']}** "
            f"(`{champion.tags['backbone']}`). The API returns the top three categories with "
            "their scores and reports the model version in every response."
        ),
        "",
        "## Intended use",
        "",
        (
            "Classify one photo of a dish into a Food-101 category. It is a course-project "
            "model: not for dietary, allergen or medical decisions, and it has not been "
            "evaluated on images outside Food-101 such as other cuisines, menus or packaged food."
        ),
        "",
        "## Training data",
        "",
        (
            "Food-101: 101 classes, 1,000 images each. The official training set is split 90/10 "
            "by class with seed 42 (68,175 train, 7,575 validation). The official test set "
            "(25,250 images) is scored once per model."
        ),
        "",
        "## Training procedure",
        "",
        (
            f"AutoML (Optuna TPE) searched backbone, learning rate and weight decay and chose "
            f"**{automl['backbone']}** (trial {automl['trial']}, learning rate "
            f"{automl['lr']:.2e}, weight decay {automl['weight_decay']:.2e}). The leaderboard is "
            "in `reports/automl_results.md`."
        ),
        "",
        "- Baseline 0.1.0: frozen backbone, new classification head only, 1 epoch.",
        (
            "- Final 1.0.0: full fine-tune, 5 epochs, AdamW, cosine schedule, mixed precision, "
            "batch size 128."
        ),
        (
            "- Augmentation: RandomResizedCrop 224 and horizontal flip. Evaluation and serving "
            "use Resize 256, CenterCrop 224 and ImageNet normalization."
        ),
        "",
        "## Evaluation",
        "",
        "| Version | Model | Val top-1 | Val macro-F1 | Test top-1 | Test macro-F1 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for entry_name, entry in metrics.items():
        lines.append(
            f"| {entry['version']} | {entry_name} | {cell(entry, 'val', 'top1')} | "
            f"{cell(entry, 'val', 'macro_f1')} | {cell(entry, 'test', 'top1')} | "
            f"{cell(entry, 'test', 'macro_f1')} |"
        )
    lines += [
        "",
        "## Registered versions",
        "",
        "| Version | semver | Backbone | Best val top-1 | Alias |",
        "| ---: | :--- | :--- | ---: | :--- |",
    ]
    for version in sorted(versions, key=lambda v: semver_key(v.tags["semver"])):
        alias = CHAMPION_ALIAS if version.version == champion.version else ""
        lines.append(
            f"| {version.version} | {version.tags['semver']} | {version.tags['backbone']} | "
            f"{version.tags.get('best_val_top1') or 'n/a'} | {alias} |"
        )
    lines += [
        "",
        "## Limitations",
        "",
        (
            "- Accuracy drops on images that differ from the clean Food-101 photos; the "
            "monitoring work measures this with brightness, blur and compression changes."
        ),
        (
            "- Several Food-101 classes look alike (for example steak types and pasta dishes), "
            "so top-1 errors cluster there."
        ),
        "- Food-101 has noisy training labels by design; the test labels are clean.",
        (
            f"- The headline numbers are for version {final.get('version', 'n/a')} on one "
            "training run; runs are not seeded, so retraining gives slightly different scores."
        ),
        "",
    ]
    return "\n".join(lines)


def main(argv=None):
    args = parse_args(argv)
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()
    if not client.search_registered_models(f"name = '{args.name}'"):
        client.create_registered_model(args.name, description="Food-101 image classifier.")
    for run_name in args.runs:
        version = register_run(client, args.name, find_run(client, run_name))
        print(
            f"{run_name}: {args.name} version {version.version} (semver {version.tags['semver']})"
        )
    champion = set_champion(client, args.name)
    print(f"{CHAMPION_ALIAS} -> version {champion.version} (semver {champion.tags['semver']})")
    versions = client.search_model_versions(f"name = '{args.name}'")
    automl = json.loads(Path(args.automl_json).read_text(encoding="utf-8"))
    metrics = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
    card = model_card_markdown(args.name, champion, versions, automl, metrics)
    Path(args.model_card).write_text(card, encoding="utf-8")
    print(f"wrote {args.model_card}")


if __name__ == "__main__":
    main()
