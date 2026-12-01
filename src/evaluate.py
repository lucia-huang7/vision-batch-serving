"""Score a checkpoint on the validation split and, once, on the official test set."""

import argparse
import json
import os
from pathlib import Path

import mlflow
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data import DATA_DIR, load_datasets, load_test
from src.model import get_device, load_model
from src.train import DEFAULT_TRACKING_URI

EXPERIMENT_NAME = "food101-evaluation"
METRICS_JSON = "reports/model_metrics.json"
METRICS_MD = "reports/model_metrics.md"


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", required=True, help="row label, e.g. baseline or final")
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val"])
    parser.add_argument("--force", action="store_true", help="allow re-scoring the test set")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only for quick checks")
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--metrics-json", default=METRICS_JSON)
    parser.add_argument("--metrics-md", default=METRICS_MD)
    return parser.parse_args(argv)


@torch.inference_mode()
def score(model, loader, device):
    """Top-1 accuracy and macro-F1 over every batch of the loader."""
    model.eval()
    predictions, targets = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        predictions += logits.argmax(dim=1).cpu().tolist()
        targets += labels.tolist()
    correct = sum(prediction == target for prediction, target in zip(predictions, targets))
    return {
        "top1": correct / len(targets),
        "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        "images": len(targets),
    }


def load_results(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def check_test_allowed(results, name, splits, force):
    if "test" in splits and "test" in results.get(name, {}) and not force:
        raise SystemExit(
            f"test metrics for '{name}' already exist; the test set is scored once "
            "(pass --force to override)"
        )


def metrics_markdown(results):
    def cell(entry, split, key):
        value = entry.get(split, {}).get(key)
        return "n/a" if value is None else f"{value:.4f}"

    lines = [
        "# Model Metrics",
        "",
        (
            "Validation is the 10% class-balanced hold-out of the training split (7,575 images). "
            "Test is the official Food-101 test set (25,250 images), scored once per model."
        ),
        "",
        "| Model | Version | Backbone | Val top-1 | Val macro-F1 | Test top-1 | Test macro-F1 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for name, entry in results.items():
        lines.append(
            f"| {name} | {entry['version']} | {entry['backbone']} | "
            f"{cell(entry, 'val', 'top1')} | {cell(entry, 'val', 'macro_f1')} | "
            f"{cell(entry, 'test', 'top1')} | {cell(entry, 'test', 'macro_f1')} |"
        )
    lines.append("")
    return "\n".join(lines)


def make_loader(dataset, args, device):
    if args.limit:
        step = max(1, len(dataset) // args.limit)
        dataset = torch.utils.data.Subset(dataset, list(range(0, len(dataset), step))[: args.limit])
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )


def main(argv=None):
    args = parse_args(argv)
    results = load_results(args.metrics_json)
    check_test_allowed(results, args.name, args.splits, args.force)
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model, _, version = load_model(args.checkpoint, device)
    entry = results.get(args.name, {})
    entry.update(version=version, backbone=checkpoint.get("backbone", "resnet18"))
    for split in args.splits:
        if split == "val":
            dataset = load_datasets(args.data_dir, download=False)[1]
        else:
            dataset = load_test(args.data_dir)
        entry[split] = score(model, make_loader(dataset, args, device), device)
        print(f"{args.name} {split}: {entry[split]}")
    results[args.name] = entry
    Path(args.metrics_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.metrics_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    Path(args.metrics_md).write_text(metrics_markdown(results), encoding="utf-8")
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"eval-{args.name}"):
        mlflow.log_params({"name": args.name, "version": version, "backbone": entry["backbone"]})
        for split in args.splits:
            mlflow.log_metrics({f"{split}_{key}": value for key, value in entry[split].items()})
        mlflow.log_artifact(args.metrics_md)


if __name__ == "__main__":
    main()
