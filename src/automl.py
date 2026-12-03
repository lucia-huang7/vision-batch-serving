"""Optuna search over backbone, learning rate and weight decay, logged to MLflow."""

import argparse
import json
import os
import time
from pathlib import Path

import mlflow
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from src.data import DATA_DIR, load_datasets, split_indices, subsample
from src.model import BACKBONES, build_model, get_device
from src.train import DEFAULT_TRACKING_URI, evaluate

EXPERIMENT_NAME = "food101-automl"
LR_RANGE = (1e-5, 1e-2)
WEIGHT_DECAY_RANGE = (1e-6, 1e-2)
TIMING_BATCH = 32


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--subset-fraction", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", default=str(DATA_DIR))
    parser.add_argument("--best-output", default="artifacts/automl_best.json")
    parser.add_argument("--report", default="reports/automl_results.md")
    return parser.parse_args()


def stratified_subset(dataset, labels, fraction, seed):
    """Class-balanced subset: reuse the stratified splitter and keep its held-out part."""
    _, picked = split_indices(labels, val_fraction=fraction, seed=seed)
    return Subset(dataset, picked)


def synchronize(device):
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).synchronize()


@torch.inference_mode()
def inference_ms_per_image(model, device, repeats=5):
    model.eval()
    batch = torch.randn(TIMING_BATCH, 3, 224, 224, device=device)
    model(batch)
    synchronize(device)
    start = time.perf_counter()
    for _ in range(repeats):
        model(batch)
    synchronize(device)
    return (time.perf_counter() - start) / (repeats * TIMING_BATCH) * 1000


def train_trial(params, loaders, epochs, device):
    train_loader, val_loader = loaders
    model = build_model(backbone=params["backbone"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs * len(train_loader))
    )
    use_amp = device.type in ("cuda", "xpu")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
    metrics = evaluate(model, val_loader, device)
    metrics["inference_ms_per_image"] = inference_ms_per_image(model, device)
    return metrics


def suggest(trial):
    return {
        "backbone": trial.suggest_categorical("backbone", sorted(BACKBONES)),
        "lr": trial.suggest_float("lr", *LR_RANGE, log=True),
        "weight_decay": trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
    }


def pick_winner(rows):
    """Highest validation top-1; ties go to the faster model."""
    return max(rows, key=lambda row: (row["val_top1"], -row["inference_ms_per_image"]))


def leaderboard_markdown(rows, winner, settings):
    ranked = sorted(rows, key=lambda row: row["val_top1"], reverse=True)
    lines = [
        "# AutoML Results",
        "",
        (
            f"Optuna TPE search, {len(rows)} trials. Each trial trains on a "
            f"{settings['subset_fraction']:.0%} class-balanced subset of the training split "
            f"for {settings['epochs']} epoch(s) and is scored on the validation split. "
            "All trials are logged to MLflow."
        ),
        "",
        "## Leaderboard",
        "",
        "| Rank | Trial | Backbone | LR | Weight decay | Val top-1 | Val macro-F1 | ms/image |",
        "| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(ranked, start=1):
        lines.append(
            f"| {rank} | {row['trial']} | {row['backbone']} | {row['lr']:.2e} | "
            f"{row['weight_decay']:.2e} | {row['val_top1']:.4f} | {row['val_macro_f1']:.4f} | "
            f"{row['inference_ms_per_image']:.2f} |"
        )
    by_backbone = {}
    for row in rows:
        best = by_backbone.get(row["backbone"])
        if best is None or row["val_top1"] > best["val_top1"]:
            by_backbone[row["backbone"]] = row
    lines += [
        "",
        "## Best trial per backbone",
        "",
        "| Backbone | Val top-1 | ms/image |",
        "| :--- | ---: | ---: |",
    ]
    for name, row in sorted(by_backbone.items(), key=lambda item: -item[1]["val_top1"]):
        lines.append(f"| {name} | {row['val_top1']:.4f} | {row['inference_ms_per_image']:.2f} |")
    lines += [
        "",
        "## Chosen algorithm",
        "",
        (
            f"**{winner['backbone']}** (trial {winner['trial']}, learning rate "
            f"{winner['lr']:.2e}, weight decay {winner['weight_decay']:.2e})."
        ),
        "",
        (
            f"Reason: highest validation top-1 of all trials ({winner['val_top1']:.4f}), "
            f"at {winner['inference_ms_per_image']:.2f} ms per image on the search hardware. "
            "The final model fine-tunes this backbone with these hyperparameters."
        ),
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    device = get_device()
    train_set, val_set, _ = load_datasets(args.data_dir)
    labels = [train_set.dataset._labels[i] for i in train_set.indices]
    train_subset = stratified_subset(train_set, labels, args.subset_fraction, args.seed)
    val_set = subsample(val_set, args.val_limit)
    pin_memory = device.type == "cuda"
    loaders = (
        DataLoader(
            train_subset,
            args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        ),
        DataLoader(
            val_set,
            args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
        ),
    )
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)
    rows = []

    def objective(trial):
        params = suggest(trial)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(
                {**params, "epochs": args.epochs, "subset_fraction": args.subset_fraction}
            )
            metrics = train_trial(params, loaders, args.epochs, device)
            mlflow.log_metrics(metrics)
        rows.append({"trial": trial.number, **params, **metrics})
        return metrics["val_top1"]

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    # Guarantee every backbone is tried once before TPE takes over.
    for name in sorted(BACKBONES):
        study.enqueue_trial({"backbone": name, "lr": 3e-4, "weight_decay": 1e-4})
    with mlflow.start_run(run_name="automl-search"):
        mlflow.log_params({"trials": args.trials, "seed": args.seed})
        study.optimize(objective, n_trials=args.trials)
        winner = pick_winner(rows)
        mlflow.log_metric("best_val_top1", winner["val_top1"])
        mlflow.set_tag("winner_backbone", winner["backbone"])
        settings = {"subset_fraction": args.subset_fraction, "epochs": args.epochs}
        report = leaderboard_markdown(rows, winner, settings)
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
        Path(args.best_output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.best_output).write_text(json.dumps(winner, indent=2), encoding="utf-8")
        mlflow.log_artifact(args.report)
        mlflow.log_artifact(args.best_output)
    print(f"winner: {winner['backbone']} val_top1={winner['val_top1']:.4f}")


if __name__ == "__main__":
    main()
