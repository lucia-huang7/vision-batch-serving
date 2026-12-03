"""Fine-tuning entry point with MLflow logging for the baseline and final model."""

import argparse
import json
import os
from pathlib import Path

import mlflow
import torch
from sklearn.metrics import f1_score
from torch import nn

from src.data import make_loaders
from src.model import (
    BACKBONES,
    DEFAULT_BACKBONE,
    build_model,
    get_device,
    head_name,
    save_checkpoint,
)

EXPERIMENT_NAME = "food101"
DEFAULT_TRACKING_URI = "sqlite:///mlruns/mlflow.db"


AUTOML_KEYS = ("backbone", "lr", "weight_decay")


def load_automl_config(path):
    """Read the AutoML winner (backbone, lr, weight_decay) written by src.automl."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key: config[key] for key in AUTOML_KEYS}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--automl-config",
        default=None,
        help="JSON from src.automl; sets backbone, lr and weight decay (flags still override)",
    )
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, choices=sorted(BACKBONES))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--run-name", default="final")
    parser.add_argument("--output", default="artifacts/model.pt")
    known, _ = parser.parse_known_args(argv)
    if known.automl_config:
        parser.set_defaults(**load_automl_config(known.automl_config))
    return parser.parse_args(argv)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        predictions += logits.argmax(dim=1).cpu().tolist()
        targets += labels.tolist()
    correct = sum(prediction == target for prediction, target in zip(predictions, targets))
    return {
        "val_top1": correct / len(targets),
        "val_macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
    }


def main():
    args = parse_args()
    device = get_device()
    use_amp = device.type in ("cuda", "xpu")
    train_loader, val_loader, classes = make_loaders(args.batch_size, args.num_workers, args.limit)
    model = build_model(len(classes), backbone=args.backbone).to(device)
    if args.freeze_backbone:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith(head_name(args.backbone) + ".")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs * len(train_loader))
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params(vars(args))
        mlflow.set_tag("semver", args.version)
        best_top1 = -1.0
        step = 0
        for epoch in range(args.epochs):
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
                step += 1
                if step % 20 == 0:
                    mlflow.log_metric("train_loss", loss.item(), step=step)
            metrics = evaluate(model, val_loader, device)
            mlflow.log_metrics(metrics, step=epoch + 1)
            print(f"epoch={epoch + 1} loss={loss.item():.4f} {metrics}")
            if metrics["val_top1"] > best_top1:
                best_top1 = metrics["val_top1"]
                save_checkpoint(model, classes, args.output, args.version, args.backbone)
        mlflow.log_metric("best_val_top1", best_top1)
        mlflow.log_artifact(args.output)


if __name__ == "__main__":
    main()
