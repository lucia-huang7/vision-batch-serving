"""ResNet-18 construction, checkpoint handling and device selection."""

import os
from pathlib import Path

import torch
from torch import nn
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    ResNet18_Weights,
    efficientnet_b0,
    mobilenet_v3_large,
    resnet18,
)

NUM_CLASSES = 101
DEFAULT_BACKBONE = "resnet18"
# name -> (constructor, pretrained weights, attribute path of the classification layer)
BACKBONES = {
    "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1, "fc"),
    "mobilenet_v3_large": (
        mobilenet_v3_large,
        MobileNet_V3_Large_Weights.IMAGENET1K_V1,
        "classifier.3",
    ),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, "classifier.1"),
}
DEFAULT_MODEL_PATH = "artifacts/model.pt"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def head_name(backbone):
    return BACKBONES[backbone][2]


def build_model(num_classes=NUM_CLASSES, pretrained=True, backbone=DEFAULT_BACKBONE):
    constructor, weights, head = BACKBONES[backbone]
    model = constructor(weights=weights if pretrained else None)
    parent_path, _, attribute = head.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    old = getattr(parent, attribute) if not attribute.isdigit() else parent[int(attribute)]
    new = nn.Linear(old.in_features, num_classes)
    if attribute.isdigit():
        parent[int(attribute)] = new
    else:
        setattr(parent, attribute, new)
    return model


def save_checkpoint(model, classes, path, version, backbone=DEFAULT_BACKBONE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state_dict = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    torch.save(
        {
            "state_dict": state_dict,
            "classes": list(classes),
            "version": version,
            "backbone": backbone,
        },
        path,
    )


def resolve_registry_checkpoint(uri):
    """Download the checkpoint behind a registry URI such as models:/food101-classifier@champion."""
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db"))
    local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri))
    if local.is_dir():
        files = sorted(local.glob("*.pt"))
        if not files:
            raise FileNotFoundError(f"no .pt checkpoint under {uri}")
        local = files[0]
    return local


def load_model(path=None, device=None):
    device = device or get_device()
    if path is None and os.environ.get("MODEL_URI"):
        path = resolve_registry_checkpoint(os.environ["MODEL_URI"])
    path = Path(path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu")
        classes = checkpoint["classes"]
        version = checkpoint["version"]
        backbone = checkpoint.get("backbone", DEFAULT_BACKBONE)
        model = build_model(len(classes), pretrained=False, backbone=backbone)
        model.load_state_dict(checkpoint["state_dict"])
    else:
        pretrained = os.environ.get("PLACEHOLDER_PRETRAINED", "1") == "1"
        classes = [f"class_{index:03d}" for index in range(NUM_CLASSES)]
        version = "placeholder"
        model = build_model(NUM_CLASSES, pretrained=pretrained)
    return model.to(device).eval(), classes, version
