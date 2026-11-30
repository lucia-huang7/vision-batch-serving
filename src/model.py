"""ResNet-18 construction, checkpoint handling and device selection."""

import os
from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

NUM_CLASSES = 101
DEFAULT_MODEL_PATH = "artifacts/model.pt"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(num_classes=NUM_CLASSES, pretrained=True):
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_checkpoint(model, classes, path, version):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state_dict = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
    torch.save({"state_dict": state_dict, "classes": list(classes), "version": version}, path)


def load_model(path=None, device=None):
    device = device or get_device()
    path = Path(path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu")
        classes = checkpoint["classes"]
        version = checkpoint["version"]
        model = build_model(len(classes), pretrained=False)
        model.load_state_dict(checkpoint["state_dict"])
    else:
        pretrained = os.environ.get("PLACEHOLDER_PRETRAINED", "1") == "1"
        classes = [f"class_{index:03d}" for index in range(NUM_CLASSES)]
        version = "placeholder"
        model = build_model(NUM_CLASSES, pretrained=pretrained)
    return model.to(device).eval(), classes, version
