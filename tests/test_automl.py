"""Tests for the multi-backbone model builder and the AutoML helpers."""

import json

import pytest
import torch

from src.automl import leaderboard_markdown, pick_winner, stratified_subset
from src.model import BACKBONES, build_model, head_name, load_model, save_checkpoint
from src.train import parse_args


@pytest.mark.parametrize("backbone", sorted(BACKBONES))
def test_backbones_output_101_classes(backbone):
    model = build_model(pretrained=False, backbone=backbone).eval()
    assert model(torch.randn(2, 3, 224, 224)).shape == (2, 101)
    assert any(name.startswith(head_name(backbone) + ".") for name, _ in model.named_parameters())


@pytest.mark.parametrize("backbone", sorted(BACKBONES))
def test_checkpoint_round_trip_keeps_backbone(tmp_path, backbone):
    model = build_model(pretrained=False, backbone=backbone)
    path = tmp_path / "model.pt"
    save_checkpoint(model, [f"c{i}" for i in range(101)], path, "0.1.0", backbone)
    loaded, classes, version = load_model(path, torch.device("cpu"))
    assert version == "0.1.0" and len(classes) == 101
    assert type(loaded) is type(model)


def test_stratified_subset_is_balanced():
    labels = [label for label in range(10) for _ in range(100)]
    subset = stratified_subset(list(range(len(labels))), labels, 0.1, seed=42)
    picked = [labels[i] for i in subset.indices]
    assert len(picked) == 100
    assert all(picked.count(label) == 10 for label in range(10))


def rows():
    return [
        {
            "trial": 0,
            "backbone": "resnet18",
            "lr": 3e-4,
            "weight_decay": 1e-4,
            "val_top1": 0.50,
            "val_macro_f1": 0.48,
            "inference_ms_per_image": 1.0,
        },
        {
            "trial": 1,
            "backbone": "efficientnet_b0",
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "val_top1": 0.60,
            "val_macro_f1": 0.58,
            "inference_ms_per_image": 2.0,
        },
        {
            "trial": 2,
            "backbone": "mobilenet_v3_large",
            "lr": 1e-3,
            "weight_decay": 1e-5,
            "val_top1": 0.60,
            "val_macro_f1": 0.57,
            "inference_ms_per_image": 1.5,
        },
    ]


def test_pick_winner_breaks_ties_by_speed():
    assert pick_winner(rows())["backbone"] == "mobilenet_v3_large"


def test_leaderboard_names_winner():
    report = leaderboard_markdown(
        rows(), pick_winner(rows()), {"subset_fraction": 0.1, "epochs": 2}
    )
    assert "## Chosen algorithm" in report
    assert "**mobilenet_v3_large**" in report
    assert report.count("| resnet18 |") >= 1


def test_train_args_default_to_automl_winner(tmp_path):
    config = tmp_path / "best.json"
    config.write_text(
        json.dumps({"backbone": "efficientnet_b0", "lr": 0.002, "weight_decay": 0.0003, "trial": 7})
    )
    args = parse_args(["--automl-config", str(config)])
    assert (args.backbone, args.lr, args.weight_decay) == ("efficientnet_b0", 0.002, 0.0003)
    overridden = parse_args(["--automl-config", str(config), "--lr", "0.1"])
    assert overridden.lr == 0.1 and overridden.backbone == "efficientnet_b0"


def test_train_args_without_config_keep_defaults():
    args = parse_args([])
    assert (args.backbone, args.lr, args.epochs) == ("resnet18", 3e-4, 5)
