"""Tests for scoring, the test-set-once guard and the metrics table."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import check_test_allowed, metrics_markdown, score


class FixedModel(nn.Module):
    """Predicts the class given by the first feature of each input."""

    def forward(self, images):
        return nn.functional.one_hot(images[:, 0, 0, 0].long(), 3).float()


def loader(feature_classes, labels):
    inputs = torch.zeros(len(labels), 3, 1, 1)
    inputs[:, 0] = torch.tensor(feature_classes, dtype=torch.float).view(-1, 1, 1)
    return DataLoader(TensorDataset(inputs, torch.tensor(labels)), batch_size=2)


def test_score_top1_and_macro_f1():
    result = score(FixedModel(), loader([0, 1, 2, 0], [0, 1, 2, 0]), torch.device("cpu"))
    assert result == {"top1": 1.0, "macro_f1": 1.0, "images": 4}
    wrong = score(FixedModel(), loader([0, 0, 0, 0], [0, 1, 2, 0]), torch.device("cpu"))
    assert wrong["top1"] == 0.5
    assert wrong["macro_f1"] < 0.5


def test_test_set_is_scored_once():
    results = {"final": {"test": {"top1": 0.7}}}
    with pytest.raises(SystemExit):
        check_test_allowed(results, "final", ["test"], force=False)
    check_test_allowed(results, "final", ["test"], force=True)
    check_test_allowed(results, "final", ["val"], force=False)
    check_test_allowed(results, "baseline", ["test"], force=False)


def test_metrics_table_marks_missing_test_scores():
    results = {
        "baseline": {
            "version": "0.1.0",
            "backbone": "resnet18",
            "val": {"top1": 0.5, "macro_f1": 0.4},
        },
        "final": {
            "version": "1.0.0",
            "backbone": "resnet18",
            "val": {"top1": 0.75, "macro_f1": 0.7},
            "test": {"top1": 0.72, "macro_f1": 0.69},
        },
    }
    table = metrics_markdown(results)
    assert "| baseline | 0.1.0 | resnet18 | 0.5000 | 0.4000 | n/a | n/a |" in table
    assert "| final | 1.0.0 | resnet18 | 0.7500 | 0.7000 | 0.7200 | 0.6900 |" in table
