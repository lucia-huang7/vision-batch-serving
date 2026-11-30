"""Food-101 download, stratified train/validation split and data loaders."""

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import Food101

from src.preprocess import eval_transform, train_transform

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
SEED = 42
VAL_FRACTION = 0.1


def split_indices(labels, val_fraction=VAL_FRACTION, seed=SEED):
    generator = torch.Generator().manual_seed(seed)
    labels = torch.as_tensor(labels)
    train_indices, val_indices = [], []
    for label in labels.unique().tolist():
        indices = (labels == label).nonzero(as_tuple=True)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)]
        val_count = round(len(indices) * val_fraction)
        val_indices += indices[:val_count].tolist()
        train_indices += indices[val_count:].tolist()
    return sorted(train_indices), sorted(val_indices)


def load_datasets(root=DATA_DIR, download=True):
    train_full = Food101(root, split="train", transform=train_transform(), download=download)
    val_full = Food101(root, split="train", transform=eval_transform(), download=False)
    train_indices, val_indices = split_indices(train_full._labels)
    return Subset(train_full, train_indices), Subset(val_full, val_indices), train_full.classes


def load_test(root=DATA_DIR):
    return Food101(root, split="test", transform=eval_transform(), download=False)


def subsample(dataset, limit):
    if not limit or limit >= len(dataset):
        return dataset
    step = len(dataset) // limit
    return Subset(dataset, list(range(0, len(dataset), step))[:limit])


def make_loaders(batch_size=128, num_workers=4, limit=None, root=DATA_DIR):
    train_set, val_set, classes = load_datasets(root)
    train_set = subsample(train_set, limit)
    val_set = subsample(val_set, limit // 4 if limit else None)
    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, classes


if __name__ == "__main__":
    train_set, val_set, classes = load_datasets()
    print(f"train={len(train_set)} val={len(val_set)} classes={len(classes)}")
