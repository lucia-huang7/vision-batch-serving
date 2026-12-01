"""Food-101 EDA that writes per-image statistics, figures, validation rules and the drift baseline."""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from torchvision.datasets import Food101

from src.data import DATA_DIR, SEED, split_indices
from src.image_stats import QUALITY_METRICS, measure, psi
from src.preprocess import IMAGE_SIZE

REPORT_DIR = Path("reports/eda")
STATS_PATH = Path("artifacts/eda/image_stats.csv")
SPLIT_COLORS = {"train": "#1f5f8b", "val": "#2a7f62", "test": "#b06a1b"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DATA_DIR))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--reuse-stats", action="store_true")
    return parser.parse_args()


def list_images(root):
    train = Food101(root, split="train", download=False)
    test = Food101(root, split="test", download=False)
    train_indices, val_indices = split_indices(train._labels)
    split_of = dict.fromkeys(train_indices, "train") | dict.fromkeys(val_indices, "val")
    records = [
        (split_of[index], str(path), label)
        for index, (path, label) in enumerate(zip(train._image_files, train._labels))
    ]
    records += [("test", str(path), label) for path, label in zip(test._image_files, test._labels)]
    return records, train.classes


def subsample(records, limit):
    if not limit:
        return records
    frame = pd.DataFrame(records, columns=["split", "path", "label"])
    picked = [
        group.sample(min(limit, len(group)), random_state=SEED)
        for _, group in frame.groupby("split")
    ]
    return list(pd.concat(picked).itertuples(index=False, name=None))


def describe(record):
    split, path, label = record
    with Image.open(path) as image:
        width, height = image.size
        mode = image.mode
        stats = measure(image)
    return {
        "split": split,
        "path": path,
        "label": label,
        "width": width,
        "height": height,
        "mode": mode,
        "file_kb": Path(path).stat().st_size / 1024,
        **stats,
    }


def compute_stats(records, workers):
    with Pool(workers) as pool:
        rows = pool.map(describe, records, chunksize=64)
    frame = pd.DataFrame(rows)
    frame["aspect_ratio"] = frame["width"] / frame["height"]
    frame["min_side"] = frame[["width", "height"]].min(axis=1)
    return frame


def plot_overview(frame, path):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle("Food-101 Dataset Overview", fontsize=14, fontweight="bold")
    per_class = frame.groupby(["split", "label"]).size().groupby("split").agg(["min", "max"])
    per_class = per_class.reindex([split for split in SPLIT_COLORS if split in per_class.index])
    bars = axes[0, 0].bar(
        per_class.index,
        per_class["max"],
        color=[SPLIT_COLORS[split] for split in per_class.index],
    )
    for bar, (_, row) in zip(bars, per_class.iterrows()):
        label = f"{row['max']}" if row["min"] == row["max"] else f"{row['min']} to {row['max']}"
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2, bar.get_height(), label, ha="center", va="bottom"
        )
    axes[0, 0].set_title(f"Images per Class ({frame['label'].nunique()} classes)")
    axes[0, 0].set_ylabel("Images in each class")
    sides = np.sort(frame[["width", "height"]].to_numpy(), axis=1)
    bins = np.linspace(sides.min(), sides.max(), 40)
    axes[0, 1].hist(sides[:, 0], bins=bins, color="#1f5f8b", alpha=0.7, label="shorter side")
    axes[0, 1].hist(sides[:, 1], bins=bins, color="#b06a1b", alpha=0.7, label="longer side")
    axes[0, 1].axvline(IMAGE_SIZE, color="#1c2430", linestyle="--", label="224 px crop")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Image Side Lengths (log count)")
    axes[0, 1].set_xlabel("Pixels")
    axes[0, 1].legend()
    axes[0, 2].hist(frame["aspect_ratio"].clip(0.3, 3), bins=50, color="#1f5f8b")
    axes[0, 2].set_title("Aspect Ratio (width / height)")
    for axis, metric, log in (
        (axes[1, 0], "brightness", False),
        (axes[1, 1], "contrast", False),
        (axes[1, 2], "sharpness", True),
    ):
        for split, color in SPLIT_COLORS.items():
            values = frame.loc[frame["split"] == split, metric]
            if log:
                values = np.log10(values.clip(lower=1e-3))
            axis.hist(values, bins=50, density=True, alpha=0.5, color=color, label=split)
        axis.set_title(f"{metric.title()} by Split" + (" (log10)" if log else ""))
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_correlation(frame, path):
    columns = ["width", "height", "aspect_ratio", "file_kb", "brightness", "contrast", "sharpness"]
    matrix = frame[columns].corr(method="spearman")
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    axis.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    axis.set_yticks(range(len(columns)), columns)
    for i in range(len(columns)):
        for j in range(len(columns)):
            axis.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("Spearman Correlation of Image Features")
    fig.colorbar(image, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_class_brightness(frame, classes, path):
    medians = frame.groupby("label")["brightness"].median().sort_values()
    picked = pd.concat([medians.head(10), medians.tail(10)])
    fig, axis = plt.subplots(figsize=(10, 6))
    colors = ["#1f5f8b"] * 10 + ["#b06a1b"] * 10
    axis.barh([classes[label] for label in picked.index], picked.values, color=colors)
    axis.set_title("Median Brightness: 10 Darkest and 10 Brightest Classes")
    axis.set_xlabel("Median grayscale brightness")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def show_grid(rows, titles, path, suptitle):
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(2.2 * len(rows[0]), 2.4 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(rows):
        for c, (image_path, caption) in enumerate(row):
            with Image.open(image_path) as image:
                axes[r, c].imshow(image.convert("RGB"))
            axes[r, c].set_title(caption, fontsize=7)
            axes[r, c].axis("off")
        axes[r, 0].text(
            -0.1,
            0.5,
            titles[r],
            transform=axes[r, 0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    fig.suptitle(suptitle, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_samples(frame, classes, path):
    rng = np.random.default_rng(SEED)
    train = frame[frame["split"] == "train"]
    labels = rng.choice(
        train["label"].unique(), size=min(32, train["label"].nunique()), replace=False
    )
    picks = [
        train[train["label"] == label].sample(1, random_state=SEED).iloc[0] for label in labels
    ]
    cells = [(row["path"], classes[row["label"]].replace("_", " ")) for row in picks]
    rows = [cells[i : i + 8] for i in range(0, len(cells), 8) if len(cells[i : i + 8]) == 8] or [
        cells
    ]
    show_grid(rows, [""] * len(rows), path, "Sample Training Images")


def plot_extremes(frame, path):
    val = frame[frame["split"] == "val"]
    count = min(6, len(val))
    groups = [
        ("Darkest", val.nsmallest(count, "brightness"), "brightness"),
        ("Brightest", val.nlargest(count, "brightness"), "brightness"),
        ("Blurriest", val.nsmallest(count, "sharpness"), "sharpness"),
        ("Sharpest", val.nlargest(count, "sharpness"), "sharpness"),
    ]
    rows = [
        [(row["path"], f"{metric} {row[metric]:.0f}") for _, row in picked.iterrows()]
        for _, picked, metric in groups
    ]
    show_grid(rows, [name for name, _, _ in groups], path, "Validation Quality Outliers")


def split_psi(frame):
    train = frame[frame["split"] == "train"]
    rows = []
    for split in ("val", "test"):
        current = frame[frame["split"] == split]
        rows.append(
            {"comparison": f"train vs {split}"}
            | {metric: round(psi(train[metric], current[metric]), 4) for metric in QUALITY_METRICS}
        )
    return pd.DataFrame(rows)


def validation_rules(frame):
    val = frame[frame["split"] == "val"]
    ranges = {
        metric: [
            round(float(val[metric].quantile(0.01)), 3),
            round(float(val[metric].quantile(0.99)), 3),
        ]
        for metric in QUALITY_METRICS
    }
    return {
        "reference": "clean validation split",
        "reference_size": len(val),
        "allowed_modes": sorted(frame["mode"].unique().tolist()),
        "min_side_px": int(frame["min_side"].min()),
        "max_side_px": int(frame[["width", "height"]].max().max()),
        "aspect_ratio": [
            round(float(frame["aspect_ratio"].quantile(0.005)), 3),
            round(float(frame["aspect_ratio"].quantile(0.995)), 3),
        ],
        "quality_ranges_p1_p99": ranges,
        "psi_bands": {"stable": 0.1, "alarm": 0.25},
    }


def write_summary(frame, classes, psi_table, rules, path):
    split_counts = frame["split"].value_counts().reindex(["train", "val", "test"]).fillna(0)
    per_class = frame.groupby(["split", "label"]).size().groupby("split").agg(["min", "max"])
    below_crop = (frame["min_side"] < IMAGE_SIZE).mean()
    val = frame[frame["split"] == "val"]
    outside = {
        metric: float(((val[metric] < low) | (val[metric] > high)).mean())
        for metric, (low, high) in rules["quality_ranges_p1_p99"].items()
    }
    lines = [
        "# Food-101 EDA Summary",
        "",
        "## Dataset",
        "",
        f"- Classes: {len(classes)}",
        (
            f"- Images: train {int(split_counts['train']):,}, val {int(split_counts['val']):,}, "
            f"test {int(split_counts['test']):,}"
        ),
        "- Images per class (min / max): "
        + ", ".join(f"{split} {row['min']} / {row['max']}" for split, row in per_class.iterrows()),
        f"- Color modes: {', '.join(f'{m} {n}' for m, n in frame['mode'].value_counts().items())}",
        "",
        "## Image Geometry",
        "",
        (
            f"- Width: median {frame['width'].median():.0f} px, range {frame['width'].min()} to "
            f"{frame['width'].max()} px"
        ),
        (
            f"- Height: median {frame['height'].median():.0f} px, range {frame['height'].min()} to "
            f"{frame['height'].max()} px"
        ),
        f"- Shorter side below the {IMAGE_SIZE} px crop: {below_crop:.2%} of images",
        f"- File size: median {frame['file_kb'].median():.0f} KB",
        "",
        "## Image Quality (validation reference)",
        "",
        "| Metric | p1 | median | p99 | outside p1 to p99 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for metric in QUALITY_METRICS:
        low, high = rules["quality_ranges_p1_p99"][metric]
        lines.append(
            f"| {metric} | {low:.1f} | {val[metric].median():.1f} | {high:.1f} | {outside[metric]:.2%} |"
        )
    lines += [
        "",
        "## Split Consistency (PSI against train)",
        "",
        "| Comparison | " + " | ".join(QUALITY_METRICS) + " |",
        "| :--- | " + " | ".join("---:" for _ in QUALITY_METRICS) + " |",
    ]
    for _, row in psi_table.iterrows():
        lines.append(
            f"| {row['comparison']} | "
            + " | ".join(f"{row[m]:.4f}" for m in QUALITY_METRICS)
            + " |"
        )
    lines.append("")
    path.write_text("\n".join(lines))


def main():
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    classes = Food101(args.root, split="test", download=False).classes
    if args.reuse_stats and STATS_PATH.exists():
        frame = pd.read_csv(STATS_PATH)
    else:
        records, _ = list_images(args.root)
        frame = compute_stats(subsample(records, args.limit), args.workers)
        frame["class"] = [classes[label] for label in frame["label"]]
        frame["path"] = [os.path.relpath(path, args.root) for path in frame["path"]]
        frame.to_csv(STATS_PATH, index=False)
    quality = frame.loc[frame["split"] == "val", ["path", "label", "class", *QUALITY_METRICS]]
    quality.to_csv(REPORT_DIR / "quality_stats.csv", index=False)
    plot_frame = frame.assign(path=[os.path.join(args.root, path) for path in frame["path"]])
    plot_overview(plot_frame, REPORT_DIR / "overview.png")
    plot_correlation(plot_frame, REPORT_DIR / "correlation.png")
    plot_class_brightness(plot_frame, classes, REPORT_DIR / "class_brightness.png")
    plot_samples(plot_frame, classes, REPORT_DIR / "samples.png")
    plot_extremes(plot_frame, REPORT_DIR / "quality_extremes.png")
    psi_table = split_psi(frame)
    psi_table.to_csv(REPORT_DIR / "split_psi.csv", index=False)
    rules = validation_rules(frame)
    (REPORT_DIR / "validation_rules.json").write_text(json.dumps(rules, indent=2))
    write_summary(frame, classes, psi_table, rules, REPORT_DIR / "summary.md")
    print(f"images={len(frame)} reports={REPORT_DIR} stats={STATS_PATH}")


if __name__ == "__main__":
    main()
