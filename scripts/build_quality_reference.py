"""Freeze the 1st/99th percentiles and decile bins of Person A's validation CSV."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.drift import numeric_reference


def build(source):
    with Path(source).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 7575 or len({row["path"] for row in rows}) != len(rows):
        raise ValueError("expected 7,575 distinct validation images")
    values = {name: [float(row[name]) for row in rows]
              for name in ("brightness", "sharpness")}
    return {
        "reference_size": len(rows),
        "source": str(source),
        "thresholds": {name: np.percentile(data, [1, 99]).tolist()
                       for name, data in values.items()},
        "references": {name: numeric_reference(data) for name, data in values.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="reports/eda/quality_stats.csv")
    parser.add_argument("--output", default="monitoring/quality_reference.json")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config = build(args.source)
    output.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(config["thresholds"])


if __name__ == "__main__":
    main()
