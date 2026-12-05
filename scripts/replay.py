"""Calibrate against clean validation and replay the same stratified Food-101 test subset."""

import argparse
import asyncio
import csv
import hashlib
import io
import json
import random
import time
from pathlib import Path

import httpx
from PIL import Image

from src.corruptions import SCENARIOS, corrupt
from src.drift import all_psi, categorical_reference, numeric_reference
from src.image_stats import measure
from src.quality import load_quality_reference, out_of_range


def stratified_indices(labels, per_class=10, seed=42):
    rng = random.Random(seed)
    groups = {}
    for index, label in enumerate(labels):
        groups.setdefault(label, []).append(index)
    indices = [index for label in sorted(groups)
               for index in rng.sample(groups[label], per_class)]
    # Avoid class-ordered windows in live metrics.
    rng.shuffle(indices)
    return indices


def validation_items(data_root):
    with Path("reports/eda/quality_stats.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 7575 or len({row["path"] for row in rows}) != 7575:
        raise ValueError("expected 7,575 unique validation paths")
    return [(data_root / row["path"], row["class"]) for row in rows]


def test_items(data_root):
    from torchvision.datasets import Food101

    data = Food101(data_root, split="test", download=False)
    indices = stratified_indices(data._labels)
    if len(indices) != 1010 or len(data.classes) != 101:
        raise ValueError("expected 1,010 examples from 101 classes")
    return [(data._image_files[i], data.classes[data._labels[i]]) for i in indices]


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


async def predict(client, base_url, item, scenario, version, quality):
    path, label = item
    data, mime = corrupt(path.read_bytes(), scenario)
    response = await client.post(
        f"{base_url}/predict", files={"file": (path.name, data, mime)}
    )
    response.raise_for_status()
    body = response.json()
    if body["model_version"] != version:
        raise RuntimeError("deployed model version changed during replay")
    first = body["predictions"][0]
    row = {"prediction_confidence": float(first["score"]), "predicted_class": first["label"],
           "correct": first["label"] == label, "actual": label}
    if quality:
        with Image.open(io.BytesIO(data)) as image:
            values = measure(image)
        row.update(brightness=values["brightness"], sharpness=values["sharpness"])
    return row


async def run_images(client, args, items, scenario, version, *, quality=True, duration=0):
    rows = []
    start = time.monotonic()
    for offset in range(0, len(items), args.concurrency):
        group = items[offset:offset + args.concurrency]
        rows.extend(await asyncio.gather(*[
            predict(client, args.url, item, scenario, version, quality) for item in group
        ]))
        if len(rows) // 25 != offset // 25 or len(rows) == len(items):
            example = rows[-1]
            accuracy = sum(row["correct"] for row in rows) / len(rows)
            print(f"{scenario}: {len(rows)}/{len(items)} top-1={accuracy:.2%} | "
                  f"actual={example['actual']} predicted={example['predicted_class']} "
                  f"confidence={example['prediction_confidence']:.3f}", flush=True)
        # Pace to cover the five-minute alert lookback; no artificial requests.
        await asyncio.sleep(max(0, start + duration * len(rows) / len(items) - time.monotonic()))
    return rows


async def alerts(client, url):
    try:
        rules = await client.get(f"{url}/api/v1/rules", params={"type": "alert"})
        rules.raise_for_status()
        active_rules = {rule["name"]: rule for group in rules.json()["data"]["groups"]
                        for rule in group["rules"]}
        if not all(name in active_rules and active_rules[name]["health"] == "ok"
                   for name in ("ImageQualityDrift", "HighPSI")):
            raise ValueError("drift rules missing or unhealthy")
        targets = await client.get(f"{url}/api/v1/targets")
        targets.raise_for_status()
        if not any(t["labels"].get("job") == "api" and t["health"] == "up"
                   for t in targets.json()["data"]["activeTargets"]):
            raise ValueError("API scrape target is not UP")
        result = await client.get(f"{url}/api/v1/alerts")
        result.raise_for_status()
        payload = result.json()
        if payload["status"] != "success":
            raise ValueError("Prometheus query failed")
        return sorted({
            entry["labels"]["alertname"] + (
                ":" + entry["labels"]["metric"] if "metric" in entry["labels"] else ""
            ) for entry in payload["data"]["alerts"] if entry["state"] == "firing"
        })
    except (httpx.HTTPError, KeyError, ValueError) as error:
        print(f"WARNING: alert state could not be verified: {error}", flush=True)
        return None


def summarize(rows, references, thresholds, observed_alerts):
    quality_flags = [out_of_range(row, thresholds) for row in rows]
    return {
        "n": len(rows), "psi": all_psi(references, rows),
        "out_of_range": {metric: sum(flags[metric] for flags in quality_flags) / len(rows)
                         for metric in thresholds},
        "out_of_range_any": sum(any(flags.values()) for flags in quality_flags) / len(rows),
        "top1": sum(row["correct"] for row in rows) / len(rows),
        "firing_alerts": observed_alerts,
    }


def write_report(path, results):
    clean = results["scenarios"].get("clean", {}).get("top1")
    lines = ["# Monitoring and drift replay", "",
             (f"Model version: `{results['model_version']}`. "
             f"Seed 42, 10 images per class; subset SHA-256: `{results['subset_sha256']}`."), "",
             ("PSI uses fixed validation deciles (numeric) and class categories (categorical). "
             "Out-of-range shares are per replay; alerts are actual Prometheus snapshots "
             "after each scenario, not inferred from the PSI table. Delta is in percentage points."),
             "", ("| Scenario | N | PSI brightness | PSI sharpness | PSI confidence | "
             "PSI class | OOR brightness | OOR sharpness | OOR any | Firing alerts | Top-1 | Δ pp |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for scenario in SCENARIOS:
        row = results["scenarios"].get(scenario)
        if row is None:
            continue
        label = {"clean": "Clean", "a": "A (brightness ×0.4)", "ab": "A+B (+blur 2)",
                 "abc": "A+B+C (+JPEG 10)"}[scenario]
        names = row["firing_alerts"]
        alert_text = "Unverified" if names is None else (", ".join(names) or "None")
        delta = "—" if clean is None else f"{100 * (row['top1'] - clean):+.2f}"
        p = row["psi"]
        out = row["out_of_range"]
        lines.append(f"| {label} | {row['n']} | {p['brightness']:.4f} | {p['sharpness']:.4f} | "
                     f"{p['prediction_confidence']:.4f} | {p['predicted_class']:.4f} | "
                     f"{out['brightness']:.2%} | {out['sharpness']:.2%} | "
                     f"{row['out_of_range_any']:.2%} | {alert_text} | {row['top1']:.2%} | {delta} |")
    lines.extend(["", "## Completion checks", ""])
    for scenario, row in results["scenarios"].items():
        names = row["firing_alerts"]
        if scenario == "clean":
            psi_pass = max(row["psi"].values()) < 0.1
            alert_pass = names is not None and not any(
                name.startswith("ImageQualityDrift") for name in names
            )
        else:
            psi_pass = max(row["psi"].values()) > 0.25
            alert_pass = names is not None and any(
                name.startswith(("HighPSI", "ImageQualityDrift")) for name in names
            )
        lines.append(f"- {scenario}: PSI {'PASS' if psi_pass else 'FAIL'}; drift alert "
                     f"{'UNVERIFIED' if names is None else ('PASS' if alert_pass else 'FAIL')}.")
    lines.append("\nScreenshots and demo video recordings must be captured on the GPU host.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main_async(args):
    async with httpx.AsyncClient(timeout=60) as client:
        health = await client.get(f"{args.url}/health")
        health.raise_for_status()
        version = health.json()["model_version"]
        if not version or version == "placeholder":
            raise RuntimeError("Deploy the trained champion checkpoint; placeholder is not valid.")
        if args.calibrate:
            items = validation_items(args.data_root)
            rows = await run_images(client, args, items, "clean", version, quality=False)
            classes = sorted({label for _, label in items})
            if any(row["predicted_class"] not in classes for row in rows):
                raise ValueError("model predictions do not use Food-101 class names")
            config = {"model_version": version, "reference_size": len(rows), "references": {
                "prediction_confidence": numeric_reference([r["prediction_confidence"] for r in rows]),
                "predicted_class": categorical_reference([r["predicted_class"] for r in rows], classes),
            }}
            write_json(args.model_reference, config)
            print(f"Saved {args.model_reference}; restart the API to enable model-layer PSI.")
            return
        config = load_quality_reference()
        model_config = json.loads(read_json(args.model_reference))
        if model_config["model_version"] != version or model_config["reference_size"] != 7575:
            raise ValueError("model reference must match version and cover all 7,575 validation images")
        references = {**config["references"], **model_config["references"]}
        items = test_items(args.data_root)
        fingerprint = hashlib.sha256("\n".join(
            f"{path.name}:{label}" for path, label in items
        ).encode()).hexdigest()
        scenarios = SCENARIOS if args.scenario == "all" else (
            SCENARIOS[1:] if args.scenario == "changed" else (args.scenario,)
        )
        if scenarios[0] == "clean":
            results = {"model_version": version, "subset_sha256": fingerprint, "scenarios": {}}
        else:
            results = json.loads(read_json(args.results_json))
            if (results["model_version"] != version or results["subset_sha256"] != fingerprint
                    or "clean" not in results["scenarios"]):
                raise ValueError("run clean replay first with the same model and subset")
        for scenario in scenarios:
            rows = await run_images(client, args, items, scenario, version, duration=args.duration)
            # Allow the 5-second scrape and evaluation intervals to observe the final phase.
            await asyncio.sleep(args.scrape_wait)
            names = await alerts(client, args.prometheus)
            row = summarize(rows, references, config["thresholds"], names)
            results["scenarios"][scenario] = row
            write_json(args.results_json, results)
            write_report(args.report, results)
            print(json.dumps(row, indent=2), flush=True)
            if args.pause:
                input("Capture the Grafana and Prometheus screenshots, then press Enter: ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--prometheus", default="http://localhost:9090")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--model-reference", default="artifacts/drift_reference.json")
    parser.add_argument("--report", default="reports/drift_results.md")
    parser.add_argument("--results-json", default="reports/drift_results.json")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--scenario", choices=("all", "changed", *SCENARIOS), default="all")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--duration", type=float, default=310, help="minimum seconds per replay")
    parser.add_argument("--scrape-wait", type=float, default=12)
    parser.add_argument("--pause", action="store_true", help="pause after each report for screenshots")
    args = parser.parse_args()
    if args.concurrency < 1 or args.duration < 0 or args.scrape_wait < 0:
        parser.error("concurrency must be positive and timing arguments nonnegative")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
