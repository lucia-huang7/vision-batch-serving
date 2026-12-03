"""Print mean per-stage serving time and batch size from the API's Prometheus metrics."""

import argparse

import httpx
from prometheus_client.parser import text_string_to_metric_families

STAGES = (
    ("inference_preprocess_seconds", "preprocess per request"),
    ("inference_queue_wait_seconds", "queue wait per request"),
    ("inference_model_seconds", "model per batch"),
    ("inference_request_latency_seconds", "handler total per request"),
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000/metrics")
    return parser.parse_args()


def read_totals(url):
    totals = {}
    for family in text_string_to_metric_families(httpx.get(url, timeout=10).text):
        for sample in family.samples:
            if sample.name.endswith(("_sum", "_count")):
                totals[sample.name] = totals.get(sample.name, 0.0) + sample.value
    return totals


def main():
    totals = read_totals(parse_args().url)
    for name, label in STAGES:
        count = totals.get(f"{name}_count", 0.0)
        mean_ms = 1000 * totals.get(f"{name}_sum", 0.0) / count if count else float("nan")
        print(f"{label:<28}{mean_ms:9.2f} ms   n={int(count)}")
    batches = totals.get("inference_batch_size_count", 0.0)
    mean_batch = totals.get("inference_batch_size_sum", 0.0) / batches if batches else float("nan")
    print(f"{'mean batch size':<28}{mean_batch:9.2f}      n={int(batches)}")


if __name__ == "__main__":
    main()
