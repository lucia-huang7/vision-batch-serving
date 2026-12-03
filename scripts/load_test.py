"""Closed-loop load test for the /predict endpoint.

Each of N workers sends one request, waits for the response, then sends the next one, so the
number of in-flight requests always equals the concurrency. Requests that complete during the
warm-up are discarded; throughput and latency percentiles cover only the measurement window.

Example (one command, prints throughput, P95 latency and rejection count):

    python scripts/load_test.py --concurrency 32 --warmup 10 --duration 60

Append a row to a CSV, tagging it with the server configuration under test:

    python scripts/load_test.py --concurrency 32 --csv reports/batching_runs.csv \\
        --tag max_batch_size=8 --tag max_wait_ms=5 --tag repeat=1
"""

import argparse
import asyncio
import csv
import io
import random
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image

DEFAULT_IMAGES_DIR = Path("data/food-101/images")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class Sample:
    start: float
    end: float
    status: int  # HTTP status, or 0 for a transport error or timeout


@dataclass
class Result:
    concurrency: int
    warmup_s: float
    duration_s: float
    requests_ok: int
    rejected: int
    errors: int
    throughput_rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    max_ms: float
    peak_gpu_mem_mb: float | None = None
    peak_gpu_device_mem_mb: float | None = None
    tags: dict = field(default_factory=dict)


def synthetic_images(count=8, size=(512, 384), seed=42):
    """JPEGs with a colour gradient plus noise, sized like typical Food-101 images."""
    rng = np.random.default_rng(seed)
    width, height = size
    images = []
    for _ in range(count):
        base = rng.integers(40, 216, size=3)
        ramp = np.linspace(-40, 40, width)[None, :, None]
        noise = rng.normal(0, 25, size=(height, width, 3))
        pixels = np.clip(base + ramp + noise, 0, 255).astype(np.uint8)
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="JPEG", quality=90)
        images.append(buffer.getvalue())
    return images


def load_images(images_dir, count, seed=42):
    """Read up to `count` image files from a directory tree, sampled with a fixed seed."""
    paths = sorted(p for p in Path(images_dir).rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise SystemExit(f"no images found under {images_dir}")
    paths = random.Random(seed).sample(paths, min(count, len(paths)))
    return [path.read_bytes() for path in paths]


def summarize(samples, window_start, window_end, concurrency, warmup_s):
    """Reduce raw samples to throughput, latency percentiles and error counts."""
    measured = [s for s in samples if window_start <= s.end <= window_end]
    ok = [(s.end - s.start) * 1000 for s in measured if s.status == 200]
    rejected = sum(1 for s in measured if s.status == 503)
    errors = len(measured) - len(ok) - rejected
    duration = window_end - window_start
    latencies = np.array(ok) if ok else np.array([np.nan])
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    return Result(
        concurrency=concurrency,
        warmup_s=warmup_s,
        duration_s=round(duration, 3),
        requests_ok=len(ok),
        rejected=rejected,
        errors=errors,
        throughput_rps=len(ok) / duration if duration > 0 else 0.0,
        p50_ms=float(p50),
        p95_ms=float(p95),
        p99_ms=float(p99),
        mean_ms=float(np.mean(latencies)),
        max_ms=float(np.max(latencies)),
    )


async def worker(client, images, offset, stop_at, samples, honor_retry_after):
    index = offset
    while time.perf_counter() < stop_at:
        payload = images[index % len(images)]
        index += 1
        start = time.perf_counter()
        retry_after = 0.0
        try:
            response = await client.post(
                "/predict", files={"file": ("image.jpg", payload, "image/jpeg")}
            )
            status = response.status_code
            if status == 503 and honor_retry_after:
                retry_after = float(response.headers.get("Retry-After", 1))
        except (httpx.TransportError, httpx.TimeoutException):
            status = 0
        samples.append(Sample(start, time.perf_counter(), status))
        if retry_after:
            await asyncio.sleep(min(retry_after, max(0.0, stop_at - time.perf_counter())))


async def poll_device_memory(stop_event, peak, interval=0.5):
    """Track peak used memory on GPU 0 via nvidia-smi (includes the CUDA context)."""
    command = [
        "nvidia-smi",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
        "--id=0",
    ]
    while not stop_event.is_set():
        process = await asyncio.create_subprocess_exec(
            *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
        stdout, _ = await process.communicate()
        try:
            peak[0] = max(peak[0], float(stdout.decode().strip().splitlines()[0]))
        except (ValueError, IndexError):
            pass
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval)
        except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10 compatibility
            pass


def parse_gauge(metrics_text, name):
    for line in metrics_text.splitlines():
        if line.startswith(name) and not line.startswith("#"):
            parts = line.split()
            if parts[0] == name or parts[0].startswith(name + "{"):
                return float(parts[-1])
    return None


async def run_load_test(
    url="http://localhost:8000",
    concurrency=8,
    warmup=10.0,
    duration=60.0,
    images=None,
    timeout=30.0,
    honor_retry_after=False,
    gpu_poll=False,
    transport=None,
):
    images = images or synthetic_images()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        base_url=url, timeout=timeout, limits=limits, transport=transport
    ) as client:
        samples = []
        stop_event = asyncio.Event()
        device_peak = [0.0]
        poller = (
            asyncio.create_task(poll_device_memory(stop_event, device_peak)) if gpu_poll else None
        )
        begin = time.perf_counter()
        window_start = begin + warmup
        window_end = window_start + duration
        await asyncio.gather(
            *(
                worker(client, images, i, window_end, samples, honor_retry_after)
                for i in range(concurrency)
            )
        )
        stop_event.set()
        if poller:
            await poller

        result = summarize(samples, window_start, window_end, concurrency, warmup)
        try:
            metrics = (await client.get("/metrics")).text
            allocated = parse_gauge(metrics, "gpu_memory_allocated_bytes")
            if allocated:  # 0 means the server never set the gauge
                result.peak_gpu_mem_mb = allocated / 2**20
        except httpx.HTTPError:
            pass
        if gpu_poll and device_peak[0] > 0:
            result.peak_gpu_device_mem_mb = device_peak[0]
    return result


def append_csv(path, result):
    row = {**result.tags, **{k: v for k, v in asdict(result).items() if k != "tags"}}
    for key, value in row.items():
        if isinstance(value, float):
            row[key] = round(value, 3)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_tags(pairs):
    tags = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise SystemExit(f"--tag expects key=value, got {pair!r}")
        tags[key] = value
    return tags


def is_local(url):
    return urlparse(url).hostname in {"localhost", "127.0.0.1", "0.0.0.0", "::1"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--concurrency", "-c", type=int, default=8)
    parser.add_argument("--warmup", type=float, default=10.0, help="seconds, discarded")
    parser.add_argument("--duration", type=float, default=60.0, help="measured seconds")
    parser.add_argument("--timeout", type=float, default=30.0, help="per-request seconds")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help=f"directory of images to send (default: {DEFAULT_IMAGES_DIR} if present, "
        "else synthetic JPEGs)",
    )
    parser.add_argument("--num-images", type=int, default=64)
    parser.add_argument(
        "--honor-retry-after",
        action="store_true",
        help="sleep for Retry-After after a 503 instead of retrying immediately",
    )
    parser.add_argument(
        "--gpu-poll",
        choices=["auto", "on", "off"],
        default="auto",
        help="sample nvidia-smi for peak device memory (auto: local URL and nvidia-smi found)",
    )
    parser.add_argument("--csv", type=Path, help="append the result as one row to this CSV")
    parser.add_argument("--tag", action="append", default=[], help="key=value CSV column")
    args = parser.parse_args(argv)

    if args.concurrency < 1 or args.duration <= 0 or args.warmup < 0:
        parser.error("concurrency >= 1, duration > 0 and warmup >= 0 are required")

    images_dir = args.images_dir or (DEFAULT_IMAGES_DIR if DEFAULT_IMAGES_DIR.is_dir() else None)
    if images_dir:
        images, source = load_images(images_dir, args.num_images), str(images_dir)
    else:
        images, source = synthetic_images(), "synthetic"

    gpu_poll = args.gpu_poll == "on" or (
        args.gpu_poll == "auto" and shutil.which("nvidia-smi") and is_local(args.url)
    )

    try:
        httpx.get(f"{args.url}/health", timeout=5).raise_for_status()
    except httpx.HTTPError as error:
        sys.exit(f"server not healthy at {args.url}: {error}")

    print(
        f"load test: {args.url}  concurrency={args.concurrency}  warmup={args.warmup:g}s  "
        f"duration={args.duration:g}s  images={len(images)} ({source})",
        flush=True,
    )
    result = asyncio.run(
        run_load_test(
            url=args.url,
            concurrency=args.concurrency,
            warmup=args.warmup,
            duration=args.duration,
            images=images,
            timeout=args.timeout,
            honor_retry_after=args.honor_retry_after,
            gpu_poll=bool(gpu_poll),
        )
    )
    result.tags = parse_tags(args.tag)

    gpu = "n/a" if result.peak_gpu_mem_mb is None else f"{result.peak_gpu_mem_mb:.0f} MB"
    device = (
        ""
        if result.peak_gpu_device_mem_mb is None
        else f" (device {result.peak_gpu_device_mem_mb:.0f} MB)"
    )
    print(f"throughput:   {result.throughput_rps:.1f} req/s ({result.requests_ok} ok)")
    print(
        f"latency:      p50 {result.p50_ms:.1f} ms | p95 {result.p95_ms:.1f} ms | "
        f"p99 {result.p99_ms:.1f} ms"
    )
    print(f"rejected:     {result.rejected} (503)   errors: {result.errors}")
    print(f"peak GPU mem: {gpu}{device}")

    if args.csv:
        append_csv(args.csv, result)
        print(f"appended to {args.csv}")


if __name__ == "__main__":
    main()


