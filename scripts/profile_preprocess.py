"""Benchmark request preprocessing by stage and across worker threads and PyTorch intra-op threads."""

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.preprocess import IMAGE_SIZE, MEAN, RESIZE_SIZE, STD, eval_transform


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-dir", default="data/food-101/images")
    parser.add_argument("--count", type=int, default=512)
    parser.add_argument("--workers", default="1,8,32,40")
    parser.add_argument("--torch-threads", default="default,1")
    parser.add_argument("--rounds", type=int, default=3)
    return parser.parse_args()


def load_images(root, count):
    class_dirs = sorted(path for path in Path(root).iterdir() if path.is_dir())
    per_class = max(1, -(-count // len(class_dirs)))
    paths = [path for folder in class_dirs for path in sorted(folder.glob("*.jpg"))[:per_class]]
    return [path.read_bytes() for path in paths[:count]]


def decode(data):
    image = Image.open(io.BytesIO(data))
    image.load()
    return image.convert("RGB")


def stage_times(images):
    resize_crop = transforms.Compose(
        [transforms.Resize(RESIZE_SIZE), transforms.CenterCrop(IMAGE_SIZE)]
    )
    to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    totals = {"decode": 0.0, "resize_crop": 0.0, "to_tensor_normalize": 0.0}
    for data in images:
        start = time.perf_counter()
        image = decode(data)
        decoded = time.perf_counter()
        cropped = resize_crop(image)
        resized = time.perf_counter()
        to_tensor(cropped)
        done = time.perf_counter()
        totals["decode"] += decoded - start
        totals["resize_crop"] += resized - decoded
        totals["to_tensor_normalize"] += done - resized
    return {stage: 1000 * total / len(images) for stage, total in totals.items()}


def throughput(images, workers, rounds):
    transform = eval_transform()

    def preprocess(data):
        return transform(decode(data))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(preprocess, images[: max(workers, 16)]))
        start = time.perf_counter()
        for _ in range(rounds):
            list(pool.map(preprocess, images))
        elapsed = time.perf_counter() - start
    return rounds * len(images) / elapsed


def main():
    args = parse_args()
    default_threads = torch.get_num_threads()
    images = load_images(args.images_dir, args.count)
    print(f"images={len(images)} default_torch_threads={default_threads}")
    torch.set_num_threads(1)
    print("\nper-image stage time, single thread (ms)")
    for stage, ms in stage_times(images).items():
        print(f"  {stage:<22}{ms:7.2f}")
    print("\ntorch_threads  workers  images/s")
    for setting in args.torch_threads.split(","):
        threads = default_threads if setting == "default" else int(setting)
        torch.set_num_threads(threads)
        for workers in (int(value) for value in args.workers.split(",")):
            rate = throughput(images, workers, args.rounds)
            print(f"{threads:>13}  {workers:>7}  {rate:8.1f}")


if __name__ == "__main__":
    main()
