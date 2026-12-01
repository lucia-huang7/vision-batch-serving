"""Image quality measurements and PSI shared by EDA, serving-time monitoring and drift replay."""

import numpy as np
from scipy.ndimage import laplace
from torchvision import transforms

from src.preprocess import IMAGE_SIZE, RESIZE_SIZE

QUALITY_METRICS = ("brightness", "contrast", "sharpness")
_center = transforms.Compose([transforms.Resize(RESIZE_SIZE), transforms.CenterCrop(IMAGE_SIZE)])


def to_gray(image):
    return np.asarray(_center(image.convert("RGB")).convert("L"), dtype=np.float32)


def measure(image):
    gray = to_gray(image)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(laplace(gray).var()),
    }


def psi(reference, current, bins=10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share = np.clip(ref_share, 1e-4, None)
    cur_share = np.clip(cur_share, 1e-4, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))
