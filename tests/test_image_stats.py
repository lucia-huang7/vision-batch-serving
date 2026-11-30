"""Tests for the shared image quality measurements and PSI."""

import numpy as np
from PIL import Image, ImageFilter

from src.image_stats import measure, psi


def textured(seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray((rng.random((300, 400, 3)) * 255).astype("uint8"))


def test_brightness_orders_dark_and_light_images():
    dark = measure(Image.new("RGB", (300, 300), (20, 20, 20)))
    light = measure(Image.new("RGB", (300, 300), (230, 230, 230)))
    assert dark["brightness"] < 30
    assert light["brightness"] > 220


def test_blur_lowers_sharpness():
    image = textured()
    blurred = image.filter(ImageFilter.GaussianBlur(4))
    assert measure(blurred)["sharpness"] < 0.1 * measure(image)["sharpness"]


def test_measure_accepts_grayscale_input():
    assert set(measure(Image.new("L", (300, 300), 128))) == {"brightness", "contrast", "sharpness"}


def test_psi_is_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    reference = rng.normal(100, 20, 5000)
    assert psi(reference, rng.normal(100, 20, 5000)) < 0.1
    assert psi(reference, rng.normal(140, 20, 5000)) > 0.25
