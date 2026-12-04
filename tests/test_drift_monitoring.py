import io

import numpy as np
from PIL import Image

from scripts.build_quality_reference import build
from src.corruptions import corrupt
from src.drift import categorical_reference, numeric_reference, psi
from src.image_stats import measure
from src.quality import out_of_range


def test_reference_thresholds():
    config = build("reports/eda/quality_stats.csv")
    assert config["reference_size"] == 7575
    assert np.allclose(config["thresholds"]["brightness"], [46.407, 178.519], atol=0.001)
    assert np.allclose(config["thresholds"]["sharpness"], [45.185, 1516.61], atol=0.001)
    assert out_of_range({"brightness": 20, "sharpness": 200}, config["thresholds"]) == {
        "brightness": True, "sharpness": False
    }


def test_numeric_and_categorical_psi():
    reference = numeric_reference(np.arange(1000))
    assert psi(reference, np.arange(1000)) == 0
    assert psi(reference, np.arange(1000) + 500) > 0.25
    reference = categorical_reference(["a", "b"] * 50, ["a", "b", "c"])
    assert psi(reference, ["a", "b"] * 50) == 0
    assert psi(reference, ["c"] * 100) > 0.25
    assert psi(reference, ["new"] * 100) > 0.25
    reference = numeric_reference([1] * 100)
    assert psi(reference, [1] * 100) == 0
    assert psi(reference, [0] * 100) > 0.25


def test_cumulative_corruptions():
    rng = np.random.default_rng(42)
    image = Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    source = buffer.getvalue()
    assert corrupt(source, "clean") == (source, "image/jpeg")
    a, a_mime = corrupt(source, "a")
    ab, ab_mime = corrupt(source, "ab")
    abc, abc_mime = corrupt(source, "abc")
    assert a_mime == ab_mime == "image/png"
    assert abc_mime == "image/jpeg"
    clean_stats = measure(Image.open(io.BytesIO(source)))
    a_stats = measure(Image.open(io.BytesIO(a)))
    ab_stats = measure(Image.open(io.BytesIO(ab)))
    assert abs(a_stats["brightness"] / clean_stats["brightness"] - 0.4) < 0.02
    assert ab_stats["sharpness"] < a_stats["sharpness"]
    assert Image.open(io.BytesIO(abc)).format == "JPEG"
