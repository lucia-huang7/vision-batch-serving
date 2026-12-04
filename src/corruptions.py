"""Cumulative test-image changes from the project plan."""

import io

from PIL import Image, ImageEnhance, ImageFilter

SCENARIOS = ("clean", "a", "ab", "abc")


def corrupt(data, scenario):
    """Return bytes and MIME type; preserve original JPEG bytes for clean replay."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario}")
    if scenario == "clean":
        return data, "image/jpeg"
    with Image.open(io.BytesIO(data)) as source:
        image = ImageEnhance.Brightness(source.convert("RGB")).enhance(0.4)
    if scenario in ("ab", "abc"):
        image = image.filter(ImageFilter.GaussianBlur(radius=2))
    buffer = io.BytesIO()
    if scenario == "abc":
        image.save(buffer, format="JPEG", quality=10)
        return buffer.getvalue(), "image/jpeg"
    # PNG avoids introducing an unplanned compression change in A and A+B.
    image.save(buffer, format="PNG")
    return buffer.getvalue(), "image/png"
