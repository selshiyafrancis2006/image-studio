import io

import numpy as np
import pytest
from PIL import Image

from processing import adjust, compare, encode, equalize, histogram, load_image, stats


def sample_image():
    return np.full((40, 40, 3), 120, dtype=np.uint8)


def test_neutral_adjustment():
    image = sample_image()
    result = adjust(image, brightness=0, contrast=1.0)
    assert np.array_equal(result, image)


def test_brightness_adjustment():
    image = sample_image()
    result = adjust(image, brightness=30, contrast=1.0)
    assert np.all(result == 150)


def test_contrast_adjustment():
    image = np.array([[[80, 128, 180]]], dtype=np.uint8)
    result = adjust(image, brightness=0, contrast=2.0)
    assert result[0, 0, 0] < 80
    assert result[0, 0, 2] > 180


@pytest.mark.parametrize("method", ["Global", "CLAHE"])
def test_histogram_equalization(method):
    image = sample_image()
    result = equalize(image, method=method)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_compare():
    image = sample_image()
    result = compare(image, image, 50)
    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_histogram():
    image = sample_image()
    result = histogram(image)
    assert set(result.keys()) == {"Red", "Green", "Blue", "Luminance"}
    assert sum(result["Red"]) == 1600


def test_png_encoding():
    image = sample_image()
    data = encode(image, fmt="PNG")
    assert Image.open(io.BytesIO(data)).format == "PNG"


def test_load_image():
    image = Image.fromarray(sample_image())
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    rgb, alpha = load_image(buffer.getvalue())
    assert rgb.shape == (40, 40, 3)
    assert alpha is None


def test_stats():
    image = sample_image()
    mean, std = stats(image)
    assert mean == pytest.approx(120)
    assert std == pytest.approx(0)