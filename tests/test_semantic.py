"""Crop rules for the CLIP semantic delta. CLIP itself is not loaded here."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.semantic import crop_box, mask_box  # noqa: E402


def test_empty_mask_has_no_box():
    assert mask_box(np.zeros((10, 10), dtype=bool)) is None


def test_box_is_grown_by_the_margin():
    mask = np.zeros((100, 200), dtype=bool)
    mask[40:60, 50:100] = True  # x 0.25-0.50, y 0.40-0.60
    left, top, right, bottom = mask_box(mask, margin=0.1)
    assert (left, right) == pytest.approx((0.225, 0.525))
    assert (top, bottom) == pytest.approx((0.38, 0.62))


def test_tiny_mask_is_widened_and_stays_inside_the_image():
    mask = np.zeros((100, 100), dtype=bool)
    mask[0, 0] = True
    left, top, right, bottom = mask_box(mask, min_side=0.2)
    assert left == top == 0 and right == bottom == pytest.approx(0.105)


def test_full_mask_covers_the_whole_image():
    assert mask_box(np.ones((10, 20), dtype=bool)) == (0.0, 0.0, 1.0, 1.0)


def test_same_box_gives_the_same_region_at_different_sizes():
    box = (0.25, 0.5, 0.75, 1.0)
    assert crop_box(Image.new("RGB", (400, 200)), box).size == (200, 100)
    assert crop_box(Image.new("RGB", (200, 100)), box).size == (100, 50)


def test_crop_is_never_empty():
    img = Image.new("RGB", (5, 5))
    assert min(crop_box(img, (0.99, 0.99, 1.0, 1.0)).size) >= 1
