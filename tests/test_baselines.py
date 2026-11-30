"""Baseline checks on synthetic images. These are code checks, not research results."""
import io
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines import BASELINES  # noqa: E402


def scene(seed: int) -> Image.Image:
    """Smooth random colour image, 512x384."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((512, 384), Image.Resampling.BICUBIC)


@pytest.mark.parametrize("name", BASELINES)
def test_deterministic_and_zero_self_distance(name):
    method = BASELINES[name]()
    a, b = method.hash(scene(1)), method.hash(scene(1))
    assert np.array_equal(a, b)
    assert a.size == getattr(method, "bits", getattr(method, "dims", None))
    assert method.distance(a, b) == 0


@pytest.mark.parametrize("name", BASELINES)
def test_jpeg_is_closer_than_a_different_image(name):
    method = BASELINES[name]()
    buf = io.BytesIO()
    scene(1).save(buf, "JPEG", quality=80)
    buf.seek(0)
    ref = method.hash(scene(1))
    benign = method.distance(ref, method.hash(Image.open(buf)))
    other = method.distance(ref, method.hash(scene(2)))
    assert benign < other


@pytest.mark.parametrize("name", BASELINES)
def test_distance_is_symmetric(name):
    method = BASELINES[name]()
    a, b = method.hash(scene(1)), method.hash(scene(2))
    assert method.distance(a, b) == method.distance(b, a)


def test_hamming_counts_bits():
    a = np.zeros(256, dtype=bool)
    b = a.copy()
    b[[0, 5, 255]] = True
    assert BASELINES["blockhash"].distance(a, b) == 3


def test_photodna_flat_image_is_safe():
    flat = Image.new("RGB", (64, 64), (120, 120, 120))
    assert not BASELINES["photodna_approx"]().hash(flat).any()
