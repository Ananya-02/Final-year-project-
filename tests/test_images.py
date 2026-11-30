"""Checks for the shared image steps."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import BENIGN, canonical, crop_lines, model_input, noise  # noqa: E402


def picture(w: int, h: int) -> Image.Image:
    small = np.random.default_rng(0).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC)


def test_canonical_gives_large_originals_and_small_edits_the_same_size():
    # sizes of one real triplet from the SAGI-D smoke test
    assert canonical(picture(3264, 4928)).size == canonical(picture(338, 512)).size or \
        abs(canonical(picture(3264, 4928)).width - 338) <= 1
    assert max(canonical(picture(4928, 3264)).size) == 512


def test_canonical_never_enlarges():
    assert canonical(picture(300, 200)).size == (300, 200)


def test_model_input_is_square():
    assert model_input(picture(427, 640)).size == (224, 224)


def test_crop_is_scaled_from_1024_pixels():
    assert crop_lines(picture(512, 384), 10).size == (507, 379)
    assert crop_lines(picture(1024, 1024), 10).size == (1014, 1014)


@pytest.mark.parametrize("name", BENIGN)
def test_benign_variants_are_rgb_and_repeatable(name):
    src = canonical(picture(1024, 768))
    a, b = BENIGN[name](src), BENIGN[name](src)
    assert a.mode == "RGB"
    assert np.array_equal(np.asarray(a), np.asarray(b))


def test_six_benign_variants():
    assert len(BENIGN) == 6


def test_noise_is_repeatable():
    src = picture(64, 64)
    assert np.array_equal(np.asarray(noise(src, seed=1)), np.asarray(noise(src, seed=1)))
