"""Padding and splicing for the harmless-regeneration images. The VAE itself is not loaded here."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.vae_regen import pad_to_multiple, splice  # noqa: E402


def test_padding_reaches_a_multiple_of_8_and_keeps_the_content():
    arr = np.random.default_rng(0).random((341, 512, 3))
    out = pad_to_multiple(arr)
    assert out.shape == (344, 512, 3)
    assert np.array_equal(out[:341], arr) and np.array_equal(out[341], arr[340])


def test_no_padding_when_it_is_not_needed():
    assert pad_to_multiple(np.zeros((384, 512, 3))).shape == (384, 512, 3)


def test_splice_changes_the_masked_area_only():
    black, white = Image.new("RGB", (200, 100)), Image.new("RGB", (200, 100), (255, 255, 255))
    mask = np.zeros((50, 100), dtype=bool)  # half the image size, as when the mask is smaller
    mask[:, :50] = True
    out = np.asarray(splice(black, white, mask))
    assert (out[:, :70] > 250).all()   # well inside the mask
    assert (out[:, 130:] == 0).all()   # well outside the mask is untouched


def test_splice_refuses_different_sizes():
    with pytest.raises(ValueError):
        splice(Image.new("RGB", (10, 10)), Image.new("RGB", (12, 10)), np.ones((10, 10), dtype=bool))
