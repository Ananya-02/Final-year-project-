"""The size-matched benign variant must follow the same resize path as an edit."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import BENIGN, canonical, make_variant, size_match_op  # noqa: E402


def picture(w, h):
    small = np.random.default_rng(0).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((w, h), Image.Resampling.BICUBIC)


def test_uses_the_size_of_the_edit():
    assert size_match_op("r", (4928, 3264), (1024, 680)) == "size_match:1024x680"


def test_same_size_edit_gets_a_repeatable_smaller_size():
    op = size_match_op("r", (640, 480), (640, 480))
    w, h = (int(v) for v in op.split(":")[1].split("x"))
    assert op == size_match_op("r", (640, 480), (640, 480))
    assert 0.39 * 640 <= w <= 0.91 * 640 and abs(w / h - 4 / 3) < 0.02


def test_small_and_enlarged_targets_end_like_edits_of_that_size():
    src = picture(1600, 1200)
    assert make_variant(src, "size_match:400x300").size == canonical(picture(400, 300)).size == (400, 300)
    assert make_variant(src, "size_match:2048x1536").size == canonical(picture(2048, 1536)).size == (512, 384)


def test_other_ops_give_the_same_pixels_as_before():
    src = picture(800, 600)
    base = canonical(src)
    assert np.array_equal(np.asarray(make_variant(src, "none")), np.asarray(base))
    for name, op in BENIGN.items():
        assert np.array_equal(np.asarray(make_variant(src, name, base)), np.asarray(op(base)))
