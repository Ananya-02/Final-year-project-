"""Black-fill rule: catches failed generations and keeps real edits, even in dark photos."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.data.quality import black_shares, is_black_fill  # noqa: E402

spec = importlib.util.spec_from_file_location("build_manifest", ROOT / "scripts" / "build_manifest.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)

MASK = np.zeros((384, 512), dtype=bool)
MASK[100:300, 100:300] = True


def photo(level=120):
    return Image.fromarray(np.full((384, 512, 3), level, dtype=np.uint8))


def fill(img, mask, value, blur=0):
    soft = Image.fromarray(mask.astype(np.uint8) * 255)
    if blur:
        soft = soft.filter(ImageFilter.GaussianBlur(blur))
    return Image.composite(Image.new("RGB", img.size, (value,) * 3), img, soft)


def flagged(ref, query, mask=MASK):
    return is_black_fill(*black_shares(ref, query, mask))


def test_black_fill_is_caught_with_hard_and_soft_edges():
    assert flagged(photo(), fill(photo(), MASK, 0))
    assert flagged(photo(), fill(photo(), MASK, 0, blur=1))


def test_small_soft_box_and_a_box_at_the_image_border_are_caught():
    small = np.zeros_like(MASK)
    small[150:190, 150:190] = True
    assert flagged(photo(), fill(photo(), small, 0, blur=1), small)
    border = np.zeros_like(MASK)
    border[:120, :160] = True
    assert flagged(photo(), fill(photo(), border, 0, blur=1), border)


def test_a_real_edit_with_a_black_rim_is_kept():
    rim = fill(photo(), MASK, 0)
    inner = np.zeros_like(MASK)
    inner[120:280, 120:280] = True
    assert not flagged(photo(), fill(rim, inner, 180))


def test_real_edits_are_kept():
    assert not flagged(photo(), fill(photo(), MASK, 200))
    assert not flagged(photo(), fill(photo(), MASK, 20))      # dark, but not black
    half = MASK.copy()
    half[:, 200:] = False
    assert not flagged(photo(), fill(photo(), half, 0))       # only half of the area is black


def test_an_area_that_was_already_black_is_not_a_failure():
    assert not flagged(photo(0), photo(0))


def test_tiny_masks_other_sizes_and_empty_masks():
    tiny = np.zeros_like(MASK)
    tiny[200:208, 200:208] = True
    assert flagged(photo(), fill(photo(), tiny, 0), tiny)
    small_ref = photo().resize((256, 192))
    assert flagged(small_ref, fill(photo(), MASK, 0))         # the reference may have another size
    assert not flagged(photo(), photo(0), np.zeros_like(MASK))


def test_manifest_removes_failures_and_photos_left_without_an_edit():
    base = {"dataset": "tgif2", "split": "external_test", "edit_type": "sp_bbox"}
    rows = pd.DataFrame([
        {**base, "ref_id": "a", "image_id": "a1", "kind": "edit", "black_fill": True},
        {**base, "ref_id": "a", "image_id": "a2", "kind": "edit", "black_fill": False},
        {**base, "ref_id": "b", "image_id": "b1", "kind": "edit", "black_fill": True},
        {**base, "ref_id": "b", "image_id": "b!vae", "kind": "harmless", "black_fill": False}])
    out = bm.drop_black_fills(rows)
    assert out["image_id"].tolist() == ["a2"] and "black_fill" not in out
