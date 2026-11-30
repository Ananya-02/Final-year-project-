"""Mask formats and leakage rules. The real manifests are also checked when they exist."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.data.masks import load_mask, mask_grid  # noqa: E402

spec = importlib.util.spec_from_file_location("build_manifest", ROOT / "scripts" / "build_manifest.py")
bm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bm)


def frame(*rows):
    return pd.DataFrame([{"image_id": f"i{n}", "split": s, "source_id": p} for n, (s, p) in enumerate(rows)])


def test_alpha_mask_marks_the_transparent_area_not_white(tmp_path):
    arr = np.full((16, 16, 4), 255, dtype=np.uint8)  # fully white photo
    arr[:8, :8, 3] = 0                               # transparent top-left quarter
    path = tmp_path / "m.png"
    Image.fromarray(arr).save(path)
    mask = load_mask(path, "alpha")
    assert mask.mean() == 0.25 and mask[:8, :8].all()


def test_white_mask_and_grid(tmp_path):
    arr = np.zeros((64, 64), dtype=np.uint8)
    arr[:8, :16] = 255
    path = tmp_path / "m.png"
    Image.fromarray(arr).save(path)
    grid = mask_grid(load_mask(path, "white"))
    assert grid.shape == (8, 8) and grid[0, 0] == grid[0, 1] == 1 and grid.sum() == 2


@pytest.mark.parametrize("a,b", [("train", "val"), ("train", "test"), ("val", "external_test")])
def test_shared_photo_is_caught(a, b):
    with pytest.raises(ValueError, match="photos are in both"):
        bm.check_leakage(frame((a, "coco_1"), (b, "coco_1")))


def test_duplicate_image_id_is_caught():
    df = frame(("train", "a"), ("train", "b")).assign(image_id="same")
    with pytest.raises(ValueError, match="duplicate"):
        bm.check_leakage(df)


def test_separate_photos_pass_and_two_test_sets_may_share_one():
    bm.check_leakage(frame(("train", "a"), ("val", "b"), ("test", "c"), ("external_test", "c")))


@pytest.mark.parametrize("name", ["manifest_partial.parquet", "manifest.parquet"])
def test_real_manifest_has_no_leakage(name):
    path = ROOT / "data" / name
    if not path.is_file():
        pytest.skip(f"{name} has not been built yet")
    bm.check_leakage(pd.read_parquet(path))
