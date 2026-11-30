"""Robustness levels and the two rate directions, on made-up scores."""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("evaluate_extra", ROOT / "scripts" / "evaluate_extra.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)


def photo():
    """Smooth areas plus fine detail, like a real photo. A purely smooth image does not change under a
    light blur, but real photos do (see scripts/check_blur_levels.py)."""
    rng = np.random.default_rng(0)
    small = rng.integers(0, 256, (12, 16, 3), dtype=np.uint8)
    smooth = np.asarray(Image.fromarray(small).resize((512, 384), Image.Resampling.BICUBIC), dtype=np.float32)
    detail = rng.normal(0, 8, smooth.shape)
    return Image.fromarray(np.clip(smooth + detail, 0, 255).astype(np.uint8))


@pytest.mark.parametrize("op", ex.LEVELS)
def test_every_level_changes_the_image_and_levels_differ(op):
    ref = photo()
    results = [ex.APPLY[op](ref, level) for level in ex.LEVELS[op]]
    assert all(r.mode == "RGB" for r in results)
    assert all(r.size != ref.size or r.tobytes() != ref.tobytes() for r in results)
    assert len({(r.size, r.tobytes()) for r in results}) == len(results)


def test_flagged_and_accepted_rates_are_opposites():
    methods = ex.OURS + list(ex.BITS)
    scores = pd.DataFrame({m: [0.1, 0.2, 0.3, 0.9] for m in methods})
    scores = scores.assign(source_id=["a", "a", "b", "c"], set="x")
    thresholds = {m: 0.3 for m in methods}   # 0.3 itself is not flagged
    above = ex.rate_table(scores, ["set"], thresholds, below=False, seed=0)
    below = ex.rate_table(scores, ["set"], thresholds, below=True, seed=0)
    assert above["method"].tolist() == methods and (above["photos"] == 3).all()
    assert np.allclose(above["rate"], 0.25) and np.allclose(below["rate"], 0.75)
    assert (above["low"] <= above["rate"]).all() and (above["rate"] <= above["high"]).all()


def test_table_keeps_one_row_per_level_and_method():
    methods = ex.OURS + list(ex.BITS)
    frame = pd.DataFrame({m: [0.0, 1.0] for m in methods}).assign(
        source_id=["a", "b"], op="jpeg", level=[90, 50])
    table = ex.rate_table(frame, ["op", "level"], {m: 0.5 for m in methods}, below=False, seed=0)
    assert len(table) == 2 * len(methods)
    assert table.groupby("level")["rate"].first().to_dict() == {50: 1.0, 90: 0.0}
