import numpy as np
import pandas as pd
import pytest
from PIL import Image

from is_mlph_v3.store import Store
from is_mlph_v4.colour import cell_stats, relative_mean
from is_mlph_v4.guard import guard_v4, require_frozen_v4
from is_mlph_v4.store import ColourStore
from scripts_v4 import compare_features, make_zips


def test_cell_stats_of_a_uniform_image():
    stats = cell_stats(Image.new("RGB", (64, 64), (255, 0, 51)), grid=4)
    assert stats.shape == (4, 4, 6) and stats.dtype == np.float16
    assert np.allclose(stats[..., :3], [1.0, 0.0, 0.2], atol=1e-3) and np.allclose(stats[..., 3:], 0, atol=1e-5)


def test_cell_stats_needs_equal_square_cells():
    with pytest.raises(ValueError):
        cell_stats(Image.new("RGB", (64, 48)), grid=4)


def test_relative_mean_ignores_a_uniform_brightness_shift():
    rng = np.random.default_rng(0)
    arr = rng.integers(20, 200, (64, 64, 3)).astype(np.uint8)
    a = relative_mean(cell_stats(Image.fromarray(arr), 8))
    b = relative_mean(cell_stats(Image.fromarray(arr + 30), 8))
    assert np.abs(a - b).max() < 2e-3


def test_a_small_pixel_change_moves_no_cell_mean_more_than_its_size():
    rng = np.random.default_rng(1)
    arr = rng.integers(10, 245, (64, 64, 3)).astype(np.int16)
    attacked = np.clip(arr + rng.integers(-2, 3, arr.shape), 0, 255).astype(np.uint8)
    a = cell_stats(Image.fromarray(arr.astype(np.uint8)), 8)[..., :3].astype(np.float32)
    b = cell_stats(Image.fromarray(attacked), 8)[..., :3].astype(np.float32)
    assert np.abs(a - b).max() <= 2 / 255 + 1e-3      # float16 storage adds at most about 5e-4


def _add(store, ids, colour=True):
    feats = np.arange(len(ids) * 5 * 4, dtype=np.int64).reshape(len(ids), 5, 4).astype(np.int8)
    grids = np.zeros((len(ids), 2, 2), np.uint8)
    col = np.full((len(ids), 2, 2, 6), 0.5, np.float16) if colour else None
    store.add(ids, feats, grids, [], col)
    return feats


def test_colour_store_round_trip_and_v3_can_read_it(tmp_path):
    store = ColourStore(tmp_path)
    feats = _add(store, ["a", "b"])
    again = ColourStore(tmp_path)
    assert np.array_equal(again.get("b"), feats[1]) and again.colour("a").shape == (2, 2, 6)
    assert np.array_equal(Store(tmp_path).get("a"), feats[0])
    with pytest.raises(ValueError):
        _add(store, ["c"], colour=False)


def test_compare_finds_identical_stores_identical(tmp_path):
    a, b = ColourStore(tmp_path / "a"), ColourStore(tmp_path / "b")
    _add(a, ["x", "y"])
    _add(b, ["x", "y"])
    df = compare_features.compare(a, b)
    assert len(df) == 2 and (df["same_int8"] == 1).all() and (df["cls_cosine"] > 0.9999).all()


def test_v4_guard_allows_training_and_blocks_tests_before_the_freeze(tmp_path):
    guard_v4(["train", "val"], root=tmp_path)
    with pytest.raises(SystemExit, match="FROZEN_v4"):
        guard_v4(["train", "fresh_test"], root=tmp_path)
    with pytest.raises(SystemExit):
        require_frozen_v4(tmp_path)


def test_zips_refuse_disc21_and_missing_files():
    with pytest.raises(SystemExit, match="forbidden"):
        make_zips.check_paths(["data/disc21/images/a.jpg"])
    with pytest.raises(SystemExit, match="missing"):
        make_zips.check_paths(["data/v3/no_such_file.png"])


def test_files_of_collects_every_path_column_once():
    df = pd.DataFrame({"ref_path": ["a", "a"], "query_path": ["b", ""], "mask_path": ["", "c"],
                       "donor_path": ["", ""], "donor_mask": ["d", ""]})
    assert make_zips.files_of(df) == {"a", "b", "c", "d"}
