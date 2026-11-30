"""Cache resume, crash safety and id handling, with a fake feature extractor."""
from pathlib import Path
import importlib.util
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402

spec = importlib.util.spec_from_file_location("extract_features", ROOT / "scripts" / "extract_features.py")
ef = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ef)


def feats(n, value=1.0):
    return np.full((n, 3, 4), value, dtype=np.float16)


def mean_colour(images):
    return np.stack([np.full((2, 2), np.asarray(im).mean() / 255, dtype=np.float16) for im in images])


def test_reopened_cache_returns_the_right_entry(tmp_path):
    cache = FeatureCache(tmp_path)
    cache.add(["a", "b"], np.concatenate([feats(1, 1), feats(1, 2)]))
    cache.add(["c"], feats(1, 3))
    again = FeatureCache(tmp_path)
    assert len(again) == 3 and [again.get(k)[0, 0] for k in "abc"] == [1, 2, 3]


def test_array_without_an_index_is_ignored_and_replaced(tmp_path):
    cache = FeatureCache(tmp_path)
    cache.add(["a"], feats(1))
    np.save(tmp_path / "shard_00001.npy", feats(5, 9))  # crash after the array, before the index
    again = FeatureCache(tmp_path)
    assert len(again) == 1
    again.add(["b"], feats(1, 2))
    assert FeatureCache(tmp_path).get("b")[0, 0] == 2


def test_bad_input_is_refused(tmp_path):
    cache = FeatureCache(tmp_path)
    cache.add(["a"], feats(1))
    for ids, values in ((["a"], feats(1)), (["x", "x"], feats(2)), (["y"], feats(2)),
                        (["z"], feats(1, np.nan)), (["w"], feats(1).astype(np.float32))):
        with pytest.raises(ValueError):
            cache.add(ids, values)
    assert len(cache) == 1


def make_items(folder, n=7):
    rows = []
    for i in range(n):
        path = folder / f"{i}.png"
        Image.new("RGB", (32, 24), (i * 30,) * 3).save(path)
        rows += [{"id": f"{i}", "path": str(path), "op": "none"},
                 {"id": f"{i}#jpeg90", "path": str(path), "op": "jpeg90"}]
    return pd.DataFrame(rows)


def test_run_resumes_after_a_crash_without_repeating_work(tmp_path):
    items = make_items(tmp_path)
    seen = []

    def crash_on_third_call(images):
        if len(seen) == 2:
            raise RuntimeError("simulated crash")
        seen.append(len(images))
        return mean_colour(images)

    with pytest.raises(RuntimeError, match="simulated crash"):
        ef.run(items, FeatureCache(tmp_path / "c"), crash_on_third_call, shard=4, batch=4, workers=2)
    assert len(FeatureCache(tmp_path / "c")) == 8  # two complete shards were kept

    res = ef.run(items, FeatureCache(tmp_path / "c"), mean_colour, shard=4, batch=4, workers=2)
    cache = FeatureCache(tmp_path / "c")
    assert res["done"] == 6 and len(cache) == 14
    for i in range(7):  # each id has the features of its own image
        assert abs(float(cache.get(str(i))[0, 0]) - i * 30 / 255) < 0.01


def test_unreadable_file_is_reported_and_not_cached(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    items = pd.DataFrame([{"id": "bad", "path": str(bad), "op": "none"}])
    res = ef.run(items, FeatureCache(tmp_path / "c"), mean_colour, shard=4, batch=4, workers=1)
    assert res["done"] == 0 and len(res["failed"]) == 1


def test_items_cover_each_reference_once_plus_all_queries():
    df = pd.DataFrame([
        {"image_id": "e1", "ref_id": "r", "ref_path": "r.png", "query_path": "e1.png", "op": "none"},
        {"image_id": "e2", "ref_id": "r", "ref_path": "r.png", "query_path": "e2.png", "op": "none"},
        {"image_id": "r#webp75", "ref_id": "r", "ref_path": "r.png", "query_path": "r.png", "op": "webp75"}])
    items = ef.build_items(df)
    assert sorted(items["id"]) == ["e1", "e2", "r", "r#webp75"]
