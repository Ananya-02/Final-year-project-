"""The practice run must never touch real test data, and must not put one photo in both halves."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.practice_run import SCORES, TARGET, practice_labels  # noqa: E402


def make():
    rows = [{"image_id": f"{s}{i}{k}", "source_id": f"{s}{i}", "dataset": "sagi_d", "split": s}
            for s in ("train", "val", "test") for i in range(8) for k in range(3)]
    rows += [{"image_id": f"m{i}", "source_id": f"m{i}", "dataset": "magicbrush", "split": "external_test"}
             for i in range(5)]
    return pd.DataFrame(rows)


def test_only_validation_photos_are_used():
    out = practice_labels(make(), seed=0)
    assert len(out) == 24 and out["source_id"].str.startswith("val").all()


def test_the_halves_hold_different_photos_and_are_repeatable():
    out = practice_labels(make(), seed=0)
    halves = {s: set(g["source_id"]) for s, g in out.groupby("split")}
    assert len(halves["val"]) == len(halves["test"]) == 4 and not halves["val"] & halves["test"]
    assert out.equals(practice_labels(make(), seed=0))


def test_too_few_photos_is_an_error():
    with pytest.raises(ValueError, match="too few"):
        practice_labels(make().query("source_id in ['val0', 'val1']"), seed=0)


def test_practice_files_cannot_replace_the_real_ones():
    assert TARGET != "data/labeled.parquet" and SCORES != "baseline_scores"
