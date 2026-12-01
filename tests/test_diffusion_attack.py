"""Phase 8 code without the model: prompts, photo limits, settings check and the evasion table."""
import numpy as np
import pandas as pd
import pytest

from is_mlph.utils.config import load_config
from scripts.diffusion_attack import (SETTINGS, add_prompts, check_settings, evasion_table,
                                      photos_that_fit, pick_edits)

LIMITS = {"photos": 60, "seeds": 4, "max_seconds_per_image": 240, "max_hours": 6}


@pytest.mark.parametrize("seconds,photos", [(241, 0), (240, 22), (120, 45), (90, 60), (30, 60)])
def test_photos_that_fit(seconds, photos):
    assert photos_that_fit(seconds, LIMITS) == photos
    assert photos * LIMITS["seeds"] * seconds <= LIMITS["max_hours"] * 3600


def frames():
    edits = pd.DataFrame({
        "dataset": "sagi_d", "label": ["semantic_edit"] * 4 + ["ambiguous", "semantic_edit"],
        "split": ["test"] * 5 + ["train"], "source_id": ["p1", "p1", "p2", "p3", "p4", "p5"],
        "image_id": [f"sagid/{n}" for n in "abcdef"]})
    index = pd.DataFrame({"img_path": [rf"sagid\test\x\image\{n}.jpg" for n in "abcdef"],
                          "prompt": ["cat", "dog", "tree", None, "car", "bus"]})
    return edits, index


def test_edits_without_a_prompt_are_left_out():
    edits, index = frames()
    out = add_prompts(edits, index)
    assert dict(zip(out["image_id"], out["prompt"])) == {
        "sagid/a": "cat", "sagid/b": "dog", "sagid/c": "tree", "sagid/e": "car", "sagid/f": "bus"}


def test_one_semantic_edit_per_photo_from_the_right_split():
    edits, index = frames()
    out = pick_edits(edits, index, "test", 60, 0)
    assert sorted(out["source_id"]) == ["p1", "p2"]
    # fewer photos must be the start of the same list, so a resumed run uses the same photos
    assert pick_edits(edits, index, "test", 1, 0)["image_id"].tolist() == out["image_id"].tolist()[:1]


def test_images_made_with_other_settings_are_not_reused(tmp_path):
    path = tmp_path / "new" / "settings.json"
    check_settings(path, {"steps": 10})
    check_settings(path, {"steps": 10})
    with pytest.raises(SystemExit):
        check_settings(path, {"steps": 12})


def test_evasion_ignores_images_that_are_not_semantic_edits():
    res = pd.DataFrame({"source_id": ["a", "a", "b", "b"], "ref_id": ["a", "a", "b", "b"],
                        "label": ["semantic_edit", "semantic_edit", "semantic_edit", "not_counted"],
                        "m": [0.9, 0.1, 0.9, 0.0]})
    row = evasion_table(res, ["m"], {"m": 0.5}, 200, 0).iloc[0]
    assert row["refs"] == 2
    assert np.isclose(row["evasion_hardest"], 0.5)        # photo b's low score must not count
    assert np.isclose(row["evasion_all_edits"], 1 / 3)
    assert 0 <= row["evasion_hardest_low"] <= 0.5 <= row["evasion_hardest_high"] <= 1


def test_config_follows_the_plan():
    d = load_config()["diffusion"]
    assert d["size"] == 384 and 8 <= d["steps"] <= 12 and d["photos"] <= 60 and d["seeds"] == 4
    assert d["max_seconds_per_image"] == 240 and all(k in d for k in SETTINGS)
