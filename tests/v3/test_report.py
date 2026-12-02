import json

import pandas as pd
import pytest

from is_mlph_v3 import results as res
from scripts_v3 import evaluate as ev
from scripts_v3 import report as rp
from tests.v3.test_results import MODELS, data  # noqa: F401


@pytest.fixture
def finished(data, tmp_path):  # noqa: F811
    """A folder laid out exactly as evaluate.main() writes it, from the fake data."""
    frame = res.join(*data)
    fitted = res.fit_all(frame, MODELS)
    fitted["cuts"]["v2_original"] = {m: 0.5 for m in res.BASELINES}
    frozen = {"models": MODELS, "bits": {"small": 640}, "main_score": {"small": "head"}, **fitted}
    frame = frame.assign(split="new_test", generator="tool", set="d")
    tables = {}
    for name, g in {"d": frame, "all_sets": frame}.items():
        for table, values in ev.evaluate(g, frozen, n=20).items():
            tables.setdefault(table, []).append(values.assign(data=name, edits_counted="labelled"))
    folder = tmp_path / "final_new"
    folder.mkdir()
    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(folder / f"{name}.csv", index=False)
    about = {"set": "new", "post_hoc": False, "images": len(frame), "photos": 40, "resamples": 20}
    (folder / "about.json").write_text(json.dumps(about), encoding="utf-8")
    return folder, frozen


def test_the_report_shows_the_measured_numbers_and_the_main_score(finished):
    folder, frozen = finished
    text = rp.write(folder, frozen)
    det = pd.read_csv(folder / "detection.csv")
    row = det[(det["method"] == "small_head") & (det["data"] == "d") & (det["point"] == "all_benign")
              & (det["negatives"] == "benign")].iloc[0]
    assert rp.with_interval(row, "tpr") in text
    assert "v3 small head, 640 bits (main score)" in text
    assert "POST-HOC" not in text
    for title in ("TPR on edits", "FPR on harmless AI copies", "Paired differences", "TPR by edit size",
                  "FPR by benign change", "Localization", "Three classes", "Spread between seeds"):
        assert title in text


def test_the_old_tests_are_labelled_post_hoc(finished):
    folder, frozen = finished
    about = json.loads((folder / "about.json").read_text(encoding="utf-8"))
    (folder / "about.json").write_text(json.dumps({**about, "set": "old", "post_hoc": True}), encoding="utf-8")
    assert "**POST-HOC.**" in rp.write(folder, frozen)


def test_v3_models_come_first_with_the_main_score_first():
    frozen = {"main_score": {"a": "hash", "b": "head"}}
    names = ["sharpness", "b_hash", "v2_hash", "a_head", "b_head", "a_hash", "pdq", "v2_head"]
    assert rp.order(names, frozen) == ["a_hash", "a_head", "b_head", "b_hash", "v2_hash", "v2_head", "sharpness",
                                       "pdq"]
