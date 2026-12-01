"""Results summary: fair verdicts, missing parts are listed, and other text is never changed."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval.summary import BEGIN, END, build, insert, markdown, paired_auc_difference  # noqa: E402


def scores(strong_edit, weak_edit, n=60):
    rng = np.random.default_rng(0)
    edit = np.tile([False, True], n)
    return pd.DataFrame({"label": np.where(edit, "semantic_edit", "benign"),
                         "source_id": np.repeat([f"p{i}" for i in range(n)], 2),
                         "a": rng.normal(size=2 * n) + edit * strong_edit,
                         "b": rng.normal(size=2 * n) + edit * weak_edit})


def test_verdicts_need_the_whole_interval_on_one_side():
    df = scores(4, 0)
    assert paired_auc_difference(df, "a", "b", 200)["verdict"] == "clearly better"
    assert paired_auc_difference(df, "b", "a", 200)["verdict"] == "clearly worse"
    same = paired_auc_difference(df, "a", "a", 200)
    assert same["difference"] == 0 and same["verdict"] == "no clear difference"
    assert paired_auc_difference(scores(1, 1), "a", "b", 200)["verdict"] == "no clear difference"


def test_only_the_marked_part_is_replaced():
    first = insert("# Results\nhand-written note\n", "one")
    second = insert(first + "\nlater note\n", "two")
    assert "hand-written note" in second and "later note" in second
    assert "two" in second and "\none\n" not in second and second.count(BEGIN) == second.count(END) == 1
    with pytest.raises(ValueError, match="markers"):
        insert(f"text {BEGIN}", "x")


def test_missing_parts_are_listed_and_never_filled_in(tmp_path):
    text, missing = build(tmp_path, ["main", "bits_256"], n_boot=10)
    assert any("Detection" in m for m in missing) and "evaluation of bits_256" in missing
    assert all(m in text for m in missing) and "None." not in text


def test_nan_is_written_as_not_available():
    assert "| n/a |" in markdown(pd.DataFrame({"x": [np.nan]}))


def test_paired_difference_can_use_harmless_copies_as_negatives():
    df = scores(4, 0).replace({"label": {"benign": "harmless_regen"}})
    assert paired_auc_difference(df, "a", "b", 200, negative="harmless_regen")["verdict"] == "clearly better"
