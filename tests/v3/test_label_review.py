import numpy as np
import pandas as pd
import pytest

from scripts_v3 import label_review as lr


def items():
    rows = []
    for d in ("pipe", "sagi_d"):
        for label, recipe in (("benign", "benign:jpeg:1"), ("semantic_edit", "file"), ("ambiguous", "file"),
                              ("harmless_regen", "ai:taesd:full"), ("semantic_edit", "made:1"), ("ref", "ref")):
            rows += [{"dataset": d, "label": label, "recipe": recipe, "image_id": f"{d}{label}{recipe}{i}"}
                     for i in range(20)]
    return pd.DataFrame(rows)


def test_groups_have_equal_sizes_and_the_choice_is_repeatable():
    a, b = lr.choose(items(), 5), lr.choose(items(), 5)
    assert a["image_id"].tolist() == b["image_id"].tolist()
    assert set(a["group"].value_counts()) == {5} and "ref" not in set(a["label"])
    assert len(a["group"].unique()) == 9


def test_page_does_not_show_labels_or_sources():
    text = lr.page([{"number": 1, "ref": "data:x", "query": "data:y"}])
    for word in ("semantic_edit", "harmless_regen", "ambiguous", "sagi", "pipe", "taesd", "made-up", "@@"):
        assert word not in text
    assert text.count('type="radio"') == len(lr.ANSWERS) and "http" not in text


def key():
    return pd.DataFrame({"number": [1, 2, 3, 4], "image_id": list("abcd"),
                         "label": ["semantic_edit", "semantic_edit", "harmless_regen", "ambiguous"],
                         "group": ["edits", "edits", "copies", "unclear"]})


def write(path, answers):
    pd.DataFrame({"number": range(1, len(answers) + 1), "answer": answers}).to_csv(path, index=False)
    return path


def test_only_shared_answers_count_and_ambiguous_items_are_not_called_wrong(tmp_path):
    a = write(tmp_path / "a.csv", ["semantic", "none", "harmless", "semantic"])
    b = write(tmp_path / "b.csv", ["semantic", "none", "semantic", "semantic"])
    res = lr.score([a, b], key())
    groups = {g["group"]: g for g in res["groups"]}
    assert res["agreement"] == 0.75
    assert groups["edits"]["label_not_supported"] == 1 and groups["edits"]["share_not_supported"] == 0.5
    assert "copies" not in groups                     # the reviewers disagreed, so nothing is decided
    assert "label_not_supported" not in groups["unclear"]


def test_unsure_answers_do_not_count_against_a_label(tmp_path):
    res = lr.score([write(tmp_path / "a.csv", ["unsure", "semantic", "none", "unsure"])], key())
    edits = next(g for g in res["groups"] if g["group"] == "edits")
    assert edits["label_not_supported"] == 0 and edits["unsure"] == 1 and "kappa" not in res


def test_bad_files_are_refused(tmp_path):
    with pytest.raises(SystemExit):
        lr.score([write(tmp_path / "a.csv", ["maybe"])], key())
    with pytest.raises(SystemExit):
        lr.score([write(tmp_path / "b.csv", ["none"] * 9)], key())


def test_kappa_and_interval():
    a = pd.Series(["none", "semantic", "none", "semantic"])
    assert lr.kappa(a, a) == 1
    assert abs(lr.kappa(a, pd.Series(["none", "none", "semantic", "semantic"]))) < 1e-9
    low, high = lr.wilson(0, 12)
    assert low == 0 and 0.2 < high < 0.3 and np.isclose(lr.wilson(12, 12)[1], 1)
