import pandas as pd
import pytest

from scripts_v3.attack_rule import compare_attacks


def worst(missed, caught=None):
    n = len(missed)
    caught = caught or [True] * n
    return pd.DataFrame({"image_id": range(n), "source_id": range(n), "score": "head", "eps": 2, "cut": 0.5,
                         "before": [0.9 if c else 0.1 for c in caught],
                         "after": [0.1 if m else 0.8 for m in missed]})


def test_a_clear_improvement_and_no_difference():
    base = worst([True] * 20)
    good = compare_attacks(base, worst([False] * 15 + [True] * 5), "head", 2)
    assert good["difference"] == pytest.approx(-0.75) and good["clear"]
    assert not compare_attacks(base, base, "head", 2)["clear"]


def test_only_edits_caught_by_both_models_count():
    r = compare_attacks(worst([True] * 20), worst([False] * 20, [True] * 8 + [False] * 12), "head", 2)
    assert r["caught_by_both"] == 8 and r["success_other"] == 0 and not r["clear"]      # fewer than 10 edits
    assert not compare_attacks(worst([True] * 3), worst([True] * 3, [False] * 3), "head", 2)["clear"]


def test_other_edits_are_refused():
    with pytest.raises(ValueError):
        compare_attacks(worst([True] * 5), worst([True] * 4), "head", 2)
