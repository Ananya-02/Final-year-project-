import pytest

from is_mlph_v3 import results as res
from scripts_v3 import evaluate as ev
from tests.v3.test_results import MODELS, data  # noqa: F401


@pytest.fixture
def frozen(data):  # noqa: F811
    frame = res.join(*data)
    fitted = res.fit_all(frame, MODELS)
    fitted["cuts"]["v2_original"] = {m: 0.5 for m in res.BASELINES}
    return frame, {"models": MODELS, **fitted}


def test_every_table_is_made_for_every_threshold(frozen):
    frame, design = frozen
    frame = frame.assign(split="new_test", generator="tool")
    tables = ev.evaluate(frame, design, n=20)
    assert set(tables) == {"detection", "differences", "seeds", "tpr_by_size", "tpr_by_tool", "fpr_by_change",
                           "fpr_by_harmless", "localization", "localization_differences", "classes",
                           "classes_differences"}
    det = tables["detection"]
    assert set(det["point"]) == {"all_benign", "standard", "v2_original"}
    assert set(det["negatives"]) == {"benign", "harmless_regen"}
    benign = det[det["negatives"] == "benign"].set_index(["point", "method"])
    assert benign.at[("all_benign", "v2_hash"), "n_negatives"] == 120
    assert benign.at[("standard", "v2_hash"), "n_negatives"] == 80        # no strong changes
    assert benign.at[("v2_original", "small_hash"), "tpr"] == benign.at[("standard", "small_hash"), "tpr"]
    kinds = tables["fpr_by_change"]
    assert "hard:blur2" in set(kinds[kinds["point"] == "all_benign"]["kind"])
    assert "hard:blur2" not in set(kinds[kinds["point"] == "standard"]["kind"])


def test_the_thresholds_come_from_the_frozen_design_and_not_from_the_test(frozen):
    frame, design = frozen
    frame = frame.assign(split="new_test", generator="tool")
    design["cuts"] = {**design["cuts"], "all_benign": {k: 1e9 for k in design["cuts"]["all_benign"]}}
    det = ev.evaluate(frame, design, n=5)["detection"]
    assert (det[det["point"] == "all_benign"]["tpr"] == 0).all()


def test_edits_without_masks_still_get_detection_results(frozen):
    frame, design = frozen
    frame = frame.assign(split="new_test", generator="tool", grid=None, area=float("nan"), size="unknown")
    tables = ev.evaluate(frame, design, n=5)
    assert "localization" not in tables and len(tables["detection"])
    assert list(tables["tpr_by_size"]["size"].unique()) == ["unknown"]


def test_the_evaluation_is_refused_without_a_frozen_design(monkeypatch):
    def refuse():
        raise SystemExit("not frozen")

    monkeypatch.setattr(ev, "require_frozen", refuse)
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--set", "new"])
    with pytest.raises(SystemExit, match="not frozen"):
        ev.main()
