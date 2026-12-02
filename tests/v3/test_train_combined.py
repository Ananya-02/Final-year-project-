import pytest
import yaml

from scripts_v3 import train
from scripts_v3 import train_combined as tc


def combos(tmp_path, spec):
    path = tmp_path / "combined.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


@pytest.mark.parametrize("change", ["no_mixer", "attention", "simple_head", "v2_score_weights", "no_rank",
                                    "no_made_up", "no_processed_edits", "no_taesd", "feature_attack"])
def test_one_change_on_the_base_size_equals_that_change_run(tmp_path, change):
    path = combos(tmp_path, {"x": {"size": "g16_1152", "changes": [change]}})
    assert tc.combined_settings("x", 11, list_path=path) == train.settings(change, 11)


def test_changes_are_put_together_and_lists_are_joined(tmp_path):
    path = combos(tmp_path, {"x": {"size": "g16_640", "changes": ["no_made_up", "no_taesd", "no_rank"]}})
    cfg = tc.combined_settings("x", None, list_path=path)
    assert cfg["model"]["cell_bits"] == 2 and cfg["model"]["grid"] == 16          # from the size run
    assert cfg["train"]["drop_recipes"] == ["ai", "made"]
    assert cfg["train"]["weights"]["rank"] == 0.0 and cfg["train"]["weights"]["cls"] == 1.0
    assert cfg["train"]["seed"] == 2522


def test_two_changes_that_disagree_are_refused(tmp_path):
    path = combos(tmp_path, {"x": {"size": "g16_640", "changes": ["no_mixer", "attention"]}})
    with pytest.raises(SystemExit, match="mixer"):
        tc.combined_settings("x", None, list_path=path)


def test_unknown_runs_and_empty_combinations_are_refused(tmp_path):
    path = combos(tmp_path, {"x": {"size": "g16_640", "changes": []}, "y": {"size": "g16_640", "changes": ["z"]}})
    for run, message in (("x", "at least one"), ("y", "not a change"), ("w", "not in")):
        with pytest.raises(SystemExit, match=message):
            tc.combined_settings(run, None, list_path=path)
