import pandas as pd
import pytest

from scripts_v3 import screen
from scripts_v3.run_experiments import plan


def table(**changes):
    rows = []
    for run, seed in plan():
        row = {"run": run, "seed": seed, "head_selection": 0.80, "head_fpr_harmless": 0.05, "iou": 0.30}
        if run == "g16_1152":
            row["head_selection"] = {2522: 0.80, 11: 0.82, 77: 0.78}[seed]
            row["head_fpr_harmless"] = {2522: 0.05, 11: 0.06, 77: 0.04}[seed]
            row["iou"] = {2522: 0.30, 11: 0.29, 77: 0.31}[seed]
        if seed == 2522:
            row.update(changes.get(run, {}))
        rows.append(row)
    return pd.DataFrame(rows)


def test_a_change_must_beat_every_base_seed():
    d = screen.decide(table(attention={"head_selection": 0.81}, no_rank={"head_selection": 0.83}))
    assert d["adopted"] == ["no_rank"]                 # 0.81 beats two seeds, but not all three


def test_a_tie_with_the_best_seed_is_not_adopted():
    assert screen.decide(table(attention={"head_selection": 0.82}))["adopted"] == []


@pytest.mark.parametrize("worse", [{"head_fpr_harmless": 0.061}, {"iou": 0.289}])
def test_more_harmless_false_alarms_or_worse_maps_block_a_change(worse):
    assert screen.decide(table(attention={"head_selection": 0.95, **worse}))["adopted"] == []
    assert screen.decide(table(attention={"head_selection": 0.95}))["adopted"] == ["attention"]


def test_unseen_source_runs_sizes_and_feature_attack_are_never_adopted_this_way():
    good = {"head_selection": 0.99}
    d = screen.decide(table(only_sagid=good, without_pipe=good, g16_2048=good, feature_attack=good))
    assert d["adopted"] == [] and d["feature_attack_within_base"]


def test_the_better_640_bit_grid_is_chosen():
    assert screen.decide(table(g8_640={"head_selection": 0.7}, g16_640={"head_selection": 0.75}))["small_hash"] == "g16_640"
    assert screen.decide(table(g8_640={"head_selection": 0.76}, g16_640={"head_selection": 0.75}))["small_hash"] == "g8_640"


def test_three_base_seeds_are_needed():
    t = table()
    with pytest.raises(ValueError):
        screen.decide(t[~((t["run"] == "g16_1152") & (t["seed"] == 77))])
