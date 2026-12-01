import numpy as np
import pandas as pd
import pytest

from is_mlph_v3 import compare as cp


def frame(n=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n):
        rows += [{"source_id": p, "label": "benign", "split": "val", "good": rng.normal(0), "bad": rng.normal(0)}
                 for _ in range(4)]
        rows.append({"source_id": p, "label": "semantic_edit", "split": "val", "good": rng.normal(5),
                     "bad": rng.normal(0.3)})
    return pd.DataFrame(rows)


def test_better_worse_and_unclear():
    f = frame()
    cuts = cp.thresholds(f, ["good", "bad"])
    methods = {m: ([m], [cuts[m]]) for m in ("good", "bad")}
    methods["copy"] = methods["good"]
    table, diff = cp.compare(f, methods, ["good", "bad"], ["bad", "copy", "good"], n=200)
    verdict = diff[diff["metric"] == "auc"].set_index(["method", "against"])["verdict"]
    assert verdict["good", "bad"] == "better" and verdict["bad", "good"] == "worse"
    assert verdict["good", "copy"] == "unclear"
    assert table.set_index("method").loc["good", "edits"] == 40


def test_a_lower_fpr_is_called_better():
    f = frame()
    methods = {"low": (["good"], [5.0]), "high": (["good"], [-5.0])}
    _, diff = cp.compare(f, methods, ["low"], ["high"], n=100)
    by = diff.set_index("metric")["verdict"]
    assert by["fpr"] == "better" and by["tpr"] == "worse"


def test_seeds_are_averaged_and_also_shown_one_by_one():
    f = frame()
    methods = {"two": (["good", "bad"], [2.0, 2.0])}
    table, _ = cp.compare(f, methods, [], [], n=20)
    edits = f[f["label"] == "semantic_edit"]
    expected = np.mean([(edits["good"] > 2).mean(), (edits["bad"] > 2).mean()])
    assert np.isclose(table.at[0, "tpr"], expected)
    seeds = cp.seed_table(f, methods)
    assert seeds.at[0, "tpr_max"] > expected > seeds.at[0, "tpr_min"]


def test_thresholds_refuse_test_images():
    f = frame()
    f.loc[0, "split"] = "new_test"
    with pytest.raises(ValueError):
        cp.thresholds(f, ["good"])


def test_maps_change_grid_both_ways():
    small = np.arange(4).reshape(1, 2, 2).astype(float)
    big = cp.to_grid(small, 4)
    assert big[0, :2, 2:].tolist() == [[1, 1], [1, 1]] and (cp.to_grid(big, 2) == small).all()
    with pytest.raises(ValueError):
        cp.to_grid(np.zeros((1, 3, 3)), 4)


def test_the_map_cut_off_is_the_one_with_the_best_iou():
    target = np.zeros((3, 4, 4))
    target[:, 0] = 1
    prob = np.where(target == 1, 0.4, 0.2)
    cut, iou = cp.fit_map_cut(prob, target)
    assert 0.2 < cut <= 0.4 and iou == 1


def test_draws_use_whole_photos_and_are_repeatable():
    groups = np.repeat(np.arange(10), 3)
    a, b = cp.Resampler(groups, 5), cp.Resampler(groups, 5)
    assert all((x == y).all() for x, y in zip(a.draws, b.draws))
    assert all((np.bincount(groups[d], minlength=10) % 3 == 0).all() for d in a.draws)


def test_area_names():
    assert [cp.area_name(a) for a in (0.01, 0.1, 0.5, float("nan"))] == [
        "small (under 3%)", "medium (3-15%)", "large (over 15%)", "unknown"]
