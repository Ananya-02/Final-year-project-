"""Label check sheets use training rows only, and the median labels match their own rule."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.labels import apply_rule, fit_rule  # noqa: E402
from scripts.make_median_labels import median_labels  # noqa: E402
from scripts.view_labels import groups  # noqa: E402


@pytest.fixture()
def labelled():
    base = {"dataset": "sagi_d", "split": "train"}
    raw = pd.concat([pd.DataFrame({**base, "kind": "harmless", "delta_raw": np.linspace(0, 0.1, 101)}),
                     pd.DataFrame({**base, "kind": "edit", "delta_raw": np.linspace(0.02, 0.42, 101)})],
                    ignore_index=True)
    rule = fit_rule(raw)
    return apply_rule(raw, rule), rule


def test_sheets_follow_the_fixed_rules(labelled):
    df, rule = labelled
    g = groups(df, rule.tau_raw, seed=1, count=5)
    assert all(len(rows) == 5 for rows in g.values())
    assert g["semantic_closest_to_tau"]["delta_raw"].min() >= rule.tau_raw
    assert g["semantic_closest_to_tau"]["delta_raw"].max() < g["semantic_random"]["delta_raw"].max()
    assert (g["ambiguous_closest_to_tau"]["delta_raw"] < rule.tau_raw).all()
    assert g["harmless_highest_delta"]["delta_raw"].max() == pytest.approx(0.1)
    again = groups(df, rule.tau_raw, seed=1, count=5)
    assert all(g[k].equals(again[k]) for k in g)


def test_sheets_refuse_test_rows(labelled):
    df, rule = labelled
    df.loc[0, "split"] = "test"
    with pytest.raises(ValueError, match="training rows"):
        groups(df, rule.tau_raw, seed=1)


def test_median_labels_use_the_median_as_tau_and_keep_the_scaling(labelled):
    df, rule = labelled
    out, new = median_labels(df, rule.to_dict())
    assert new["tau_raw"] == rule.median_raw and (new["low"], new["high"]) == (rule.low, rule.high)
    assert new["tau_scaled"] == pytest.approx(float(rule.scale(rule.median_raw)))
    edits = out[out["kind"] == "edit"]
    assert set(edits["label"]) == {"harmless_regen", "semantic_edit"}
    assert edits.loc[edits["label"] == "semantic_edit", "delta_raw"].min() >= rule.median_raw


def test_a_mismatch_between_labels_and_rule_is_an_error(labelled):
    df, rule = labelled
    with pytest.raises(ValueError, match="does not match"):
        median_labels(df, {**rule.to_dict(), "median_raw": 0.9})
