"""Label rule: train-only tau, edits below tau are ambiguous, and the median rule stays separate."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.labels import apply_rule, fit_rule  # noqa: E402


def rows(kind, values, dataset="sagi_d", split="train"):
    return pd.DataFrame({"dataset": dataset, "split": split, "kind": kind, "delta_raw": values})


def training():
    return pd.concat([rows("harmless", np.linspace(0.00, 0.10, 101)),
                      rows("edit", np.linspace(0.02, 0.42, 101))], ignore_index=True)


def test_tau_is_the_harmless_percentile():
    rule = fit_rule(training())
    assert rule.tau_raw == pytest.approx(0.095)
    assert rule.median_raw == pytest.approx(0.22)
    assert rule.n_harmless == rule.n_edits == 101


def test_validation_test_and_other_datasets_cannot_change_the_rule():
    extra = pd.concat([rows("harmless", [0.9] * 500, split="val"), rows("edit", [0.9] * 500, split="test"),
                       rows("harmless", [0.9] * 500, dataset="magicbrush", split="external_test")])
    assert fit_rule(pd.concat([training(), extra], ignore_index=True)) == fit_rule(training())


def test_low_edits_are_ambiguous_and_never_harmless():
    rule = fit_rule(training())
    out = apply_rule(rows("edit", [0.01, rule.tau_raw, 0.30, np.nan]), rule)
    assert out["label"].tolist() == ["ambiguous", "semantic_edit", "semantic_edit", "ambiguous"]


def test_harmless_copies_keep_their_label_even_with_a_high_delta():
    out = apply_rule(rows("harmless", [0.01, 0.50, np.nan]), fit_rule(training()))
    assert out["label"].tolist() == ["harmless_regen"] * 3


def test_median_rule_is_kept_in_its_own_column():
    out = apply_rule(rows("edit", [0.15, 0.30, np.nan]), fit_rule(training()))
    assert out["label"].tolist() == ["semantic_edit", "semantic_edit", "ambiguous"]
    assert out["label_median"].tolist() == ["harmless_regen", "semantic_edit", "ambiguous"]


def test_scaled_delta_stays_between_0_and_1_and_matches_tau():
    rule = fit_rule(training())
    out = apply_rule(rows("edit", [-1.0, 0.22, 5.0]), rule)
    assert out["semantic_delta"].iloc[0] == 0 and out["semantic_delta"].iloc[2] == 1
    assert out["semantic_delta"].iloc[1] == pytest.approx(0.5)
    assert 0 < rule.tau_scaled < 1


def test_too_few_training_rows_is_an_error():
    with pytest.raises(ValueError, match="too few"):
        fit_rule(rows("edit", [0.1] * 50))
