"""Evaluation tables on hand-made scores."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval.report import (all_edits_table, area_table, attacker_table, detection_row,  # noqa: E402
                                 validation_thresholds)


def make(rows, split="test", dataset="sagi_d"):
    df = pd.DataFrame(rows, columns=["ref_id", "label", "m", "edit_area_fraction"])
    return df.assign(source_id=df["ref_id"], split=split, dataset=dataset)


TEST = make([("a", "benign", 0.1, 0), ("b", "benign", 0.6, 0),
             ("a", "semantic_edit", 0.9, 0.02), ("a", "semantic_edit", 0.3, 0.20),
             ("b", "semantic_edit", 0.8, 0.04), ("c", "semantic_edit", 0.2, 0.30),
             ("a", "harmless_regen", 0.4, 0)])


def test_thresholds_use_validation_benign_pairs_only():
    val = make([("v", "benign", x, 0) for x in np.arange(100) / 100]
               + [("v", "semantic_edit", 9.0, 0.1), ("v", "harmless_regen", 9.0, 0)], split="val")
    assert validation_thresholds(val, ["m"])["m"] == pytest.approx(0.98)
    with pytest.raises(ValueError, match="validation"):
        validation_thresholds(TEST, ["m"])
    with pytest.raises(ValueError, match="validation"):
        validation_thresholds(val.assign(dataset="magicbrush"), ["m"])


def test_detection_uses_the_given_threshold():
    row = detection_row(TEST, "m", 0.5, n_boot=200)
    assert (row["edits"], row["n_negatives"], row["photos"]) == (4, 2, 3)
    assert row["tpr"] == 0.5 and row["fpr"] == 0.5
    assert row["auc"] == pytest.approx(6 / 8)
    assert row["tpr_low"] <= row["tpr"] <= row["tpr_high"] and 0 < row["tpr_resamples"] <= 200


def test_harmless_copies_can_be_the_negatives():
    row = detection_row(TEST, "m", 0.5, n_boot=20, negative="harmless_regen")
    assert row["n_negatives"] == 1 and row["fpr"] == 0


def test_area_buckets_and_empty_buckets():
    t = area_table(TEST, ["m"], {"m": 0.5}).set_index("area")
    assert t["edits"].tolist() == [0, 1, 1, 0, 0, 2]
    assert t.loc["1-3%", "tpr"] == 1 and t.loc["over 15%", "tpr"] == 0
    assert np.isnan(t.loc["0-1%", "auc"])


def test_attacker_takes_the_lowest_score_of_each_reference():
    row = attacker_table(TEST, ["m"], {"m": 0.5}).iloc[0]
    # a: 0.3 evades, b: 0.8 is flagged, c: 0.2 evades
    assert row["refs"] == 3 and row["max_n"] == 2
    assert row["evasion_hardest"] == pytest.approx(2 / 3)
    assert row["evasion_all_edits"] == 0.5
    assert row["refs_n_2_or_more"] == 1 and row["evasion_hardest_n_2_or_more"] == 1


def test_ambiguous_edits_are_added_without_changing_the_negatives():
    left_out = make([("a", "ambiguous", 0.1, 0.02), ("d", "ambiguous", 0.7, 0.02)])
    t = all_edits_table(TEST, left_out, ["m"], {"m": 0.5}, 100).set_index("edits_used")
    assert t.loc["all real edits", "edits"] == 6 and t.loc["ambiguous edits only", "edits"] == 2
    assert t.loc["all real edits", "tpr"] == pytest.approx(3 / 6)
    assert t.loc["ambiguous edits only", "tpr"] == 0.5
    assert (t["n_negatives"] == 2).all() and (t["fpr"] == 0.5).all()   # harmless copies are not added
    none = all_edits_table(TEST, left_out.iloc[:0], ["m"], {"m": 0.5}, 100)
    assert none["edits_used"].tolist() == ["all real edits"] and none["edits"].tolist() == [4]
    with pytest.raises(ValueError, match="ambiguous"):
        all_edits_table(TEST, TEST, ["m"], {"m": 0.5}, 100)
