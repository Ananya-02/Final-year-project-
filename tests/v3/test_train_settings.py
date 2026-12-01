import pandas as pd
import pytest
import yaml

from is_mlph.utils.config import ROOT
from is_mlph_v3.model import ModelConfig
from is_mlph_v3.training import TrainConfig, build
from scripts_v3 import train as tr

PLAN = yaml.safe_load((ROOT / "configs_v3" / "experiments.yaml").read_text(encoding="utf-8"))
RUNS = [r for g in tr.GROUPS for r in PLAN[g]]


@pytest.mark.parametrize("run", RUNS)
def test_every_planned_run_can_be_built(run):
    cfg = tr.settings(run, None)
    build(cfg["model"])
    TrainConfig(**cfg["train"])
    assert cfg["train"]["seed"] == PLAN["seeds"][0]


def test_changing_one_weight_keeps_the_others():
    a, b = tr.settings("g16_1152", 5)["train"], tr.settings("no_rank", 5)["train"]
    assert b["weights"] == {**a["weights"], "rank": 0.0}
    assert {k: v for k, v in a.items() if k != "weights"} == {k: v for k, v in b.items() if k != "weights"}


def test_planned_hash_sizes():
    for run, bits in (("g8_640", 640), ("g16_640", 640), ("g16_1152", 1152), ("g16_2048", 2048)):
        assert ModelConfig(**tr.settings(run, None)["model"]).total_bits == bits


def test_unseen_pipe_runs_also_leave_out_edits_made_with_pipe_objects():
    for run in ("only_sagid", "without_pipe"):
        cfg = tr.settings(run, None)["train"]
        assert "pipe" in cfg["drop_datasets"] and "made" in cfg["drop_recipes"]


def test_unknown_run_stops():
    with pytest.raises(SystemExit):
        tr.settings("does_not_exist", None)


def test_the_fingerprint_changes_with_the_data_but_not_with_its_order():
    df = pd.DataFrame({"image_id": ["a", "b"], "recipe": ["ref", "file"], "label": ["ref", "benign"],
                       "split": ["train", "train"]})
    assert tr.fingerprint(df, "s") == tr.fingerprint(df.iloc[::-1], "s")
    assert tr.fingerprint(df, "s") != tr.fingerprint(df.assign(recipe="x"), "s")
    assert tr.fingerprint(df, "s") != tr.fingerprint(df, "other")
