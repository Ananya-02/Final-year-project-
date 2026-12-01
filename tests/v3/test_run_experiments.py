import json

import pytest

from scripts_v3 import run_experiments as r
from scripts_v3.train import settings


def test_the_base_model_gets_every_seed_and_comes_first():
    jobs = r.plan()
    assert jobs[:3] == [("g16_1152", 2522), ("g16_1152", 11), ("g16_1152", 77)]
    assert len(jobs) == 19 and len(set(jobs)) == 19
    assert all(seed == 2522 for _, seed in jobs[3:])


def test_a_run_is_finished_only_with_the_same_settings(tmp_path):
    folder = tmp_path / "outputs" / "v3" / "checkpoints" / "g16_640_s11"
    folder.mkdir(parents=True)
    assert not r.finished("g16_640", 11, tmp_path)
    cfg = settings("g16_640", 11)
    (folder / "result.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
    assert r.finished("g16_640", 11, tmp_path)
    cfg["train"]["lr"] = 0.5
    (folder / "result.json").write_text(json.dumps({"config": cfg}), encoding="utf-8")
    with pytest.raises(SystemExit):
        r.finished("g16_640", 11, tmp_path)
