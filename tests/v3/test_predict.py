import numpy as np
import pandas as pd
import pytest
import torch

from is_mlph_v3.model import ModelConfig
from is_mlph_v3.store import Store
from is_mlph_v3.training import Pairs, build, predict as training_predict
from scripts_v3 import predict as p


@pytest.fixture
def small(tmp_path):
    rng, store = np.random.default_rng(0), Store(tmp_path / "store")
    ids = [f"{r}{s}" for r in "ab" for s in ("", "~x", "~y")]
    store.add(ids, rng.integers(-60, 60, (6, 257, 384), dtype=np.int8), np.full((6, 16, 16), 255, np.uint8), [])
    frame = pd.DataFrame({"image_id": ids, "ref_id": [i[0] for i in ids], "recipe": "v2:jpeg50",
                          "label": ["ref", "benign", "harmless_regen"] * 2, "dataset": "d", "split": "val"})
    return frame, store


def test_scores_are_the_same_as_in_training_validation(small):
    frame, store = small
    torch.manual_seed(0)
    net, head = build(ModelConfig(hidden=16, head_channels=16).to_dict())
    queries = frame[frame["label"] != "ref"]
    new = p.score(net.eval(), head.eval(), queries, store, batch=3)
    old = training_predict(net, head, Pairs(frame, store, 16))
    assert np.allclose(new["hash"], old["hash_score"], atol=1e-6)
    assert np.allclose(new["head"], old["head_score"], atol=1e-5)
    assert (new["cls"].to_numpy() == old["predicted_class"]).all()
    maps = np.stack([np.frombuffer(m, np.uint8).reshape(16, 16) for m in new["map"]]) / 255
    assert np.abs(maps - old["loc_prob"]).max() < 0.003


def test_a_changed_or_unknown_model_file_is_refused(tmp_path):
    path = p.checkpoint("run", tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    frozen = {"checkpoints": {"run": p.file_hash(path)}}
    p.check_models(["run"], frozen, tmp_path)
    with pytest.raises(SystemExit):
        p.check_models(["other"], frozen, tmp_path)
    path.write_bytes(b"other weights")
    with pytest.raises(SystemExit):
        p.check_models(["run"], frozen, tmp_path)
