"""Training code on made-up features: labels, batches, learning, resume and config merging."""
from pathlib import Path
import copy
import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.training import (BENIGN, HARMLESS, SEMANTIC, BatchMaker, PairTable,  # noqa: E402
                              build_models, class_targets, loss_config, predict, total_loss)
from is_mlph.utils.config import load_config, merge  # noqa: E402

spec = importlib.util.spec_from_file_location("train_script", ROOT / "scripts" / "train.py")
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


def make_table(photos=12, seed=0):
    """Benign copies get small noise, harmless copies more, and edits a large change in four cells."""
    rng = np.random.default_rng(seed)
    feats, rows, grids = {}, [], {}
    for p in range(photos):
        ref = rng.normal(size=(129, 384)).astype(np.float32)
        feats[f"r{p}"] = ref

        def add(name, label, value, delta=0.0):
            feats[name] = value
            rows.append({"image_id": name, "ref_id": f"r{p}", "label": label, "semantic_delta": delta})

        for i in range(7):
            add(f"r{p}b{i}", "benign", ref + 0.02 * rng.normal(size=ref.shape))
        for i in range(2):
            add(f"r{p}h{i}", "harmless_regen", ref + 0.2 * rng.normal(size=ref.shape), 0.1)
        for i in range(1 + p % 3):
            edit, grid = ref.copy(), np.zeros((8, 8), dtype=np.float32)
            for cell in (9, 10, 17, 18):
                edit[[1 + cell, 65 + cell]] = rng.normal(size=(2, 384)) * 2
                grid[cell // 8, cell % 8] = 1
            add(f"r{p}e{i}", "semantic_edit", edit, 0.8)
            grids[f"r{p}e{i}"] = grid
        add(f"r{p}x", "ambiguous", ref)
    load = lambda ids: np.stack([feats[i] for i in ids]).astype(np.float16)  # noqa: E731
    return PairTable.build(pd.DataFrame(rows), load, grids)


@pytest.fixture()
def cfg():
    c = copy.deepcopy(load_config())
    c["train"].update(refs_per_batch=6, patience=50)
    return c


def test_ambiguous_pairs_are_left_out_and_only_edits_have_a_target():
    t = make_table()
    assert len(t) == 12 * 9 + 24 and "ambiguous" not in set(t.frame["label"])
    assert (t.target[t.label == SEMANTIC].sum((1, 2)) == 4).all()
    assert t.target[t.label != SEMANTIC].sum() == 0


def test_batches_hold_each_photo_once_with_all_of_its_edits():
    t = make_table()
    rows = np.concatenate(list(BatchMaker(t, 5, 3).epoch(np.random.default_rng(0))))
    assert len(np.unique(rows)) == len(rows)
    for label in (HARMLESS, SEMANTIC):
        assert (t.label[rows] == label).sum() == (t.label == label).sum()
    assert (t.label[rows] == BENIGN).sum() == 12 * 3


def test_every_loss_term_is_finite_and_the_total_uses_the_weights(cfg):
    t = make_table()
    net, head = build_models(cfg)
    rows = next(BatchMaker(t, 6, 3).epoch(np.random.default_rng(0)))
    terms = total_loss(net, head, t, rows, loss_config(cfg, 0.3), cfg)
    assert set(terms) == set(cfg["loss"]["weights"]) | {"total"}
    assert all(torch.isfinite(v) for v in terms.values())
    expected = sum(w * float(terms[n].detach()) for n, w in cfg["loss"]["weights"].items())
    assert float(terms["total"].detach()) == pytest.approx(expected, rel=1e-5)


def test_training_learns_the_made_up_task(cfg, tmp_path):
    result = ts.fit(cfg, make_table(24, 0), make_table(12, 1), 0.3, tmp_path, epochs=12)
    assert result["best_val_auc"] > 0.95
    assert (tmp_path / "best.pt").is_file()


def test_a_resumed_run_matches_an_uninterrupted_run(cfg, tmp_path, monkeypatch):
    train, val = make_table(12, 0), make_table(6, 1)
    ts.fit(cfg, train, val, 0.3, tmp_path / "full", epochs=4)

    real, calls = ts.validate, []

    def crash_in_third_epoch(*args):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("simulated crash")
        return real(*args)

    monkeypatch.setattr(ts, "validate", crash_in_third_epoch)
    with pytest.raises(RuntimeError, match="simulated crash"):
        ts.fit(cfg, train, val, 0.3, tmp_path / "cut", epochs=4)
    monkeypatch.setattr(ts, "validate", real)
    ts.fit(cfg, train, val, 0.3, tmp_path / "cut", epochs=4)

    a, b = (torch.load(tmp_path / n / "last.pt", weights_only=True)["net"] for n in ("full", "cut"))
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-4), key


def test_changed_settings_cannot_resume_an_old_run(cfg, tmp_path):
    t = make_table(6)
    ts.fit(cfg, t, t, 0.3, tmp_path, epochs=1)
    cfg["loss"]["m1"] = 0.9
    with pytest.raises(SystemExit, match="other settings"):
        ts.fit(cfg, t, t, 0.3, tmp_path, epochs=1)


def test_two_class_version(cfg):
    assert class_targets(torch.tensor([0, 1, 2]), 2).tolist() == [0, 0, 1]
    cfg["train"]["classes"] = 2
    t = make_table(6)
    net, head = build_models(cfg)
    out = predict(net, head, t, loss_config(cfg, 0.3))
    assert out["prob"].shape == (len(t), 2) and out["loc_prob"].shape == (len(t), 8, 8)
    assert out["hash_score"].min() >= 0 and out["hash_score"].max() <= 1


def test_config_changes_are_merged_and_typos_are_refused():
    out = merge({"a": {"x": 1, "y": 2}}, {"a": {"x": 5}})
    assert out == {"a": {"x": 5, "y": 2}}
    with pytest.raises(KeyError, match="a.z"):
        merge({"a": {"x": 1}}, {"a": {"z": 3}})
