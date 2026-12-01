import numpy as np
import pandas as pd
import pytest
import torch

from is_mlph_v3 import store as st
from scripts_v3 import build_items as bi


NONE = st.to_grid_bytes(None, 2)[None]


def test_pooling_keeps_cls_and_averages_patches():
    tokens = torch.randn(2, 1 + 32 * 32, 24)
    out = st.pool_tokens(tokens, 16)
    norm = torch.nn.functional.layer_norm(tokens, (24,))
    assert out.shape == (2, 257, 24)
    assert torch.allclose(out[:, 0], norm[:, 0])
    first = norm[:, 1:].reshape(2, 32, 32, 24)[:, :2, :2].mean((1, 2))
    assert torch.allclose(out[:, 1], first, atol=1e-5)


def test_pooling_rejects_a_grid_that_does_not_fit():
    with pytest.raises(ValueError):
        st.pool_tokens(torch.randn(1, 1 + 16 * 16, 8), 12)


def test_int8_rounding_error_is_small_and_clipping_is_reported():
    x = torch.linspace(-7.9, 7.9, 400).view(1, -1)
    stored, clipped = st.to_int8(x)
    assert stored.dtype == np.int8 and clipped == 0
    assert (st.to_float(stored) - x).abs().max() <= 1 / 32 + 1e-6
    assert st.to_int8(torch.tensor([[20.0, 0.0]]))[1] == 0.5


def test_store_survives_a_restart_and_remembers_skipped_items(tmp_path):
    s = st.Store(tmp_path)
    grids = np.stack([st.to_grid_bytes(None, 2), st.to_grid_bytes(np.array([[0, 1], [0.5, 0.25]]), 2)])
    s.add(["a", "b"], np.arange(8, dtype=np.int8).reshape(2, 4), grids, ["c"])
    again = st.Store(tmp_path)
    assert len(again) == 2 and "c" in again and "c" not in again.where
    assert again.get("b").tolist() == [4, 5, 6, 7]
    assert again.grid("a") is None and again.grid("b").tolist() == [[0, 1], [0.5, 0.25]]
    with pytest.raises(ValueError):
        again.add(["c"], np.zeros((1, 4), np.int8), NONE, [])
    again.add(["d"], np.ones((1, 4), np.int8), NONE, [])
    assert st.Store(tmp_path).get("d").tolist() == [1, 1, 1, 1]


def test_an_array_without_an_index_is_ignored(tmp_path):
    np.save(tmp_path / "shard_00000.npy", np.zeros((1, 4), np.int8))
    assert len(st.Store(tmp_path)) == 0


def edits(split="train", dataset="pipe", n=1, mask="m.png"):
    return pd.DataFrame([{"dataset": dataset, "split": split, "source_id": "s1", "ref_id": "pipe/1_ref",
                          "image_id": f"pipe/1_{i}", "ref_path": "r.jpg", "query_path": "q.jpg",
                          "mask_path": mask, "mask_kind": "white", "generator": "g", "label": bi.EDIT}
                         for i in range(n)])


DONORS = pd.DataFrame([{"source_id": s, "ref_path": f"{s}.jpg", "mask_path": f"{s}_m.jpg", "mask_kind": "white"}
                       for s in ("s1", "s2", "s3")])
EMPTY = pd.DataFrame(columns=["image_id", "query_path", "generator"])


def test_training_photo_has_every_kind_of_image_once():
    rows = pd.DataFrame(bi.photo_rows(edits(n=2), EMPTY, DONORS))
    assert not rows["image_id"].duplicated().any()
    assert (rows["label"] == "ref").sum() == 1
    assert (rows["label"] == bi.BENIGN_KIND).sum() == bi.N_BENIGN
    assert rows["recipe"].str.startswith("edit+:").sum() == 2
    made = rows[rows["recipe"].str.startswith("made:")].iloc[0]
    assert made["donor_source"] != "s1"          # an object is never taken from the same photo


def test_validation_photo_has_the_v2_and_hard_variants():
    recipes = {r["recipe"].split(":")[0] for r in bi.photo_rows(edits("val"), EMPTY, DONORS)}
    assert {"v2", "benign", "hard", "ref", "file", "edit+", "ai", "made"} == recipes


def test_ambiguous_edits_are_kept_apart():
    g = edits()
    g["label"] = bi.AMBIGUOUS
    rows = pd.DataFrame(bi.photo_rows(g, EMPTY, DONORS))
    assert (rows["label"] == bi.AMBIGUOUS).sum() == 1
    assert not rows["recipe"].str.startswith("edit+:").any()


def test_without_masks_the_ai_copy_uses_the_whole_image():
    rows = bi.photo_rows(edits(dataset="ultraedit", mask=""), EMPTY, DONORS)
    assert [r["recipe"] for r in rows if r["recipe"].startswith("ai:")] == ["ai:taesd:full"]


def test_seeds_do_not_depend_on_other_photos():
    assert bi.number("a", 1) == bi.number("a", 1) != bi.number("a", 2)


def test_early_rows_do_not_depend_on_the_donors():
    other = DONORS.assign(source_id=["x", "y", "z"], ref_path="other.jpg")
    a, b = (pd.DataFrame(bi.photo_rows(edits(n=2), EMPTY, d)) for d in (DONORS, other))
    early = a[~a["recipe"].str.startswith("made")]
    assert bi.same_as_early(b, early)
    changed = b.copy()
    changed.loc[changed["recipe"].str.startswith("benign"), "recipe"] = "benign:jpeg:1"
    assert not bi.same_as_early(changed, early)
