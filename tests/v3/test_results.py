import numpy as np
import pandas as pd
import pytest

from is_mlph_v3 import results as res
from is_mlph_v3.store import Store

MODELS = {"small": ["s1", "s2"]}


def as_bytes(values):
    return (np.asarray(values) * 255).round().astype(np.uint8).tobytes()


@pytest.fixture
def data(tmp_path):
    """40 photos: three benign images, one harmless copy and one edit with an area of one or two cells each."""
    rng, rows, ids, grids = np.random.default_rng(0), [], [], []
    for k in range(40):
        ref = f"p{k}"
        for name, label, recipe in (("v", "benign", "v2:jpeg50"), ("m", "benign", "v2:size_match:512x340"),
                                    ("h", "benign", "hard:blur2"), ("a", "harmless_regen", "ai:taesd:full"),
                                    ("e", "semantic_edit", "file")):
            rows.append({"image_id": f"{ref}~{name}", "ref_id": ref, "source_id": ref, "dataset": "d",
                         "split": "val", "label": label, "recipe": recipe})
            grid = np.zeros((16, 16))
            grid[4, 4:(5 if k % 2 else 6)] = 0.3 if k % 2 else 1.0      # every second edit fills no cell halfway
            ids.append(f"{ref}~{name}")
            grids.append(np.round(grid * 200).astype(np.uint8) if label == "semantic_edit" else
                         np.full((16, 16), 255, np.uint8))
    store = Store(tmp_path / "store")
    store.add(ids, np.zeros((len(ids), 2, 2), np.int8), np.stack(grids), [])
    items = pd.DataFrame(rows)
    edit = (items["label"] == "semantic_edit").to_numpy()
    scores = pd.DataFrame({"image_id": items["image_id"], "ref_id": items["ref_id"],
                           **{m: rng.random(len(items)) + edit for m in res.BASELINES}})
    scores["v2_class"] = np.where(edit, 2, 0)
    scores["v2_map"] = [as_bytes(np.zeros((8, 8)))] * len(items)
    good = np.zeros((16, 16))
    good[4, 4] = 1.0
    predictions = {run: pd.DataFrame({"image_id": items["image_id"], "hash": rng.random(len(items)) + 2 * edit,
                                      "head": rng.random(len(items)) + 2 * edit,
                                      "cls": items["label"].map(res.CLASSES), "map": [as_bytes(good)] * len(items)})
                   for run in MODELS["small"]}
    return items, scores, predictions, store


def test_join_needs_the_same_images_for_every_method(data):
    items, scores, predictions, store = data
    frame = res.join(items, scores, predictions, store)
    assert len(frame) == len(items) and frame["grid"].notna().sum() == 40
    assert set(frame["kind"]) >= {"v2:size_match", "hard:blur2"}
    with pytest.raises(ValueError):
        res.join(items, scores.iloc[1:], predictions, store)
    with pytest.raises(ValueError):
        res.join(items, pd.concat([scores, scores.iloc[:1]]), predictions, store)
    with pytest.raises(ValueError):
        res.join(items, scores, {**predictions, "s2": predictions["s2"].iloc[:-1]}, store)


def test_thresholds_use_validation_images_only_and_both_kinds_of_benign_images(data):
    frame = res.join(*data)
    fitted = res.fit_all(frame, MODELS)
    assert fitted["counts"] == {"benign": 120, "benign_standard": 80, "edits_for_maps": 40}
    assert set(fitted["cuts"]["standard"]) == {"s1__hash", "s1__head", "s2__hash", "s2__head", *res.BASELINES}
    benign = frame[frame["label"] == "benign"]
    assert (benign["v2_hash"] > fitted["cuts"]["all_benign"]["v2_hash"]).mean() <= 0.01
    assert set(fitted["map_cuts"]["8"]) == {"s1__map", "s2__map", "v2_map"}
    frame.loc[0, "split"] = "new_test"
    with pytest.raises(ValueError):
        res.fit_all(frame, MODELS)


def test_v2_and_baselines_can_have_their_original_thresholds():
    cuts = {**{res.column(r, k): 1.0 for r in MODELS["small"] for k in res.KINDS}, **{m: 1.0 for m in res.BASELINES}}
    out = res.methods(MODELS, cuts, {m: 5.0 for m in res.BASELINES})
    assert out["small_hash"] == (["s1__hash", "s2__hash"], [1.0, 1.0])
    assert out["v2_head"] == (["v2_head"], [5.0])


def test_a_small_edit_that_fills_no_cell_halfway_still_counts():
    share = np.zeros((16, 16))
    share[2, 2], share[2, 3] = 0.3, 0.1
    assert res.edited_cells(share, 16).sum() == 1 and res.edited_cells(share, 16)[2, 2]
    assert res.edited_cells(share, 8).sum() == 1 and res.edited_cells(share, 8)[1, 1]
    share[5:9, 5:9] = 1
    assert res.edited_cells(share, 16).sum() == 16 and not res.edited_cells(share, 16)[2, 2]
    with pytest.raises(ValueError):
        res.edited_cells(np.zeros((16, 16)), 8)


def test_localization_compares_every_masked_edit_on_both_grids(data):
    frame = res.join(*data)
    # one 16x16 cell is 0.25 on the 8x8 grid, which is why every grid has its own cut-off
    cuts = {str(g): dict.fromkeys(("s1__map", "s2__map", "v2_map"), c) for g, c in ((8, 0.2), (16, 0.5))}
    table, diffs = res.localization(frame, MODELS, cuts, n=50)
    row = table[(table["method"] == "small") & (table["grid"] == 16) & (table["size"] == "all")].iloc[0]
    assert row["edits"] == 40 and row["iou"] == pytest.approx(0.75)      # half 1.0, half 1 of 2 cells
    assert (table[table["method"] == "v2"]["iou"] == 0).all()
    assert (diffs[diffs["size"] == "all"]["verdict"] == "better").all()


def test_three_classes_count_how_harmless_copies_are_named(data):
    frame = res.join(*data)
    table, diffs = res.three_classes(frame, MODELS, n=50)
    t = table.set_index("method")
    assert t.at["small", "macro_f1"] == 1.0 and t.at["small", "correct_harmless_regen"] == 1.0
    assert t.at["v2", "correct_harmless_regen"] == 0.0 and t.at["v2", "harmless_called_benign"] == 1.0
    assert diffs.iloc[0]["verdict"] == "better"
    assert res.three_classes(frame[frame["label"] != "harmless_regen"], MODELS, n=5)[0].empty


def test_ambiguous_edits_count_only_when_asked():
    frame = pd.DataFrame({"label": ["ambiguous", "benign"], "recipe": ["file", "hard:blur2"]})
    assert list(res.real_edits(frame)["label"]) == ["semantic_edit", "benign"]
    assert list(frame["label"]) == ["ambiguous", "benign"]
    assert len(res.standard(frame)) == 1
