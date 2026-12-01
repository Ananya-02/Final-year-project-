import pandas as pd

from is_mlph.data.images import BENIGN
from is_mlph_v3.recipes import HARD
from scripts_v3 import build_test_items as bt


def edits(mask="m.png", n=2):
    return pd.DataFrame([{"source_id": "s", "ref_id": "x/1_ref", "image_id": f"x/1_{i}", "ref_path": "r.png",
                          "query_path": f"q{i}.png", "mask_path": mask, "mask_kind": "white" if mask else "",
                          "generator": "g", "edit_type": "t", "ref_w": 900, "ref_h": 600, "query_w": 512,
                          "query_h": 341} for i in range(n)])


def test_new_photo_has_every_edit_and_all_kinds_of_negatives():
    rows = pd.DataFrame(bt.new_photo("x", edits(), True))
    assert not rows["image_id"].duplicated().any()
    assert (rows["label"] == "semantic_edit").sum() == 2
    assert (rows["label"] == "benign").sum() == len(BENIGN) + 1 + len(HARD)
    assert rows["recipe"].str.startswith("v2:size_match:512x341").any()
    assert set(rows.loc[rows["label"] == "harmless_regen", "generator"]) == {"taesd", "sdxl"}
    assert (rows["split"] == "new_test").all()


def test_sdxl_copies_are_only_made_when_asked():
    rows = pd.DataFrame(bt.new_photo("x", edits(), False))
    assert "sdxl" not in set(rows["generator"])


def test_without_a_mask_harmless_copies_use_the_whole_image():
    rows = pd.DataFrame(bt.new_photo("x", edits(mask=""), True))
    assert rows.loc[rows["label"] == "harmless_regen", "recipe"].str.endswith(":full").all()


def test_the_unseen_harmless_model_is_not_in_training():
    from scripts_v3 import build_items as bi

    source = open(bi.__file__, encoding="utf-8").read()
    assert "sdxl:" not in source and "ai:sdxl" not in source


def test_humanedit_numbers_are_coco_ids_and_other_names_are_unsplash():
    from scripts_v3.get_data import humanedit_source

    assert humanedit_source("000000094061") == "coco_94061"
    assert humanedit_source("BEwrVP6o0yQ") == "unsplash_BEwrVP6o0yQ"


def test_the_photo_that_v2_saw_in_training_is_left_out_of_every_comparison():
    assert "sagid/r555d6be1t_Q83" in bt.LEAKED_IN_V2
