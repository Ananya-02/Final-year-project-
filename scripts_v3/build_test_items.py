"""List every test image as a recipe. It makes no image and reads no score.

python scripts_v3/build_test_items.py
Writes data/v3/test_new.parquet (final tests) and data/v3/test_old.parquet (the v2 tests, post-hoc).

New tests: every edit counts in the main result. Each photo also gets the v2 benign variants, the hard
changes, one harmless TAESD copy (a kind seen in training) and, for up to 200 photos per set, one harmless
SDXL VAE copy (a kind that training and validation never use). Old tests: exactly v2's own rows and ids.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import BENIGN, size_match_op  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.recipes import HARD  # noqa: E402
from scripts_v3.build_items import number  # noqa: E402
from scripts_v3.get_data import humanedit_source  # noqa: E402

NEW = ("sagid_fresh", "humanedit", "fragfake")
SDXL_PHOTOS = 200          # about 7 s per copy on this CPU, so only some photos get one
COLUMNS = ["set", "dataset", "split", "source_id", "ref_id", "image_id", "recipe", "label", "generator",
           "edit_type", "ref_path", "query_path", "mask_path", "mask_kind", "donor_path", "donor_mask",
           "donor_mask_kind"]


def size_of(path: str) -> tuple[int, int]:
    with Image.open(ROOT / path) as im:
        return im.size


def new_photo(name: str, g: pd.DataFrame, sdxl: bool) -> list[dict]:
    first = g.iloc[0]
    ref = first["ref_id"]
    base = {"set": name, "dataset": name, "split": "new_test", "source_id": first["source_id"], "ref_id": ref,
            "ref_path": first["ref_path"], "query_path": "", "mask_path": "", "mask_kind": "", "donor_path": "",
            "donor_mask": "", "donor_mask_kind": "", "generator": "none", "edit_type": "none"}
    rows = [{**base, "image_id": ref, "recipe": "ref", "label": "ref"}]

    def add(suffix: str, recipe: str, label: str, **extra) -> None:
        rows.append({**base, "image_id": f"{ref}~{suffix}", "recipe": recipe, "label": label, **extra})

    for op in BENIGN:
        add(f"v2_{op}", f"v2:{op}", "benign")
    sizes = [(int(first[f"{k}_w"]), int(first[f"{k}_h"])) if f"{k}_w" in g else size_of(first[f"{k}_path"])
             for k in ("ref", "query")]
    add("v2_size_match", "v2:" + size_match_op(ref, *sizes), "benign")
    for hard in HARD:
        add(f"h_{hard}", f"hard:{hard}", "benign")
    masked = g[g["mask_path"] != ""]
    for model in ("taesd", "sdxl") if sdxl else ("taesd",):
        where = "spliced" if len(masked) and number(model, ref) % 2 else "full"
        extra = {"mask_path": masked.iloc[0]["mask_path"], "mask_kind": masked.iloc[0]["mask_kind"]
                 } if where == "spliced" else {}
        add(f"{model}_{where}", f"ai:{model}:{where}", "harmless_regen", generator=model, **extra)
    for e in g.itertuples():
        rows.append({**base, "image_id": f"{e.image_id}~e", "recipe": "file", "label": "semantic_edit",
                     "query_path": e.query_path, "mask_path": e.mask_path, "mask_kind": e.mask_kind,
                     "generator": e.generator, "edit_type": e.edit_type})
    return rows


# v2 trained on an identical copy of this SAGI-D test photo, saved under another id (found by clean_items.py).
# It is left out of every v2 and v3 comparison. v2's own saved results are not changed.
LEAKED_IN_V2 = ("sagid/r555d6be1t_Q83",)


def new_tests() -> pd.DataFrame:
    """Needs clean_tests.py: photos that are not really new are left out."""
    removed = set(pd.read_csv(ROOT / "outputs" / "v3" / "checks" / "new_tests_removed.csv")["ref_id"])
    rows: list[dict] = []
    for name in NEW:
        df = pd.read_csv(ROOT / "data" / "v3" / name / "pairs.csv", keep_default_na=False)
        if name == "humanedit":
            df["source_id"] = df["image_id"].str.split("/").str[1].map(humanedit_source)
        df = df[~df["ref_id"].isin(removed)]
        refs = sorted(df["ref_id"].unique(), key=lambda r: number("sdxl", r))
        with_sdxl = set(refs[:SDXL_PHOTOS])
        for ref, g in df.groupby("ref_id", sort=True):
            rows += new_photo(name, g, ref in with_sdxl)
    return pd.DataFrame(rows)[COLUMNS]


def old_tests() -> pd.DataFrame:
    """v2's test rows with their original image ids, so v2's saved scores can be joined to them."""
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    df = df[~df["split"].isin(["train", "val"]) & ~df["ref_id"].isin(LEAKED_IN_V2)].copy()
    magic = np.where(df["turn"] == 1, "magicbrush_turn1", "magicbrush_later")
    df["set"] = np.where(df["dataset"] == "magicbrush", magic, df["dataset"])
    df["recipe"] = np.where(df["kind"] == "benign", "v2:" + df["op"], "file")
    edit = df["kind"] == "edit"
    df.loc[~edit, ["mask_path", "mask_kind"]] = ""     # only edits have an edited area
    refs = df.drop_duplicates("ref_id").assign(
        image_id=lambda d: d["ref_id"], recipe="ref", label="ref", query_path="", mask_path="", mask_kind="",
        generator="none", edit_type="none")
    for col in ("donor_path", "donor_mask", "donor_mask_kind"):
        df[col] = refs[col] = ""
    return pd.concat([refs, df], ignore_index=True)[COLUMNS]


def check(items: pd.DataFrame, what: str) -> None:
    if items["image_id"].duplicated().any():
        raise SystemExit(f"{what}: duplicate image ids")
    train = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    used = set(train["source_id"]) | set(train["donor_source"])
    if set(items["source_id"]) & used:
        raise SystemExit(f"{what}: a test photo is also used for training or validation")
    if set(items["split"]) & {"train", "val"}:
        raise SystemExit(f"{what}: unexpected split")
    if not set(items["ref_id"]) <= set(items.loc[items["label"] == "ref", "image_id"]):
        raise SystemExit(f"{what}: a photo has no reference row")


def main() -> None:
    new, old = new_tests(), old_tests()
    for items, name in ((new, "new"), (old, "old")):
        check(items, name)
        items.to_parquet(ROOT / "data" / "v3" / f"test_{name}.parquet", index=False)
        print(f"{name}: images={len(items)}\n"
              + items.groupby(["set", "label"]).size().unstack(fill_value=0).to_string())
    shared = set(new["source_id"]) & set(old["source_id"])
    if shared:
        raise SystemExit(f"{len(shared)} photos are in both the new and the old tests")
    print("photos shared by the new and the old tests: 0")
    print("DONE")


if __name__ == "__main__":
    main()
