"""List every training and validation image of v3 as a recipe. No image is made here, and no test is read.

python scripts_v3/build_items.py           # needs the UltraEdit and PIPE downloads
python scripts_v3/build_items.py --sagid   # SAGI-D without made-up edits, so that extraction can start early
Writes data/v3/items.parquet (or items_sagid.parquet). The full build stops if the early rows have changed. See docs_v3/PLAN.md for the rules.
"""
from pathlib import Path
import sys
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import BENIGN  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.augment import FAMILIES  # noqa: E402
from is_mlph_v3.recipes import HARD  # noqa: E402

SEED = 2522
VAL_PERCENT = 12                    # of the new sources (SAGI-D keeps its own validation photos)
MAX_PHOTOS = {"pipe": 1700, "ultraedit": 1400}   # training photos, to limit the extraction time
N_BENIGN = 6                        # out of 8 kinds, chosen at random for each training photo
EDIT, HARMLESS, BENIGN_KIND, AMBIGUOUS = "semantic_edit", "harmless_regen", "benign", "ambiguous"
# UltraEdit: pairs that the dataset itself rates as almost identical may be failed edits
MAX_CLIP_SIM = 0.95


def number(*parts) -> int:
    """A repeatable seed from the ids, so adding photos later never changes the images of other photos."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def is_val(source_id: str) -> bool:
    return number("val", source_id) % 100 < VAL_PERCENT


def load_sagid() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Edits and harmless copies of the v2 train and val photos, with the v2 labels. Never test rows."""
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    df = df[(df["dataset"] == "sagi_d") & df["split"].isin(["train", "val"])]
    return df[df["kind"] == "edit"], df[df["kind"] == "harmless"]


def load_new(name: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "v3" / name / "pairs.csv", keep_default_na=False)
    df["split"] = np.where(df["source_id"].map(is_val), "val", "train")
    df["label"] = EDIT
    if name == "ultraedit":
        sim = pd.to_numeric(df["clip_sim_image"], errors="coerce")
        df.loc[sim.isna() | (sim > MAX_CLIP_SIM), "label"] = AMBIGUOUS
        df["mask_path"], df["mask_kind"] = "", ""       # its masks are not reliable (see PLAN.md)
    train = df[df["split"] == "train"]
    order = sorted(train["source_id"].unique(), key=lambda s: number("pick", s))
    keep = set(order[:MAX_PHOTOS[name]]) | set(df.loc[df["split"] == "val", "source_id"])
    return df[df["source_id"].isin(keep)]


def photo_rows(g: pd.DataFrame, harmless: pd.DataFrame, donors: pd.DataFrame) -> list[dict]:
    """All images of one photo. g: its edits. donors: PIPE photos of the same split with object masks."""
    first = g.iloc[0]
    ref, split = first["ref_id"], first["split"]
    base = {"dataset": first["dataset"], "split": split, "source_id": first["source_id"], "ref_id": ref,
            "ref_path": first["ref_path"], "query_path": "", "mask_path": "", "mask_kind": "", "donor_path": "",
            "donor_mask": "", "donor_mask_kind": "", "donor_source": "", "generator": "none", "source_edit": ""}
    rows = [{**base, "image_id": ref, "recipe": "ref", "label": "ref"}]

    def add(suffix: str, recipe: str, label: str, **extra) -> None:
        rows.append({**base, "image_id": f"{ref}~{suffix}", "recipe": recipe, "label": label, **extra})

    if split == "train":
        rng = np.random.default_rng(number("benign", ref))
        for family in rng.permutation(FAMILIES)[:N_BENIGN]:
            add(f"b_{family}", f"benign:{family}:{number(SEED, ref, family)}", BENIGN_KIND)
    else:      # validation: the v2 variants (for a fair threshold), the wider changes and the hard ones
        for op in BENIGN:
            add(f"v2_{op}", f"v2:{op}", BENIGN_KIND)
        for family in FAMILIES:
            add(f"b_{family}", f"benign:{family}:{number(SEED, ref, family)}", BENIGN_KIND)
        for name in HARD:
            add(f"h_{name}", f"hard:{name}", BENIGN_KIND)

    for e in g.itertuples():
        info = {"query_path": e.query_path, "mask_path": e.mask_path, "mask_kind": e.mask_kind,
                "generator": e.generator, "source_edit": e.image_id}
        rows.append({**base, **info, "image_id": f"{e.image_id}~e", "recipe": "file", "label": e.label})
        if e.label == EDIT:
            rows.append({**base, **info, "image_id": f"{e.image_id}~ep", "label": EDIT,
                         "recipe": f"edit+:{number(SEED, e.image_id)}"})
    for h in harmless.itertuples():
        rows.append({**base, "image_id": f"{h.image_id}~h", "recipe": "file", "label": HARMLESS,
                     "query_path": h.query_path, "generator": h.generator})
    masked = g[g["mask_path"] != ""]
    if len(masked):
        m = masked.iloc[0]
        where = "full" if number("where", ref) % 2 else "spliced"
        add(f"taesd_{where}", f"ai:taesd:{where}", HARMLESS, mask_path=m["mask_path"],
            mask_kind=m["mask_kind"], generator="taesd")
    else:
        add("taesd_full", "ai:taesd:full", HARMLESS, generator="taesd")

    others = donors[donors["source_id"] != first["source_id"]]
    d = others.iloc[number("donor", ref) % len(others)]
    add("made", f"made:{number(SEED, ref, 'made')}", EDIT, donor_path=d["ref_path"],
        donor_mask=d["mask_path"], donor_mask_kind=d["mask_kind"], donor_source=d["source_id"],
        generator="made_up")
    return rows


def check(items: pd.DataFrame) -> None:
    if items["image_id"].duplicated().any():
        raise SystemExit("duplicate image ids: " + str(items.loc[items["image_id"].duplicated(), "image_id"].head(3)))
    by = items.groupby("source_id")["split"].nunique()
    if (by > 1).any():
        raise SystemExit(f"{int((by > 1).sum())} photos are in both train and val")
    # a made-up edit shows part of its donor photo, so the donor must be in the same split
    split_of = items.groupby("source_id")["split"].first()
    made = items[items["donor_source"] != ""]
    if (made["donor_source"].map(split_of) != made["split"]).any():
        raise SystemExit("a made-up edit uses a donor photo from the other split")
    if not set(items["split"]) <= {"train", "val"}:
        raise SystemExit("unexpected split")
    tests = set()
    for name in ("fragfake", "sagid_fresh", "humanedit"):
        tests |= set(pd.read_csv(ROOT / "data" / "v3" / name / "pairs.csv")["source_id"])
    v2 = pd.read_parquet(ROOT / "data" / "manifest.parquet", columns=["split", "source_id"])
    tests |= set(v2.loc[~v2["split"].isin(["train", "val"]), "source_id"])
    shared = tests & (set(items["source_id"]) | set(items["donor_source"]))
    if shared:
        raise SystemExit(f"{len(shared)} test photos are in train or val: {sorted(shared)[:5]}")


def sagid_only() -> None:
    """The SAGI-D rows that need no other data set. Their seeds depend only on their own ids."""
    edits, harmless = load_sagid()
    h_by, none = {k: v for k, v in harmless.groupby("ref_id")}, harmless.iloc[:0]
    dummy = pd.DataFrame([{"source_id": "none", "ref_path": "", "mask_path": "", "mask_kind": ""}])
    rows: list[dict] = []
    for ref, g in edits.groupby("ref_id", sort=True):
        rows += [r for r in photo_rows(g, h_by.get(ref, none), dummy) if not r["recipe"].startswith("made")]
    items = pd.DataFrame(rows)
    items.to_parquet(ROOT / "data" / "v3" / "items_sagid.parquet", index=False)
    print(f"DONE early SAGI-D items={len(items)} photos={items['ref_id'].nunique()}")


def same_as_early(items: pd.DataFrame, early: pd.DataFrame) -> bool:
    """True if every early row is in the full list with exactly the same values."""
    full = items.set_index("image_id").reindex(early["image_id"])
    return full.equals(early.set_index("image_id")[full.columns])


def main() -> None:
    if "--sagid" in sys.argv[1:]:
        sagid_only()
        return
    edits, harmless = load_sagid()
    new = {name: load_new(name) for name in ("pipe", "ultraedit")}
    # a photo that PIPE or UltraEdit shares with SAGI-D would need one common split, so it is left out
    sagid_sources = set(edits["source_id"])
    for name, df in new.items():
        shared = df["source_id"].isin(sagid_sources)
        print(f"{name}: {int(shared.sum())} edits removed because SAGI-D has the same photo")
        new[name] = df[~shared]
    overlap = set(new["pipe"]["source_id"]) & set(new["ultraedit"]["source_id"])
    new["ultraedit"] = new["ultraedit"][~new["ultraedit"]["source_id"].isin(overlap)]
    donors = {s: new["pipe"][new["pipe"]["split"] == s].sort_values("source_id") for s in ("train", "val")}
    h_by = {k: v for k, v in harmless.groupby("ref_id")}
    none = harmless.iloc[:0]
    rows: list[dict] = []
    for df in (edits, *new.values()):
        for ref, g in df.groupby("ref_id", sort=True):
            rows += photo_rows(g, h_by.get(ref, none), donors[g["split"].iloc[0]])
    items = pd.DataFrame(rows)
    check(items)
    early = ROOT / "data" / "v3" / "items_sagid.parquet"
    if early.is_file():
        if not same_as_early(items, pd.read_parquet(early)):
            raise SystemExit("the early SAGI-D rows have changed, so their stored features cannot be used")
        print("the early SAGI-D rows are identical in the full list")
    items.to_parquet(ROOT / "data" / "v3" / "items.parquet", index=False)
    print(items.groupby(["split", "dataset"]).agg(images=("image_id", "size"), photos=("ref_id", "nunique")))
    print(items.groupby(["split", "dataset", "label"]).size().unstack(fill_value=0).to_string())
    print(f"DONE items={len(items)}; the overlap checks passed")


if __name__ == "__main__":
    main()
