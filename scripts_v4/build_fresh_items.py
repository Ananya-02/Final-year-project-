"""List every fresh-test image as a recipe, exactly like v3's new tests. It makes no image and reads no score.

python scripts_v4/build_fresh_items.py        # needs clean_fresh.py first
Writes data/v4/test_fresh.parquet (split "fresh_test"). Its features may be made only after the v4 design is
frozen (is_mlph_v4/guard.py).
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v3.build_items import number  # noqa: E402
from scripts_v3.build_test_items import COLUMNS, SDXL_PHOTOS, new_photo  # noqa: E402
from scripts_v4.get_fresh import BASE, SETS  # noqa: E402


def fresh_items() -> pd.DataFrame:
    removed = set(pd.read_csv(ROOT / "outputs" / "v4" / "checks" / "fresh_removed.csv")["ref_id"])
    rows: list[dict] = []
    for name in SETS:
        df = pd.read_csv(BASE / name / "pairs.csv", keep_default_na=False)
        df = df[~df["ref_id"].isin(removed)]
        refs = sorted(df["ref_id"].unique(), key=lambda r: number("sdxl", r))
        with_sdxl = set(refs[:SDXL_PHOTOS])
        for ref, g in df.groupby("ref_id", sort=True):
            rows += new_photo(f"fresh_{name}", g, ref in with_sdxl)
    out = pd.DataFrame(rows)[COLUMNS]
    out["split"] = "fresh_test"
    return out


def check(items: pd.DataFrame) -> None:
    if items["image_id"].duplicated().any():
        raise SystemExit("duplicate image ids")
    train = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    used = set(train["source_id"]) | set(train["donor_source"])
    for name in ("test_new", "test_old"):
        used |= set(pd.read_parquet(ROOT / "data" / "v3" / f"{name}.parquet", columns=["source_id"])["source_id"])
    shared = set(items["source_id"]) & used
    if shared:
        raise SystemExit(f"{len(shared)} fresh photos are used elsewhere, for example {sorted(shared)[:3]}")
    if not set(items["ref_id"]) <= set(items.loc[items["label"] == "ref", "image_id"]):
        raise SystemExit("a photo has no reference row")


def main() -> None:
    items = fresh_items()
    check(items)
    out = ROOT / "data" / "v4" / "test_fresh.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    items.to_parquet(out, index=False)
    print(f"images={len(items)} photos={items['ref_id'].nunique()}\n"
          + items.groupby(["set", "label"]).size().unstack(fill_value=0).to_string())
    print("DONE")


if __name__ == "__main__":
    main()
