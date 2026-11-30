"""Count black-filled TGIF2 edits with the manifest rule, and show how clear the cut-off is."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.quality import black_shares, is_black_fill  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402


def main() -> None:
    base = ROOT / "data" / "tgif2" / "files"
    df = pd.read_csv(base.parent / "pairs.csv")

    def shares(row):
        with Image.open(base / row.ref) as a, Image.open(base / row.query) as b:
            return black_shares(a, b, load_mask(base / row.mask, "white"))

    with ThreadPoolExecutor(3) as pool:
        values = list(pool.map(shares, df.itertuples()))
    df["ref_black"], df["query_black"] = zip(*values)
    df["black_fill"] = [is_black_fill(*v) for v in values]
    print(f"black-filled edits: {int(df['black_fill'].sum())} of {len(df)}, "
          f"in {df.loc[df['black_fill'], 'photo'].nunique()} photos")
    print(df.groupby("mask_type")["black_fill"].agg(["sum", "size"]).to_string())
    edges = [-0.001, 0.0, 0.05, 0.5, 0.8, 0.95, 0.999, 1.0]
    print("\nblack share of the masked area in the query (a gap in the middle means a clear cut-off):")
    print(pd.cut(df["query_black"], edges).value_counts().sort_index().to_string())
    unclear = df[(df["query_black"] >= 0.5) & ~df["black_fill"]]
    print(f"\nkept although at least half of the area is black: {len(unclear)}")
    if len(unclear):
        print(unclear[["name", "ref_black", "query_black"]].head(10).round(3).to_string(index=False))
    left = df[~df["black_fill"]].groupby("photo").size()
    print(f"\nphotos with at least one edit left: {len(left)} of {df['photo'].nunique()}")
    print(f"edits left per photo: {left.value_counts().sort_index().to_dict()}, "
          f"not scorable: {int(np.isnan(df['query_black']).sum())}")


if __name__ == "__main__":
    main()
