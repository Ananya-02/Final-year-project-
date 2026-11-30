"""Look for the same source photo in different SAGI-D splits, or in SAGI-D and the MagicBrush test set."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.sources import coco_id, sagid_source_id  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def report(name: str, df: pd.DataFrame, magicbrush: set[str]) -> None:
    df = df.assign(source_id=df["src_path"].map(sagid_source_id))
    print(f"\n=== {name}: {len(df)} edits, {df['src_path'].nunique()} source files, "
          f"{df['source_id'].nunique()} source photos")
    ids = {s: set(g["source_id"]) for s, g in df.groupby("split")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = ids[a] & ids[b]
        kinds = pd.Series([s.split("_")[0] for s in shared], dtype=object).value_counts().to_dict()
        print(f"  photos in both {a} and {b}: {len(shared)} {kinds}")
    for split, values in ids.items():
        shared = values & magicbrush
        n_edits = int(((df["split"] == split) & df["source_id"].isin(shared)).sum())
        print(f"  photos in {split} and in the MagicBrush test set: {len(shared)} ({n_edits} edits)")


def main() -> None:
    import pyarrow.parquet as pq

    data = ROOT / load_config()["paths"]["data"]
    magicbrush: set[str] = set()
    for f in sorted((data / "magicbrush" / "data").glob("test-*.parquet")):
        magicbrush |= {coco_id(v) for v in pq.read_table(f, columns=["img_id"])["img_id"].to_pylist()}
    print(f"MagicBrush test photos: {len(magicbrush)}")

    report("full SAGI-D index", pd.read_csv(data / "sagi_d" / "sagid.csv"), magicbrush)
    report("capped selection (being downloaded)", pd.read_csv(data / "sagi_d" / "selection.csv"), magicbrush)


if __name__ == "__main__":
    main()
