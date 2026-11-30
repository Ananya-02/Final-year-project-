"""Base-paper style test of the classical hashes: JPEG and crop distances against AI-edit distances.

The user's 43 originals and 172 inpaintings are missing, so this is NOT a reproduction of the mid-sem
numbers. It uses SAGI-D TRAINING photos with 2 or more edits. No validation or test data is used.

All images go through canonical() (long side at most 512) and crops are scaled from 1024 pixels, so
absolute distances are not comparable with the base paper's tables.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines import BASELINES  # noqa: E402
from is_mlph.data.images import canonical, crop_lines, jpeg  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

JPEG_QF = (100, 90, 85, 80, 75, 70, 60, 50)   # the values listed in the base paper
CROPS = (1, 2, 5, 10, 25, 50)


def compare_photo(item: tuple[str, list[str]]) -> list[dict]:
    """Every distance for one photo and all of its edits."""
    ref_path, edit_paths = item
    try:
        with Image.open(ROOT / ref_path) as im:
            ref = canonical(im)
        edits = []
        for path in edit_paths:
            with Image.open(ROOT / path) as im:
                edits.append(canonical(im))
    except OSError as exc:
        print(f"left out {ref_path}: {exc}")
        return []
    versions = [("jpeg", q, jpeg(ref, q)) for q in JPEG_QF]
    versions += [("crop", n, crop_lines(ref, n)) for n in CROPS]
    versions += [("edit", i, im) for i, im in enumerate(edits)]
    rows = []
    for name, cls in BASELINES.items():
        method = cls()
        base = method.hash(ref)
        for kind, level, img in versions:
            rows.append({"ref": ref_path, "method": name, "kind": kind, "level": level,
                         "distance": method.distance(base, method.hash(img))})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest_partial.parquet")
    ap.add_argument("--max-photos", type=int, default=200)
    args = ap.parse_args()
    seed = load_config()["seed"]

    df = pd.read_parquet(ROOT / args.manifest)
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "train") & (df["kind"] == "edit")]
    groups = [(ref, sorted(g["query_path"])) for ref, g in df.groupby("ref_path") if len(g) >= 2]
    order = np.random.default_rng(seed).permutation(len(groups))[:args.max_photos]
    groups = [groups[i] for i in order]
    if not groups:
        raise SystemExit("no training photos with 2 or more edits in this manifest")

    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        res = pd.DataFrame([row for rows in pool.map(compare_photo, groups) for row in rows])
    out = ROOT / "outputs" / "base_repro"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "distances.csv", index=False)
    edits = res[res["kind"] == "edit"]
    per_photo = edits[edits["method"] == "blockhash"].groupby("ref").size()
    print(f"photos={res['ref'].nunique()} edits={int(per_photo.sum())} {time.perf_counter() - start:.1f}s")
    print(f"N, edits per photo: {per_photo.value_counts().sort_index().to_dict()}")

    for kind in ("jpeg", "crop"):
        table = res[res["kind"] == kind].pivot_table(index="method", columns="level",
                                                     values="distance", aggfunc="mean")
        table.round(3).to_csv(out / f"mean_{kind}.csv")
        print(f"\nmean distance after {kind}:\n{table.round(2).to_string()}")

    rows = []
    for name, g in res.groupby("method"):
        closest = g[g["kind"] == "edit"].groupby("ref")["distance"].min()
        crop10 = g[(g["kind"] == "crop") & (g["level"] == 10)].set_index("ref")["distance"]
        jpeg80 = g[(g["kind"] == "jpeg") & (g["level"] == 80)].set_index("ref")["distance"]
        crop10, jpeg80 = crop10.reindex(closest.index), jpeg80.reindex(closest.index)
        rows.append({"method": name, "photos": len(closest),
                     "median closest edit": closest.median(), "median crop10": crop10.median(),
                     "closest edit is 0": (closest == 0).mean(),
                     "closest edit < crop10": (closest < crop10).mean(),
                     "closest edit <= crop10": (closest <= crop10).mean(),
                     "closest edit <= jpeg80": (closest <= jpeg80).mean()})
    summary = pd.DataFrame(rows).round(3)
    summary.to_csv(out / "summary.csv", index=False)
    print(f"\nclosest edit per photo against benign changes (the last four columns are shares of photos):\n"
          f"{summary.to_string(index=False)}")
    print(f"saved in {out}")


if __name__ == "__main__":
    main()
