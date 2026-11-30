"""Phase 4: score every baseline on the validation, test and external pairs. Rerun to resume.

python scripts/score_baselines.py
python scripts/score_baselines.py --labels data/labeled_partial.parquet --limit 10   # code check only

Training photos are not scored, and --limit uses validation photos only. Thresholds are NOT chosen here.
Nothing is written for a photo until all of its pairs are scored. Results are saved in parts.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import sys
import time

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.scoring import NOT_AVAILABLE, PhotoScorer  # noqa: E402
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402
from is_mlph.data.images import canonical, make_variant  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

PHOTOS_PER_PART = 100


def score_photo(group: pd.DataFrame, cache: FeatureCache) -> list[dict]:
    first = group.iloc[0]
    with Image.open(ROOT / first["ref_path"]) as raw:
        raw.load()
        ref = canonical(raw)
        scorer = PhotoScorer(ref, cache.get(first["ref_id"]))
        out = []
        for row in group.itertuples():
            if row.kind == "benign":
                query = make_variant(raw, row.op, ref)
            else:
                with Image.open(ROOT / row.query_path) as im:
                    query = canonical(im)
            out.append({"image_id": row.image_id, **scorer.score(query, cache.get(row.image_id))})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/labeled.parquet")
    ap.add_argument("--limit", type=int, default=0, help="code check: this many validation photos")
    ap.add_argument("--scores", default="baseline_scores", help="output folder inside cache/")
    args = ap.parse_args()
    cfg = load_config()
    feat = cfg["features"]
    cache_dir = ROOT / cfg["paths"]["cache"]
    cache = FeatureCache(cache_dir / f"{feat['model'].split('/')[-1]}_{feat['size']}")

    df = pd.read_parquet(ROOT / args.labels)
    df = df[df["split"] != "train"]
    folder = cache_dir / args.scores
    if args.limit:
        df = df[df["split"] == "val"]
        df = df[df["ref_id"].isin(df["ref_id"].drop_duplicates().head(args.limit))]
        folder = cache_dir / "baseline_scores_smoke"
    folder.mkdir(parents=True, exist_ok=True)

    missing = [i for i in [*df["ref_id"].unique(), *df["image_id"]] if i not in cache]
    if missing:
        raise SystemExit(f"{len(missing)} images have no cached features, for example {missing[:3]}")
    parts = sorted(folder.glob("part_*.parquet"))
    done = set().union(*[set(pd.read_parquet(p, columns=["image_id"])["image_id"]) for p in parts])
    todo = df[~df["image_id"].isin(done)]
    groups = [g for _, g in todo.groupby("ref_id", sort=True)]
    print(f"pairs={len(df)} already scored={len(df) - len(todo)} photos to do={len(groups)} "
          f"not available={list(NOT_AVAILABLE)}", flush=True)

    number = 1 + max((int(p.stem.split("_")[1]) for p in parts), default=-1)
    start, count = time.perf_counter(), 0
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, len(groups), PHOTOS_PER_PART):
            chunk = groups[s:s + PHOTOS_PER_PART]
            rows = [r for rs in pool.map(lambda g: score_photo(g, cache), chunk) for r in rs]
            tmp = folder / f"tmp_{number:05d}"
            pd.DataFrame(rows).to_parquet(tmp, index=False)
            os.replace(tmp, folder / f"part_{number:05d}.parquet")
            number += 1
            count += len(chunk)
            rate = count / (time.perf_counter() - start)
            print(f"photos {count}/{len(groups)} {rate:.2f} photos/s, about "
                  f"{(len(groups) - count) / rate / 60:.0f} min left", flush=True)
    print(f"DONE new photos={count} {time.perf_counter() - start:.1f}s saved in {folder}")


if __name__ == "__main__":
    main()
