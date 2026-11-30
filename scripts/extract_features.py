"""Phase 1: cache DINOv2 tokens for every reference, benign variant and edit. Rerun to resume.

python scripts/extract_features.py --manifest data/manifest_partial.parquet --limit 20
python scripts/extract_features.py
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402
from is_mlph.data.images import canonical, make_variant, model_input  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def build_items(df: pd.DataFrame) -> pd.DataFrame:
    """One row per image to extract: id, path, op. References are stored under their ref_id."""
    edits = df[df["op"] == "none"]
    refs = edits.drop_duplicates("ref_id")
    items = pd.concat([
        pd.DataFrame({"id": refs["ref_id"], "path": refs["ref_path"], "op": "none"}),
        df[["image_id", "query_path", "op"]].rename(columns={"image_id": "id", "query_path": "path"}),
    ], ignore_index=True)
    if items["id"].duplicated().any():
        raise ValueError("a reference and a query share an id")
    return items


def load_group(path: str, wanted: list[tuple[str, str]]) -> tuple[list[tuple[str, Image.Image]], str | None]:
    """Open one file once and make every version of it that is needed, at model input size."""
    try:
        with Image.open(ROOT / path) as im:
            im.load()
            base = canonical(im)
            return [(item, model_input(make_variant(im, op, base))) for item, op in wanted], None
    except OSError as exc:
        return [], f"{path}: {exc}"


def run(items: pd.DataFrame, cache: FeatureCache, extract, shard: int, batch: int, workers: int) -> dict:
    """extract takes a list of images and returns fp16 features, one row per image."""
    todo = items[~items["id"].isin([i for i in items["id"] if i in cache])]
    print(f"items={len(items)} already cached={len(items) - len(todo)} to do={len(todo)}", flush=True)
    groups = [(path, list(zip(g["id"], g["op"]))) for path, g in todo.groupby("path", sort=False)]
    failed, done, start = [], 0, time.perf_counter()
    ids: list[str] = []
    images: list[Image.Image] = []

    def flush(count: int) -> None:
        nonlocal done, ids, images
        feats = np.concatenate([extract(images[i:min(i + batch, count)]) for i in range(0, count, batch)])
        cache.add(ids[:count], feats)
        ids, images = ids[count:], images[count:]
        done += count
        rate = done / (time.perf_counter() - start)
        print(f"cached {done}/{len(todo)} {rate:.2f} images/s, about "
              f"{(len(todo) - done) / rate / 60:.0f} min left", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        step = workers * 4  # only a few files are decoded ahead, which keeps RAM use low
        for s in range(0, len(groups), step):
            for loaded, error in pool.map(lambda g: load_group(*g), groups[s:s + step]):
                if error:
                    failed.append(error)
                for item, image in loaded:
                    ids.append(item)
                    images.append(image)
            while len(ids) >= shard:
                flush(shard)
        if ids:
            flush(len(ids))
    return {"done": done, "failed": failed, "seconds": time.perf_counter() - start}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many images, in a separate cache")
    args = ap.parse_args()

    from is_mlph.models.backbone import DinoBackbone

    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    feat = cfg["features"]
    items = build_items(pd.read_parquet(ROOT / args.manifest))
    total = len(items)
    name = f"{feat['model'].split('/')[-1]}_{feat['size']}"
    if args.limit:
        items, name = items.sample(args.limit, random_state=cfg["seed"]), name + "_smoke"
    cache = FeatureCache(ROOT / cfg["paths"]["cache"] / name)
    net = DinoBackbone(feat["model"], feat["size"])
    res = run(items, cache, net.extract, feat["shard"], feat["batch"], feat["workers"])

    print(f"DONE new={res['done']} failed={len(res['failed'])} in cache={len(cache)} "
          f"{res['seconds']:.1f}s RAM={psutil.Process().memory_info().rss / 1e9:.2f}GB")
    for error in res["failed"][:10]:
        print("  failed:", error)
    if args.limit and res["done"]:
        rate = res["done"] / res["seconds"]
        per_image = cache.get(items["id"].iloc[0]).nbytes
        print(f"MEASURED {rate:.2f} images/s, including file reading and benign changes")
        print(f"ESTIMATE for the {total} images in {Path(args.manifest).name}: "
              f"{total / rate / 3600:.2f}h, {total * per_image / 1e9:.2f}GB")
    sys.exit(1 if res["failed"] else 0)


if __name__ == "__main__":
    main()
