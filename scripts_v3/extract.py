"""Make every image of an item list from its recipe and store its compact features. Rerun to resume.

python scripts_v3/extract.py --items data/v3/items.parquet --store train_448 --limit 20
python scripts_v3/extract.py --items data/v3/items.parquet --store train_448

--limit takes that many photos and uses a separate "_smoke" store. The test stores are made only after the
final design is committed.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import model_input  # noqa: E402
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import guard  # noqa: E402
from is_mlph_v3.recipes import Job, Maker, TinyRoundTrip, grid_of, sdxl_round_trip  # noqa: E402
from is_mlph_v3.store import Store, pool_tokens, to_grid_bytes, to_int8  # noqa: E402

FIELDS = ("image_id", "recipe", "query_path", "mask_path", "mask_kind", "donor_path", "donor_mask",
          "donor_mask_kind")
TAESD_REVISION = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"
MIN_FREE_GB = 1.2
MAX_STORE_GB = 14.0
SHARD = 256


def make_photo(ref_path: str, jobs: list[Job], models: dict, size: int, grid: int) -> list[tuple]:
    """(id, model-sized image or None, cell grid) for every image of one photo."""
    maker, out = Maker(ref_path, models), []
    for job in jobs:
        made = maker.make(job)
        out.append((job.image_id, None, None) if made is None else
                   (job.image_id, model_input(made.image, size), to_grid_bytes(grid_of(made, grid), grid)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=max(1, psutil.cpu_count(logical=False) - 1))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    items = pd.read_parquet(ROOT / args.items)
    guard(items["split"].unique())
    if args.limit:
        refs = sorted(items["ref_id"].unique())
        chosen = np.random.default_rng(1).choice(refs, min(args.limit, len(refs)), replace=False)
        items = items[items["ref_id"].isin(set(chosen))]
    base = ROOT / "cache" / "v3"
    store = Store(base / (args.store + ("_smoke" if args.limit else "")))
    todo = items[[i not in store for i in items["image_id"]]]
    print(f"items={len(items)} already stored={len(items) - len(todo)} to do={len(todo)}", flush=True)
    net = DinoBackbone("facebook/dinov2-small", args.size)
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}
    if items["recipe"].str.startswith("ai:sdxl").any():
        models["sdxl"] = sdxl_round_trip()

    photos = [(g["ref_path"].iloc[0], [Job(**{f: getattr(r, f) for f in FIELDS}) for r in g.itertuples()])
              for _, g in todo.groupby("ref_id", sort=False)]
    ids: list[str] = []
    images, grids, skipped, failed = [], [], [], []
    done, model_seconds, clipped, start = 0, 0.0, [], time.perf_counter()

    def flush(count: int) -> None:
        nonlocal ids, images, grids, skipped, done, model_seconds
        t0, parts = time.perf_counter(), []
        for i in range(0, count, args.batch):
            with torch.inference_mode():
                tokens = net.model(pixel_values=net.preprocess(images[i:min(i + args.batch, count)])
                                   ).last_hidden_state
            feats, share = to_int8(pool_tokens(tokens, args.grid))
            parts.append(feats)
            clipped.append(share)
        model_seconds += time.perf_counter() - t0
        store.add(ids[:count], np.concatenate(parts), np.stack(grids[:count]), skipped)
        ids, images, grids, skipped = ids[count:], images[count:], grids[count:], []
        done += count
        rate = done / (time.perf_counter() - start)
        print(f"stored {done}/{len(todo)} {rate:.2f} images/s (model {done / model_seconds:.2f}/s), about "
              f"{(len(todo) - done) / rate / 60:.0f} min left", flush=True)
        if psutil.virtual_memory().available / 1e9 < MIN_FREE_GB:
            raise SystemExit(f"stopped: less than {MIN_FREE_GB} GB RAM is free. Rerun to resume.")
        if sum(f.stat().st_size for f in base.rglob("*.npy")) / 1e9 > MAX_STORE_GB:
            raise SystemExit(f"stopped: the v3 features use more than {MAX_STORE_GB} GB")

    def safe(photo):
        try:
            return make_photo(photo[0], photo[1], models, args.size, args.grid), None
        except (OSError, ValueError) as exc:
            return [], f"{photo[0]}: {type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(3) as pool:
        for s in range(0, len(photos), 6):        # few photos ahead, to keep RAM use low
            for rows, error in pool.map(safe, photos[s:s + 6]):
                if error:
                    failed.append(error)
                for image_id, image, grid in rows:
                    if image is None:
                        skipped.append(image_id)
                    else:
                        ids.append(image_id)
                        images.append(image)
                        grids.append(grid)
            while len(ids) >= SHARD:
                flush(SHARD)
        if ids:
            flush(len(ids))
    seconds = time.perf_counter() - start
    print(f"DONE new={done} not made={len(store.missing)} failed photos={len(failed)} stored={len(store)} "
          f"clipped={np.mean(clipped) if clipped else 0:.2e} {seconds:.0f}s "
          f"RAM={psutil.Process().memory_info().rss / 1e9:.1f}GB")
    for error in failed[:10]:
        print("  failed:", error)
    if args.limit and done:
        total = len(pd.read_parquet(ROOT / args.items, columns=["image_id"]))
        one = store.get(next(iter(store.where))).nbytes
        print(f"ESTIMATE for all {total} images: {total * seconds / done / 3600:.2f} h, {total * one / 1e9:.2f} GB")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
