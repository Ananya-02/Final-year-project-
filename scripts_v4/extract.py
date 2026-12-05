"""v4 feature extraction: v3's images and features, plus colour statistics, on CPU or GPU. Rerun to resume.

python scripts_v4/extract.py --items data/v3/items_clean.parquet --store train_448_gpu --out <folder>
python scripts_v4/extract.py --items data/v3/items.parquet --store smoke_gpu --ids-from cache/v3/train_448_smoke

The images are made exactly as in v3 (recipes, canonical size, TAESD on the CPU). Only DINOv2 may run on
the GPU. Each image gets:
- v3's int8 features: CLS plus `--grid` x `--grid` pooled patches (default 16, as in v3),
- the edited share of each cell (as in v3),
- colour statistics of each cell on a `--colour-grid` layout (default 32), see is_mlph_v4/colour.py.
Only training and validation images are allowed until the v4 design is frozen (is_mlph_v4/guard.py).
--posthoc-v3: v3's test images for post-hoc tests of the frozen v3 (R4, A1-A4), only into a store named
posthoc_v3_*, which v4 training never reads. The base-paper recipes are in is_mlph_v4/recipes.py.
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
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.recipes import Job, TinyRoundTrip, sdxl_round_trip, grid_of  # noqa: E402
from is_mlph_v3.store import pool_tokens, to_grid_bytes, to_int8  # noqa: E402
from is_mlph_v4 import manifest  # noqa: E402
from is_mlph_v4.backbone import DINO, Backbone  # noqa: E402
from is_mlph_v4.colour import cell_stats  # noqa: E402
from is_mlph_v4.guard import guard_posthoc_v3, guard_v4  # noqa: E402
from is_mlph_v4.recipes import V4Maker  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402

FIELDS = ("image_id", "recipe", "query_path", "mask_path", "mask_kind", "donor_path", "donor_mask",
          "donor_mask_kind")
TAESD_REVISION = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"     # the same version as v3
MIN_FREE_GB = 1.2
SHARD = 256


def ids_in(folder: Path) -> set[str]:
    """Every id of an existing store, kept or not."""
    files = sorted(Path(folder).glob("shard_*.csv"))
    if not files:
        raise SystemExit(f"no store found in {folder}")
    return set(pd.concat([pd.read_csv(f, dtype={"id": str}, keep_default_na=False) for f in files])["id"])


def make_photo(ref_path: str, jobs: list[Job], models: dict, size: int, grid: int, colour_grid: int) -> list:
    """(id, model-sized image or None, cell grid, colour stats) for every image of one photo."""
    maker, out = V4Maker(ref_path, models), []
    for job in jobs:
        made = maker.make(job)
        if made is None:
            out.append((job.image_id, None, None, None))
            continue
        image = model_input(made.image, size)
        out.append((job.image_id, image, to_grid_bytes(grid_of(made, grid), grid), cell_stats(image, colour_grid)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--store", required=True, help="name of the store; also the default folder name")
    ap.add_argument("--out", default="", help="folder of the store (default cache/v4/<store>)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--grid", type=int, default=16)
    ap.add_argument("--colour-grid", type=int, default=32)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--threads", type=int, default=max(1, psutil.cpu_count(logical=False) - 1))
    ap.add_argument("--workers", type=int, default=3, help="photos made at the same time")
    ap.add_argument("--ids-from", default="", help="only the ids of this existing store (for the smoke check)")
    ap.add_argument("--limit", type=int, default=0, help="only this many photos (smoke test)")
    ap.add_argument("--max-gb", type=float, default=25.0)
    ap.add_argument("--posthoc-v3", action="store_true", help="v3 test images, for post-hoc tests of v3 only")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    items = pd.read_parquet(ROOT / args.items)
    if args.ids_from:
        wanted = ids_in(ROOT / args.ids_from)
        items = items[items["image_id"].isin(wanted)]
        print(f"ids in {args.ids_from}: {len(wanted)}, found in {args.items}: {len(items)}", flush=True)
    if args.limit:
        refs = sorted(items["ref_id"].unique())
        chosen = np.random.default_rng(1).choice(refs, min(args.limit, len(refs)), replace=False)
        items = items[items["ref_id"].isin(set(chosen))]
    folder = Path(args.out) if args.out else ROOT / "cache" / "v4" / args.store
    if args.posthoc_v3:
        guard_posthoc_v3(items["split"].unique(), folder.name)
    else:
        guard_v4(items["split"].unique())
    store = ColourStore(folder)
    todo = items[[i not in store for i in items["image_id"]]]
    print(f"items={len(items)} already stored={len(items) - len(todo)} to do={len(todo)}", flush=True)
    net = Backbone(args.size, args.device)
    print(f"DINOv2 {DINO[0]}@{DINO[1][:8]} on {net.device}"
          + (f" ({torch.cuda.get_device_name(0)})" if net.device.type == "cuda" else ""), flush=True)
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}            # stays on the CPU, as in v3
    if items["recipe"].str.startswith("ai:sdxl").any():
        if set(items["split"]) <= {"train", "val"}:
            raise SystemExit("SDXL copies are only for tests; v4 extraction is for training and validation")
        models["sdxl"] = sdxl_round_trip()      # test images only: the guard above has checked the v4 freeze
    manifest.write(folder, ROOT, f"extract_{args.store}", vars(args), {"todo": len(todo), "items": len(items)})

    photos = [(g["ref_path"].iloc[0], [Job(**{f: getattr(r, f) for f in FIELDS}) for r in g.itertuples()])
              for _, g in todo.groupby("ref_id", sort=False)]
    ids: list[str] = []
    images, grids, colours, skipped, failed = [], [], [], [], []
    done, model_seconds, clipped, start = 0, 0.0, [], time.perf_counter()

    def flush(count: int) -> None:
        nonlocal ids, images, grids, colours, skipped, done, model_seconds
        t0, parts = time.perf_counter(), []
        for i in range(0, count, args.batch):
            tokens = net.tokens(images[i:min(i + args.batch, count)])
            feats, share = to_int8(pool_tokens(tokens, args.grid))
            parts.append(feats)
            clipped.append(share)
        model_seconds += time.perf_counter() - t0
        store.add(ids[:count], np.concatenate(parts), np.stack(grids[:count]), skipped,
                  np.stack(colours[:count]))
        ids, images, grids, colours, skipped = ids[count:], images[count:], grids[count:], colours[count:], []
        done += count
        rate = done / (time.perf_counter() - start)
        print(f"stored {done}/{len(todo)} {rate:.2f} images/s (model {done / model_seconds:.2f}/s), about "
              f"{(len(todo) - done) / rate / 60:.0f} min left", flush=True)
        if psutil.virtual_memory().available / 1e9 < MIN_FREE_GB:
            raise SystemExit(f"stopped: less than {MIN_FREE_GB} GB RAM is free. Rerun to resume.")
        if sum(f.stat().st_size for f in folder.glob("*.npy")) / 1e9 > args.max_gb:
            raise SystemExit(f"stopped: the store uses more than {args.max_gb} GB")

    def safe(photo):
        try:
            return make_photo(photo[0], photo[1], models, args.size, args.grid, args.colour_grid), None
        except (OSError, ValueError) as exc:
            return [], f"{photo[0]}: {type(exc).__name__}: {exc}"

    ahead = max(6, 2 * args.workers)
    with ThreadPoolExecutor(args.workers) as pool:
        for s in range(0, len(photos), ahead):
            for rows, error in pool.map(safe, photos[s:s + ahead]):
                if error:
                    failed.append(error)
                for image_id, image, grid, colour in rows:
                    if image is None:
                        skipped.append(image_id)
                    else:
                        ids.append(image_id)
                        images.append(image)
                        grids.append(grid)
                        colours.append(colour)
            while len(ids) >= SHARD:
                flush(SHARD)
        if ids or skipped:
            if ids:
                flush(len(ids))
            else:   # only images that could not be made are left: record them in an empty shard
                dim = net.model.config.hidden_size
                store.add([], np.zeros((0, 1 + args.grid ** 2, dim), np.int8), np.zeros((0, args.grid, args.grid),
                          np.uint8), skipped, np.zeros((0, args.colour_grid, args.colour_grid, 6), np.float16))
    seconds = time.perf_counter() - start
    print(f"DONE new={done} not made={len(store.missing)} failed photos={len(failed)} stored={len(store)} "
          f"clipped={np.mean(clipped) if clipped else 0:.2e} {seconds:.0f}s "
          f"RAM={psutil.Process().memory_info().rss / 1e9:.1f}GB", flush=True)
    for error in failed[:10]:
        print("  failed:", error)
    if args.limit and done:
        total = len(pd.read_parquet(ROOT / args.items, columns=["image_id"]))
        print(f"ESTIMATE for all {total} images: {total * seconds / done / 3600:.2f} h")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
