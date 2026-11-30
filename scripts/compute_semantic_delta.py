"""Phase 1: raw CLIP semantic delta for every edit. Rerun to resume.

python scripts/compute_semantic_delta.py --manifest data/manifest_partial.parquet --limit 20
python scripts/compute_semantic_delta.py

Only raw values are saved. They are scaled, and tau is chosen, in a separate step that uses the
SAGI-D training split only. --limit uses SAGI-D training edits only and its own output file.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import time

import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.semantic import ClipDelta, crop_box, mask_box  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def load_pair(row) -> tuple[str, Image.Image | None, Image.Image | None, str]:
    """Returns (image_id, reference crop, query crop, problem). problem is empty when all is well."""
    try:
        box = mask_box(load_mask(ROOT / row.mask_path, row.mask_kind))
        if box is None:
            return row.image_id, None, None, "empty mask"
        crops = []
        for path in (row.ref_path, row.query_path):
            with Image.open(ROOT / path) as im:
                crops.append(crop_box(canonical(im), box))
        return row.image_id, crops[0], crops[1], ""
    except OSError as exc:
        return row.image_id, None, None, f"unreadable: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    clip_cfg = cfg["clip"]
    df = pd.read_parquet(ROOT / args.manifest)
    edits = df[df["op"] == "none"]
    total = len(edits)
    name = "semantic_delta_raw"
    if args.limit:
        pool = edits[(edits["dataset"] == "sagi_d") & (edits["split"] == "train")]
        edits = pool.sample(min(args.limit, len(pool)), random_state=cfg["seed"])
        name += "_smoke"
    out = ROOT / cfg["paths"]["cache"] / f"{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    if out.is_file():
        # the last line can be cut short by a crash, so only complete rows are kept
        old = pd.read_csv(out, dtype={"image_id": str}, on_bad_lines="skip")
        old = old[old["complete"] == 1].drop_duplicates("image_id")
        old.to_csv(out, index=False)
        done = set(old["image_id"])
    else:
        pd.DataFrame(columns=["image_id", "delta_raw", "problem", "complete"]).to_csv(out, index=False)
    todo = edits[~edits["image_id"].isin(done)]
    print(f"edits={len(edits)} already done={len(edits) - len(todo)} to do={len(todo)}", flush=True)
    if todo.empty:
        return

    start = time.perf_counter()
    clip = ClipDelta(clip_cfg["model"], clip_cfg["pretrained"])
    print(f"CLIP ready in {time.perf_counter() - start:.1f}s", flush=True)

    rows = list(todo.itertuples())
    step, problems, start = clip_cfg["batch"], 0, time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, len(rows), step):
            loaded = list(pool.map(load_pair, rows[s:s + step]))
            good = [x for x in loaded if not x[3]]
            values = clip([x[1] for x in good], [x[2] for x in good]) if good else []
            records = [{"image_id": g[0], "delta_raw": float(v), "problem": "", "complete": 1}
                       for g, v in zip(good, values)]
            records += [{"image_id": x[0], "delta_raw": None, "problem": x[3], "complete": 1}
                        for x in loaded if x[3]]
            problems += len(loaded) - len(good)
            pd.DataFrame(records).to_csv(out, mode="a", header=False, index=False)
            count = s + len(loaded)
            if count == len(rows) or (s // step) % 10 == 9:
                print(f"{count}/{len(rows)} {count / (time.perf_counter() - start):.2f} edits/s", flush=True)
    rate = len(rows) / (time.perf_counter() - start)
    print(f"DONE new={len(rows)} problems={problems} {rate:.2f} edits/s "
          f"RAM={psutil.Process().memory_info().rss / 1e9:.2f}GB")

    if args.limit:
        res = pd.read_csv(out).merge(edits[["image_id", "edit_type", "edit_area_fraction"]], on="image_id")
        print(f"ESTIMATE for the {total} edits in {Path(args.manifest).name}: {total / rate / 60:.1f} min")
        print("raw delta on these few training edits (a code check, not a result):")
        print(res["delta_raw"].describe().round(4).to_string())


if __name__ == "__main__":
    main()
