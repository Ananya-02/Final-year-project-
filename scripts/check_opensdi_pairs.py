"""Do the OpenSDI FLUX partial edits that share an id with a real image show the same photo?

Downloads the FLUX test files (about 3.3 GB, resumable), then compares each shared-id pair OUTSIDE the
edit mask. Shuffled pairs are the control: real pairs should differ much less than shuffled ones.
Images are read one row group at a time and kept only as small thumbnails, so RAM use stays low.
"""
from pathlib import Path
import io
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

FAKE, REAL = "partial/flux/fake/", "partial/flux/real/"


def thumb(cell: dict, mode: str) -> np.ndarray:
    img = Image.open(io.BytesIO(cell["bytes"])).convert(mode)
    return np.asarray(img.resize((64, 64), Image.Resampling.BOX), dtype=np.float32)


def outside_difference(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute difference (0-255) where the mask is black. NaN if the mask covers almost everything."""
    keep = mask < 8
    return float(np.abs(a - b)[keep].mean()) if keep.mean() > 0.05 else float("nan")


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    cfg = load_config()
    out = ROOT / cfg["paths"]["data"] / "opensdi"
    start = time.perf_counter()
    snapshot_download("nebula/OpenSDI_test", repo_type="dataset", local_dir=out,
                      allow_patterns=["data/flux-*.parquet"], max_workers=2)
    files = sorted((out / "data").glob("flux-*.parquet"))
    print(f"files={len(files)} {sum(f.stat().st_size for f in files) / 1e9:.2f}GB "
          f"{time.perf_counter() - start:.0f}s", flush=True)

    keys = [k for f in files for k in pq.read_table(f, columns=["key"])["key"].to_pylist()]
    fake_ids = {Path(k).stem for k in keys if k.startswith(FAKE)}
    real_ids = {Path(k).stem for k in keys if k.startswith(REAL)}
    shared = fake_ids & real_ids
    print(f"shared ids: {len(shared)}", flush=True)

    fakes, reals, masks = {}, {}, {}
    for f in files:
        pf = pq.ParquetFile(f)
        for group in range(pf.num_row_groups):
            names = pf.read_row_group(group, columns=["key"])["key"].to_pylist()
            wanted = [i for i, k in enumerate(names)
                      if k.startswith((FAKE, REAL)) and Path(k).stem in shared]
            if not wanted:
                continue
            table = pf.read_row_group(group, columns=["image", "mask"]).take(wanted)
            for i, row in zip(wanted, table.to_pylist()):
                stem = Path(names[i]).stem
                if names[i].startswith(FAKE):
                    fakes[stem] = thumb(row["image"], "RGB")
                    if row["mask"] is not None:
                        masks[stem] = thumb(row["mask"], "L")
                else:
                    reals[stem] = thumb(row["image"], "RGB")

    ids = sorted(s for s in shared if s in fakes and s in reals and s in masks)
    print(f"pairs with a fake, a real and a mask: {len(ids)}")
    if len(ids) < 2:
        raise SystemExit("not enough complete pairs to compare")
    print(f"median masked area: {np.median([(masks[s] > 127).mean() for s in ids]):.3f}")

    rows = []
    for i, s in enumerate(ids):
        other = ids[(i + len(ids) // 2) % len(ids)]  # control: a different real photo, same mask
        rows.append({"id": s, "paired": outside_difference(fakes[s], reals[s], masks[s]),
                     "shuffled": outside_difference(fakes[s], reals[other], masks[s])})
    res = pd.DataFrame(rows)
    res.to_csv(out / "pair_check.csv", index=False)
    print("\ndifference outside the mask (0-255):")
    print(res[["paired", "shuffled"]].describe(percentiles=[0.05, 0.5, 0.95]).round(2).to_string())
    print("No pass/fail cut-off is applied here. Compare the two columns, then look at some pairs.")


if __name__ == "__main__":
    main()
