"""Time the pseudo-object clustering on cached features of SAGI-D training images. Not a result."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    torch.set_num_threads(4)  # leave CPU time for the background jobs
    cfg = load_config()
    feat = cfg["features"]
    cache = FeatureCache(ROOT / cfg["paths"]["cache"] / f"{feat['model'].split('/')[-1]}_{feat['size']}")
    df = pd.read_parquet(ROOT / "data" / "manifest_partial.parquet")
    train = df[(df["dataset"] == "sagi_d") & (df["split"] == "train")]
    ids = [i for i in train["image_id"].sample(frac=1, random_state=cfg["seed"]) if i in cache][:20]
    print(f"cache entries={len(cache)} manifest rows={len(df)} images used={len(ids)}")
    if not ids:
        raise SystemExit("no cached training features found")

    patches = torch.from_numpy(np.stack([cache.get(i)[1:] for i in ids])).float()
    k = cfg["objects"]["k"]
    cluster_patches(patches[:2], k)  # warm-up
    start = time.perf_counter()
    groups = cluster_patches(patches, k)
    took = time.perf_counter() - start
    sizes = torch.nn.functional.one_hot(groups, k).sum(1)
    print(f"MEASURED {len(ids) / took:.0f} images/s with 4 threads (batch of {len(ids)})")
    print(f"used clusters per image: {(sizes > 0).sum(1).tolist()}")
    print(f"largest cluster, share of patches: median {(sizes.max(1).values / 256).median():.2f}")


if __name__ == "__main__":
    main()
