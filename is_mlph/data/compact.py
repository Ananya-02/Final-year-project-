"""Load cached DINOv2 tokens as compact fp16 arrays in RAM. Nothing is written to disk."""
import numpy as np
import torch

from is_mlph.data.feature_cache import FeatureCache
from is_mlph.data.objects import cluster_patches
from is_mlph.models.hashnet import HashNet


def load_compact(ids: list[str], cache: FeatureCache, net: HashNet, k: int, batch: int = 64) -> np.ndarray:
    """One row per id, in the same order: [N, 1 + 2 * grid * grid, dim], fp16.

    Every image is clustered from its own patches. Missing ids are an error and are never skipped.
    """
    missing = [i for i in ids if i not in cache]
    if missing:
        raise KeyError(f"{len(missing)} ids are not in the feature cache, for example {missing[:3]}")
    if not ids:
        raise ValueError("no ids were given")
    if k > net.cfg.max_objects:
        raise ValueError("k is larger than max_objects")
    out = None
    for start in range(0, len(ids), batch):
        tokens = torch.from_numpy(np.stack([cache.get(i) for i in ids[start:start + batch]])).float()
        groups = cluster_patches(tokens[:, 1:], k) if net.cfg.use_object else None
        rows = net.compact(tokens, groups).numpy().astype(np.float16)
        if out is None:
            out = np.empty((len(ids), *rows.shape[1:]), dtype=np.float16)
        out[start:start + len(rows)] = rows
    if not np.isfinite(out).all():
        raise ValueError("compact features contain values that are not finite")
    return out
