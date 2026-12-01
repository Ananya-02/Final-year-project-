"""Compact feature store: one normalised CLS vector and a grid of pooled patch vectors per image, as int8.

After a fixed layer norm, values are mostly between -8 and 8. One step is 1/16, so rounding changes a value
by at most 1/32. Values outside the range are clipped, and the share of clipped values is reported.
Shards are written the same crash-safe way as v2's FeatureCache: the arrays first, then their index.

Each shard also holds the edited share of every cell (0 to 200 for 0% to 100%, NO_MASK if unknown or none).
"""
from pathlib import Path
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

SCALE = 16.0
NO_MASK = 255


def pool_tokens(tokens: torch.Tensor, grid: int) -> torch.Tensor:
    """[B, 1 + side * side, D] -> [B, 1 + grid * grid, D]: CLS first, then average-pooled patches."""
    x = F.layer_norm(tokens.float(), (tokens.shape[-1],))
    side = int(round((x.shape[1] - 1) ** 0.5))
    if side * side != x.shape[1] - 1 or side % grid:
        raise ValueError(f"cannot pool a {side}x{side} grid to {grid}x{grid}")
    b, _, d = x.shape
    patches = x[:, 1:].transpose(1, 2).reshape(b, d, side, side)
    pooled = F.avg_pool2d(patches, side // grid).flatten(2).transpose(1, 2)
    return torch.cat([x[:, :1], pooled], 1)


def to_int8(x: torch.Tensor) -> tuple[np.ndarray, float]:
    scaled = torch.round(x * SCALE)
    clipped = float((scaled.abs() > 127).float().mean())
    return scaled.clamp(-127, 127).to(torch.int8).numpy(), clipped


def to_float(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x)).float() / SCALE


def to_grid_bytes(share: np.ndarray | None, grid: int) -> np.ndarray:
    if share is None:
        return np.full((grid, grid), NO_MASK, dtype=np.uint8)
    return np.round(np.clip(share, 0, 1) * 200).astype(np.uint8)


class Store:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.where: dict[str, tuple[int, int]] = {}
        self.open: dict[int, np.ndarray] = {}
        self.open_grids: dict[int, np.ndarray] = {}
        self.missing: set[str] = set()          # made-up edits that could not be made visible
        self.next = 0
        for index in sorted(self.folder.glob("shard_*.csv")):
            number = int(index.stem.split("_")[1])
            self._register(number, pd.read_csv(index, dtype={"id": str}, keep_default_na=False))

    def _register(self, number: int, index: pd.DataFrame) -> None:
        kept = index[index["kept"]]
        self.where.update({i: (number, r) for r, i in enumerate(kept["id"])})
        self.missing |= set(index.loc[~index["kept"], "id"])
        self.next = max(self.next, number + 1)

    def __contains__(self, item: str) -> bool:
        return item in self.where or item in self.missing

    def __len__(self) -> int:
        return len(self.where)

    def add(self, ids: list[str], feats: np.ndarray, grids: np.ndarray, skipped: list[str]) -> None:
        if feats.dtype != np.int8 or len(feats) != len(ids):
            raise ValueError("feats must be int8 with one row per id")
        if grids.dtype != np.uint8 or len(grids) != len(ids):
            raise ValueError("grids must be uint8 with one row per id")
        everything = [*ids, *skipped]
        if len(set(everything)) != len(everything) or any(i in self for i in everything):
            raise ValueError("ids must be new and unique")
        number, tmp = self.next, self.folder / "tmp.npy"
        np.save(tmp, feats)
        os.replace(tmp, self.folder / f"shard_{number:05d}.npy")
        np.save(tmp, grids)
        os.replace(tmp, self.folder / f"grids_{number:05d}.npy")
        index = pd.DataFrame({"id": everything, "kept": [True] * len(ids) + [False] * len(skipped)})
        index_tmp = self.folder / "tmp.index"
        index.to_csv(index_tmp, index=False)
        os.replace(index_tmp, self.folder / f"shard_{number:05d}.csv")
        self._register(number, index)

    def get(self, item: str) -> np.ndarray:
        number, row = self.where[item]
        if number not in self.open:
            self.open[number] = np.load(self.folder / f"shard_{number:05d}.npy", mmap_mode="r")
        return np.array(self.open[number][row])

    def grid(self, item: str) -> np.ndarray | None:
        """Edited share of each cell (0 to 1), or None when there is no known edited area."""
        number, row = self.where[item]
        if number not in self.open_grids:
            self.open_grids[number] = np.load(self.folder / f"grids_{number:05d}.npy")
        values = self.open_grids[number][row]
        return None if (values == NO_MASK).all() else values.astype(np.float32) / 200
