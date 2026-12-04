"""v3's feature store plus the colour statistics of every image, written in the same crash-safe order.

Each shard gets colour_NNNNN.npy (float16 [N, grid, grid, 6]) before its index file, so a shard that has an
index always has all of its arrays. A v4 store can be read by v3's Store as well.
"""
from pathlib import Path
import os

import numpy as np

from is_mlph_v3.store import Store


class ColourStore(Store):
    def __init__(self, folder: Path) -> None:
        super().__init__(folder)
        self.open_colour: dict[int, np.ndarray] = {}

    def add(self, ids: list[str], feats: np.ndarray, grids: np.ndarray, skipped: list[str],
            colour: np.ndarray | None = None) -> None:
        if colour is None or colour.dtype != np.float16 or len(colour) != len(ids):
            raise ValueError("colour must be float16 with one row per id")
        tmp = self.folder / "tmp_colour.npy"
        np.save(tmp, colour)
        os.replace(tmp, self.folder / f"colour_{self.next:05d}.npy")
        super().add(ids, feats, grids, skipped)

    def colour(self, item: str) -> np.ndarray:
        number, row = self.where[item]
        if number not in self.open_colour:
            self.open_colour[number] = np.load(self.folder / f"colour_{number:05d}.npy", mmap_mode="r")
        return np.array(self.open_colour[number][row])
