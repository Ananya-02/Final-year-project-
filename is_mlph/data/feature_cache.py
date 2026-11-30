"""Resumable feature cache: fp16 .npy shards, each with a small CSV index.

A shard counts only when its index exists. The array is written first and the index second, both
through a temporary file. A crash can therefore leave an unused array, but never a half-written entry.
"""
from pathlib import Path
import os

import numpy as np
import pandas as pd


class FeatureCache:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._where: dict[str, tuple[int, int]] = {}
        self._open: dict[int, np.ndarray] = {}
        self._next = 0
        for index in sorted(self.folder.glob("shard_*.csv")):
            number = int(index.stem.split("_")[1])
            self._register(number, pd.read_csv(index, dtype={"id": str})["id"].tolist())

    def _register(self, number: int, ids: list[str]) -> None:
        self._where.update({item: (number, row) for row, item in enumerate(ids)})
        self._next = max(self._next, number + 1)

    def _path(self, number: int, ext: str) -> Path:
        return self.folder / f"shard_{number:05d}.{ext}"

    def __contains__(self, item: str) -> bool:
        return item in self._where

    def __len__(self) -> int:
        return len(self._where)

    def add(self, ids: list[str], feats: np.ndarray) -> None:
        if len(ids) != len(feats) or len(set(ids)) != len(ids):
            raise ValueError("ids must be unique and match the number of feature rows")
        if any(i in self._where for i in ids):
            raise ValueError("some ids are already in the cache")
        if feats.dtype != np.float16 or not np.isfinite(feats).all():
            raise ValueError("features must be finite float16 values")
        number = self._next
        array_tmp = self.folder / f"tmp_{number:05d}.npy"
        np.save(array_tmp, feats)
        os.replace(array_tmp, self._path(number, "npy"))
        index_tmp = self.folder / f"tmp_{number:05d}.index"
        pd.DataFrame({"id": ids}).to_csv(index_tmp, index=False)
        os.replace(index_tmp, self._path(number, "csv"))
        self._register(number, ids)

    def get(self, item: str) -> np.ndarray:
        """Read one entry. Shards are memory-mapped, so a whole shard is never loaded into RAM."""
        number, row = self._where[item]
        if number not in self._open:
            self._open[number] = np.load(self._path(number, "npy"), mmap_mode="r")
        return np.array(self._open[number][row])
