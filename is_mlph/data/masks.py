"""Edit masks from every dataset as boolean arrays. True means edited."""
from pathlib import Path

import numpy as np
from PIL import Image


def load_mask(path: Path, kind: str) -> np.ndarray:
    """kind 'white': white is edited (SAGI-D, OpenSDI). kind 'alpha': transparent is edited (MagicBrush)."""
    with Image.open(path) as im:
        if kind == "alpha":
            return np.asarray(im.convert("RGBA").getchannel("A")) < 128
        if kind == "white":
            return np.asarray(im.convert("L")) > 127
    raise ValueError(f"unknown mask kind: {kind}")


def mask_grid(mask: np.ndarray, grid: int = 8) -> np.ndarray:
    """Edited fraction of each cell, float32 [grid, grid]."""
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(im.resize((grid, grid), Image.Resampling.BOX), dtype=np.float32) / 255.0
