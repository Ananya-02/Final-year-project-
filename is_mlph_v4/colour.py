"""Colour statistics of each cell, measured on the exact image that DINOv2 sees.

For every cell of a `grid` x `grid` layout: the mean and the standard deviation of R, G and B (0 to 1).
They are stored as raw numbers, so that the bit coding (M3 in docs_v4/PLAN_v4.md) can be chosen later on
validation data without making the images again.

Why the mean is useful against pixel attacks: if no pixel value changes by more than eps, no cell mean
changes by more than eps either. This bound is plain arithmetic and holds for any attack of that size.
"""
import numpy as np
from PIL import Image


def cell_stats(image: Image.Image, grid: int = 32) -> np.ndarray:
    """float16 [grid, grid, 6]: mean R, G, B, then std R, G, B of each cell. The image must be square."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    if h != w or h % grid:
        raise ValueError(f"a {w}x{h} image cannot be split into {grid}x{grid} equal cells")
    s = h // grid
    cells = arr.reshape(grid, s, grid, s, 3)
    mean = cells.mean((1, 3))
    std = cells.std((1, 3))
    return np.concatenate([mean, std], -1).astype(np.float16)


def relative_mean(stats: np.ndarray) -> np.ndarray:
    """Cell means minus the mean of the whole image. A uniform brightness shift leaves this unchanged."""
    mean = stats[..., :3].astype(np.float32)
    return mean - mean.mean((0, 1), keepdims=True)
