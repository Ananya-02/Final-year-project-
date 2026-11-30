"""Find failed generations: edits whose masked area is simply filled with black.

The rule uses pixels only and never a model score. It is the same for every dataset.
"""
import numpy as np
from PIL import Image

SIDE = 128
BLACK = 4            # a cell is black if every channel is below this value (0-255)
# No TGIF2 edit lies between 0.50 and 0.80. Three clear failures with a narrow mask score 0.914 because
# of their blended edges. Set from TGIF2 images only, before any model was evaluated (see DECISIONS.md).
MIN_QUERY_BLACK = 0.80
MAX_REF_BLACK = 0.50


def black_shares(ref: Image.Image, query: Image.Image, mask: np.ndarray) -> tuple[float, float]:
    """Share of the masked area that is black in (reference, query). (nan, nan) for an empty mask.

    Everything is averaged to 128x128. Only cells fully inside the mask are used, without the outermost
    ring of cells, because a soft edge blends the fill with the photo. A mask too small for that uses
    all of its full cells, or its most covered cells if it has no full ones.
    """
    soft = Image.fromarray(mask.astype(np.uint8) * 255).resize((SIDE, SIDE), Image.Resampling.BOX)
    cover = np.asarray(soft)
    if cover.max() == 0:
        return float("nan"), float("nan")
    full = cover >= 250
    # a 3x3 minimum removes the outermost ring; padding with "edge" keeps masks that touch the border
    padded = np.pad(full, 1, mode="edge")
    core = np.lib.stride_tricks.sliding_window_view(padded, (3, 3)).all(axis=(2, 3))
    inside = core if core.any() else full if full.any() else cover == cover.max()
    shares = []
    for img in (ref, query):
        small = np.asarray(img.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BOX))
        shares.append(float((small[inside].max(-1) < BLACK).mean()))
    return shares[0], shares[1]


def is_black_fill(ref_share: float, query_share: float) -> bool:
    """True for a failed edit. A naturally dark area in the original is not a failure (nan gives False)."""
    return bool(query_share >= MIN_QUERY_BLACK and ref_share <= MAX_REF_BLACK)
