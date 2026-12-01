"""Changes made in memory for v3 training and tests. Every random choice comes from a seeded generator.

- benign: ordinary processing. v2 trained on seven fixed variants, without blur, noise, strong resizing,
  colour changes or crops from other sides.
- edits get the same kinds of processing, so "processed" never means "not edited" (and the other way round).
- made-up edits: small objects cut out with real object masks, copies inside one photo, and filled areas.
"""
from collections.abc import Callable

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from is_mlph.data.images import blur, jpeg, noise, resize_back, webp
from is_mlph.data.vae_regen import splice

FAMILIES = ("jpeg", "webp", "resize", "crop", "blur", "noise", "colour", "combo")
PAPER_SIDE = 1024


def crop_side(img: Image.Image, lines: int, side: str) -> Image.Image:
    """Remove rows and columns (scaled from a 1024-pixel image) from one corner, or from every side."""
    n = max(1, round(lines * max(img.size) / PAPER_SIDE))
    w, h = img.size
    if min(w, h) <= 2 * n + 8:      # too small to crop
        return img
    box = {"top_left": (n, n, w, h), "bottom_right": (0, 0, w - n, h - n), "top_right": (0, n, w - n, h),
           "bottom_left": (n, 0, w, h - n), "centre": (n, n, w - n, h - n)}[side]
    return img.crop(box)


SIDES = ("top_left", "bottom_right", "top_right", "bottom_left", "centre")


def colour(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Small changes in brightness, contrast and saturation, as in normal photo editing."""
    for kind in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        img = kind(img).enhance(float(rng.uniform(0.85, 1.15)))
    return img


def benign(img: Image.Image, family: str, rng: np.random.Generator) -> Image.Image:
    if family == "jpeg":
        return jpeg(img, int(rng.integers(40, 96)))
    if family == "webp":
        return webp(img, int(rng.integers(40, 91)))
    if family == "resize":
        return resize_back(img, float(rng.uniform(0.25, 0.9)))
    if family == "crop":
        return crop_side(img, int(rng.integers(2, 61)), SIDES[int(rng.integers(len(SIDES)))])
    if family == "blur":
        return blur(img, float(rng.uniform(0.3, 2.2)))
    if family == "noise":
        return noise(img, float(rng.uniform(1.0, 9.0)), seed=int(rng.integers(2 ** 31)))
    if family == "colour":
        return colour(img, rng)
    if family == "combo":     # two different kinds, then a JPEG save, as when an image is shared
        first, second = rng.permutation(["resize", "blur", "noise", "colour", "crop"])[:2]
        return jpeg(benign(benign(img, first, rng), second, rng), int(rng.integers(50, 91)))
    raise ValueError(f"unknown family: {family}")


# crop changes the position of the edit relative to its mask, so edits use the other families only
EDIT_FAMILIES = tuple(f for f in FAMILIES if f not in ("crop", "combo"))


def process_edit(img: Image.Image, rng: np.random.Generator) -> tuple[Image.Image, str]:
    family = EDIT_FAMILIES[int(rng.integers(len(EDIT_FAMILIES)))]
    return benign(img, family, rng), family


# ---------- edits made in this project ----------
def mask_bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise ValueError("the mask is empty")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def target_area(rng: np.random.Generator, low: float = 0.003, high: float = 0.12) -> float:
    """Share of the image. Chosen on a log scale, so about 60% of the made-up edits cover under 3%."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def place(shape_hw: tuple[int, int], cut: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The cut-out mask at a random position in a full-size boolean mask."""
    h, w = shape_hw
    ch, cw = cut.shape
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    full = np.zeros((h, w), dtype=bool)
    full[y:y + ch, x:x + cw] = cut
    return full


def resize_cut(image: Image.Image, mask: np.ndarray, area: float, size: tuple[int, int],
               ) -> tuple[Image.Image, np.ndarray]:
    """Cut out the masked object and scale it to cover about `area` of an image of `size` (w, h)."""
    x0, y0, x1, y1 = mask_bounds(mask)
    cut = mask[y0:y1, x0:x1]
    scale = np.sqrt(area * size[0] * size[1] / max(1, cut.sum()))
    w = int(np.clip(round((x1 - x0) * scale), 4, int(size[0] * 0.9)))
    h = int(np.clip(round((y1 - y0) * scale), 4, int(size[1] * 0.9)))
    small = Image.fromarray(cut.astype(np.uint8) * 255).resize((w, h), Image.Resampling.BILINEAR)
    obj = image.crop((x0, y0, x1, y1)).resize((w, h), Image.Resampling.LANCZOS)
    return obj, np.asarray(small) > 127


def paste_object(ref: Image.Image, donor: Image.Image, donor_mask: np.ndarray,
                 rng: np.random.Generator) -> tuple[Image.Image, np.ndarray]:
    """Put an object from another photo into this one. Both images must be canonical RGB."""
    if donor_mask.shape != (donor.height, donor.width):
        donor_mask = np.asarray(Image.fromarray(donor_mask.astype(np.uint8) * 255).resize(donor.size)) > 127
    obj, cut = resize_cut(donor, donor_mask, target_area(rng), ref.size, )
    full = place((ref.height, ref.width), cut, rng)
    x0, y0 = mask_bounds_of_cut(full, cut)
    layer = ref.copy()
    layer.paste(obj, (x0, y0))
    return blend(ref, layer, full), full


def mask_bounds_of_cut(full: np.ndarray, cut: np.ndarray) -> tuple[int, int]:
    """Top-left corner of the pasted box (the mask inside the box may not touch its edges)."""
    fx, fy, _, _ = mask_bounds(full)
    cx, cy, _, _ = mask_bounds(cut)
    return fx - cx, fy - cy


def copy_move(ref: Image.Image, shape: np.ndarray, rng: np.random.Generator) -> tuple[Image.Image, np.ndarray]:
    """Copy one object-shaped part of the photo to another place in the same photo."""
    if shape.shape != (ref.height, ref.width):
        shape = np.asarray(Image.fromarray(shape.astype(np.uint8) * 255).resize(ref.size)) > 127
    _, cut = resize_cut(ref, shape, target_area(rng), ref.size)
    full = place((ref.height, ref.width), cut, rng)
    x0, y0 = mask_bounds_of_cut(full, cut)
    ch, cw = cut.shape
    sx, sy = int(rng.integers(0, ref.width - cw + 1)), int(rng.integers(0, ref.height - ch + 1))
    layer = ref.copy()
    layer.paste(ref.crop((sx, sy, sx + cw, sy + ch)), (x0, y0))
    return blend(ref, layer, full), full


def fill_area(ref: Image.Image, shape: np.ndarray, rng: np.random.Generator) -> tuple[Image.Image, np.ndarray]:
    """Remove an object-shaped part with classical inpainting (OpenCV), with no AI model."""
    _, cut = resize_cut(ref, shape if shape.shape == (ref.height, ref.width) else
                        np.asarray(Image.fromarray(shape.astype(np.uint8) * 255).resize(ref.size)) > 127,
                        target_area(rng), ref.size)
    full = place((ref.height, ref.width), cut, rng)
    grown = cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(np.asarray(ref), grown * 255, 3, cv2.INPAINT_TELEA)
    return blend(ref, Image.fromarray(filled), full), full


def blend(ref: Image.Image, layer: Image.Image, mask: np.ndarray, radius: float = 1.0) -> Image.Image:
    """Use `layer` inside the mask, with a narrow soft edge. (v2's splice edge would hide very small edits.)"""
    soft = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.GaussianBlur(radius))
    return Image.composite(layer, ref, soft)


def visible_change(ref: Image.Image, query: Image.Image, mask: np.ndarray) -> float:
    """Mean absolute colour change (0-255) inside the mask."""
    a, b = np.asarray(ref, dtype=np.float32), np.asarray(query, dtype=np.float32)
    return float(np.abs(a - b)[mask].mean()) if mask.any() else 0.0


MIN_CHANGE = 14.0     # a weaker change may be invisible, so it must not be labelled as an edit


def made_up_edit(ref: Image.Image, donor: Image.Image, donor_mask: np.ndarray, rng: np.random.Generator,
                 regen: Callable[[Image.Image], Image.Image] | None = None, tries: int = 4,
                 ) -> tuple[Image.Image, np.ndarray, str] | None:
    """One visible made-up edit, or None. regen (an AI round trip) is sometimes applied inside the mask,
    so that traces of an AI model do not separate these edits from harmless AI copies."""
    for _ in range(tries):
        kind = ("paste", "paste", "copy_move", "fill")[int(rng.integers(4))]
        if kind == "paste":
            query, mask = paste_object(ref, donor, donor_mask, rng)
        elif kind == "copy_move":
            query, mask = copy_move(ref, donor_mask, rng)
        else:
            query, mask = fill_area(ref, donor_mask, rng)
        if mask.any() and visible_change(ref, query, mask) >= MIN_CHANGE:
            if regen is not None and rng.random() < 0.5:
                query, kind = splice(query, regen(query), mask), kind + "+regen"
            return query, mask, kind
    return None
