"""Shared image steps. References, benign variants and edits must all start with canonical().

This removes most of the "smaller image means edited" shortcut. It cannot remove everything (an edit
made at low resolution has lost detail), so the image-size control in DECISIONS.md is still needed.
"""
import io
import zlib

import numpy as np
from PIL import Image, ImageFilter

CANONICAL_SIDE = 512
PAPER_SIDE = 1024  # crop lines in the base paper refer to images about 1024 pixels wide


def canonical(img: Image.Image, side: int = CANONICAL_SIDE) -> Image.Image:
    """RGB, long side at most `side`. Never enlarges."""
    img = img.convert("RGB")
    longest = max(img.size)
    if longest <= side:
        return img
    scale = side / longest
    size = tuple(max(1, round(v * scale)) for v in img.size)
    return img.resize(size, Image.Resampling.LANCZOS)


def model_input(img: Image.Image, size: int = 224) -> Image.Image:
    """Resize to a square without cropping, so relative positions still match the mask."""
    return img.resize((size, size), Image.Resampling.BICUBIC)


def _encode(img: Image.Image, fmt: str, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, fmt, quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def jpeg(img: Image.Image, quality: int) -> Image.Image:
    return _encode(img, "JPEG", quality)


def webp(img: Image.Image, quality: int = 75) -> Image.Image:
    return _encode(img, "WEBP", quality)


def resize_back(img: Image.Image, factor: float = 0.5) -> Image.Image:
    small = tuple(max(1, round(v * factor)) for v in img.size)
    return img.resize(small, Image.Resampling.BICUBIC).resize(img.size, Image.Resampling.BICUBIC)


def crop_lines(img: Image.Image, lines: int) -> Image.Image:
    """Remove `lines` rows and columns from the upper left, scaled from a 1024-pixel image."""
    n = max(1, round(lines * max(img.size) / PAPER_SIDE))
    return img.crop((n, n, img.width, img.height))


def blur(img: Image.Image, radius: float = 1.0) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius))


def noise(img: Image.Image, sigma: float = 4.0, seed: int = 0) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + np.random.default_rng(seed).normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(np.round(arr), 0, 255).astype(np.uint8))


SIZE_MATCH = "size_match"


def size_match_op(ref_id: str, ref_size: tuple[int, int], edit_size: tuple[int, int]) -> str:
    """Op name such as 'size_match:512x341': resize the reference to the size of one of its edits.

    If that edit has the size of the reference, a repeatable scale from 0.4 to 0.9 (chosen from the id)
    is used instead, so that the variant is not simply a copy of the reference.
    """
    w, h = edit_size
    if tuple(edit_size) == tuple(ref_size):
        scale = 0.4 + 0.5 * (zlib.crc32(ref_id.encode()) % 1000) / 999
        w, h = (max(1, round(v * scale)) for v in ref_size)
    return f"{SIZE_MATCH}:{w}x{h}"


def make_variant(img: Image.Image, op: str, base: Image.Image | None = None) -> Image.Image:
    """Canonical image for one op. size_match works on the raw image, before canonical(), as edits do.

    base may hold canonical(img) if it is already available.
    """
    if op.startswith(SIZE_MATCH + ":"):
        size = tuple(int(v) for v in op.split(":")[1].split("x"))
        return canonical(img.convert("RGB").resize(size, Image.Resampling.LANCZOS))
    base = canonical(img) if base is None else base
    return base if op == "none" else BENIGN[op](base)


# Applied after canonical(). The spec asks for six variants. It names eight operations, so JPEG 70 and
# the choice between blur and noise are kept for the robustness curves instead of the cached set.
BENIGN = {
    "jpeg50": lambda im: jpeg(im, 50),
    "jpeg90": lambda im: jpeg(im, 90),
    "resize_half": resize_back,
    "crop10": lambda im: crop_lines(im, 10),
    "crop30": lambda im: crop_lines(im, 30),
    "webp75": webp,
}
