import numpy as np
import pytest
from PIL import Image

from is_mlph_v3 import augment as aug


def photo(seed=0, size=(120, 90)):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (9, 12, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


def disc(h=90, w=120, r=15):
    y, x = np.mgrid[:h, :w]
    return (y - h // 2) ** 2 + (x - w // 2) ** 2 <= r * r


@pytest.mark.parametrize("family", aug.FAMILIES)
def test_benign_changes_are_repeatable(family):
    a = aug.benign(photo(), family, np.random.default_rng(3))
    b = aug.benign(photo(), family, np.random.default_rng(3))
    assert a.mode == "RGB" and a.size == b.size and a.tobytes() == b.tobytes()


def test_unknown_family_is_an_error():
    with pytest.raises(ValueError):
        aug.benign(photo(), "rotate", np.random.default_rng(0))


@pytest.mark.parametrize("side", aug.SIDES)
def test_crop_side_removes_pixels_only_from_its_side(side):
    img = photo(size=(512, 400))
    out = aug.crop_side(img, 20, side)     # 10 pixels at this size
    lost = 20 if side == "centre" else 10
    assert out.size == (512 - lost, 400 - lost)
    left = 10 if side in ("top_left", "bottom_left", "centre") else 0
    top = 10 if side in ("top_left", "top_right", "centre") else 0
    assert out.getpixel((0, 0)) == img.getpixel((left, top))


def test_edit_processing_keeps_the_size_so_the_mask_still_fits():
    img = photo()
    for seed in range(12):
        out, family = aug.process_edit(img, np.random.default_rng(seed))
        assert out.size == img.size and family not in ("crop", "combo")


def test_target_area_is_in_range_and_often_small():
    values = [aug.target_area(np.random.default_rng(s)) for s in range(500)]
    assert 0.003 <= min(values) and max(values) <= 0.12
    assert 0.5 < np.mean(np.array(values) < 0.03) < 0.75


@pytest.mark.parametrize("make", ["paste", "copy_move", "fill"])
def test_made_up_edits_change_only_the_masked_area(make):
    ref, donor = photo(1), photo(2)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        if make == "paste":
            out, mask = aug.paste_object(ref, donor, disc(), rng)
        elif make == "copy_move":
            out, mask = aug.copy_move(ref, disc(), rng)
        else:
            out, mask = aug.fill_area(ref, disc(), rng)
        assert out.size == ref.size and mask.shape == (ref.height, ref.width) and mask.any()
        changed = np.abs(np.asarray(out, int) - np.asarray(ref, int)).max(-1) > 0
        near = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).filter(
            aug.ImageFilter.MaxFilter(9))) > 0
        assert not (changed & ~near).any()


def test_made_up_edit_is_visible_and_repeatable():
    out = aug.made_up_edit(photo(1), photo(2), disc(), np.random.default_rng(5))
    again = aug.made_up_edit(photo(1), photo(2), disc(), np.random.default_rng(5))
    assert out is not None
    query, mask, kind = out
    assert aug.visible_change(photo(1), query, mask) >= aug.MIN_CHANGE
    assert query.tobytes() == again[0].tobytes() and (mask == again[1]).all() and kind == again[2]


def test_an_invisible_edit_is_refused():
    flat = Image.new("RGB", (100, 80), (90, 90, 90))
    assert aug.made_up_edit(flat, flat, disc(80, 100), np.random.default_rng(0)) is None


def test_empty_mask_is_an_error():
    with pytest.raises(ValueError):
        aug.mask_bounds(np.zeros((4, 4), bool))
