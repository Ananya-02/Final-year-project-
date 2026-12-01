import numpy as np
import pandas as pd
from PIL import Image

from is_mlph.data.images import jpeg
from scripts_v3 import clean_items as ci


def unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_close_pairs_finds_matches_by_either_measure():
    rng = np.random.default_rng(0)
    a_bits, b_bits = (rng.integers(0, 2, (4, 256), dtype=np.uint8) for _ in range(2))
    a_cls, b_cls = unit(rng.normal(size=(4, 384))), unit(rng.normal(size=(4, 384)))
    assert ci.close_pairs(a_bits, a_cls, b_bits, b_cls) == []
    b_bits[2] = a_bits[1]
    b_bits[2, :40] ^= 1                    # same image by PDQ only
    b_cls[0] = a_cls[3]                    # same image by CLS only
    found = ci.close_pairs(a_bits, a_cls, b_bits, b_cls, block=2)
    assert {(i, j) for i, j, _, _ in found} == {(1, 2), (3, 0)}
    assert dict(((i, j), p) for i, j, p, _ in found)[(1, 2)] == 40


def test_pdq_is_close_for_a_jpeg_copy_and_far_for_another_photo():
    def photo(seed):
        small = np.random.default_rng(seed).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        return Image.fromarray(small).resize((256, 256), Image.Resampling.BICUBIC)

    a, b = ci.pdq_bits(photo(1)), ci.pdq_bits(photo(2))
    copy = ci.pdq_bits(jpeg(photo(1), 60))
    assert a.shape == (256,) and (a != copy).sum() <= 31 < ci.PDQ_LIMIT < (a != b).sum()


def test_removed_photos_take_their_made_up_edits_with_them():
    items = pd.DataFrame({"source_id": ["s1", "s2", "s2", "s3"], "donor_source": ["", "", "s1", "s2"],
                          "image_id": list("abcd")})
    assert ci.remove_photos(items, {"s1"})["image_id"].tolist() == ["b", "d"]
