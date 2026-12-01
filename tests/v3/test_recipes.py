import numpy as np
import pytest
from PIL import Image

from is_mlph.data.images import canonical, jpeg
from is_mlph_v3 import recipes
from is_mlph_v3.recipes import Job, Maker


@pytest.fixture()
def files(tmp_path, monkeypatch):
    monkeypatch.setattr(recipes, "ROOT", tmp_path)
    for seed, name in ((1, "ref"), (2, "edit"), (3, "donor")):
        arr = np.random.default_rng(seed).integers(0, 256, (12, 16, 3), dtype=np.uint8)
        Image.fromarray(arr).resize((160, 120), Image.Resampling.BICUBIC).save(tmp_path / f"{name}.png")
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[30:80, 40:100] = 255
    Image.fromarray(mask).save(tmp_path / "mask.png")
    Image.fromarray(np.zeros_like(mask)).save(tmp_path / "empty.png")
    return tmp_path


def job(recipe, **kw):
    base = {"query_path": "edit.png", "mask_path": "mask.png", "mask_kind": "white", "donor_path": "donor.png",
            "donor_mask": "mask.png", "donor_mask_kind": "white"}
    return Job("x", recipe, **{**base, **kw})


def test_reference_and_v2_variants_match_v2(files):
    m = Maker("ref.png")
    ref = canonical(Image.open(files / "ref.png"))
    assert m.make(job("ref")).image.tobytes() == ref.tobytes()
    assert m.make(job("v2:jpeg50")).image.tobytes() == jpeg(ref, 50).tobytes()


@pytest.mark.parametrize("recipe", ["ref", "v2:crop10", "benign:blur:4", "benign:combo:4", "hard:blur2", "file",
                                    "edit+:5", "made:7"])
def test_recipes_are_repeatable(files, recipe):
    a, b = (Maker("ref.png").make(job(recipe)) for _ in range(2))
    assert a.image.tobytes() == b.image.tobytes()
    assert (a.mask is None) == (b.mask is None)


def test_only_edits_have_a_mask(files):
    m = Maker("ref.png")
    for recipe in ("ref", "v2:webp75", "benign:noise:1", "hard:crop50"):
        assert m.make(job(recipe)).mask is None
    for recipe in ("file", "edit+:1", "made:1"):
        assert m.make(job(recipe)).mask.any()
    assert m.make(job("file", mask_path="")).mask is None     # edits without a usable mask (UltraEdit)


def test_spliced_ai_copy_changes_only_the_mask(files):
    m = Maker("ref.png", {"flip": lambda im: Image.eval(im, lambda v: 255 - v)})
    full, part = (np.asarray(m.make(job(f"ai:flip:{w}")).image, int) for w in ("full", "spliced"))
    ref = np.asarray(m.ref, int)
    assert (full != ref).any() and (part[:10] == ref[:10]).all() and (part[40:70, 60:80] == full[40:70, 60:80]).all()
    assert m.make(job("ai:flip:spliced")).mask is None       # harmless: no area counts as edited


def test_errors(files):
    m = Maker("ref.png")
    with pytest.raises(ValueError):
        m.make(job("nonsense"))
    with pytest.raises(ValueError):
        m.make(job("file", mask_path="empty.png"))
