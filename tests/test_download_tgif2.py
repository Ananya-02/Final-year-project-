"""TGIF2: name matching, safe file names, stream reading and the pair check. No network."""
from pathlib import Path
import importlib.util
import io
import tarfile

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_tgif2", ROOT / "scripts" / "download_tgif2.py")
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)


def png(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def archive(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def noise(seed, size=(1000, 800)):
    small = np.random.default_rng(seed).integers(0, 256, (16, 20, 3), dtype=np.uint8)
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


@pytest.mark.parametrize("key,name,expected", [
    ("mask_object", "testing/cat/42_mask_segm.png_ps_mask.png", ("42", "42_segm_mask.png")),
    ("mask_object", "testing/cat/42_mask_segm_512.png", None),
    ("mask_random", "testing/cat/42_mask_random.png", ("42", "42_random_mask.png")),
    ("mask_random", "testing/cat/42_mask_random_1024.png", None),
    ("orig", "testing/cat/42_orig.png", ("42", "42_orig.png")),
    ("orig", "testing/cat/42_orig_1024.png", None),
    ("edit_object", "t/42_mask_bbox.png_ps_mask.png_flux1filldev_2.png", ("42", "42_bbox_2.png")),
    ("edit_random", "t/42_mask_random.png_spliced_flux1filldev_0.png", ("42", "42_random_0.png")),
    ("orig", "../../42_orig.png", ("42", "42_orig.png")),
])
def test_names_seen_in_the_archives_are_matched(key, name, expected):
    assert dt.parse(key, name) == expected


def test_stream_keeps_chosen_photos_under_safe_names(tmp_path):
    data = archive({"../../1_orig.png": png(noise(1)), "t/2_orig.png": png(noise(2)),
                    "t/1_orig_1024.png": b"not an image"})
    sizes = {}
    assert dt.read_archive(io.BytesIO(data), "orig", tmp_path, {"1"}, sizes) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["1_orig.png"]
    assert sizes == {"1_orig.png": (1000, 800)}
    with Image.open(tmp_path / "1_orig.png") as im:
        assert im.size == (512, 410)
    assert dt.read_archive(io.BytesIO(data), "orig", tmp_path, {"1"}, sizes) == 0  # resume


def test_a_cut_off_archive_raises_an_error(tmp_path):
    data = archive({f"t/{i}_orig.png": png(noise(i)) for i in range(5)})
    with pytest.raises((tarfile.TarError, OSError, EOFError)):
        dt.read_archive(io.BytesIO(data[:len(data) // 2]), "orig", tmp_path, None, {})


def test_photo_choice_is_repeatable():
    ids = {str(i) for i in range(50)}
    assert dt.choose_photos(ids, 10, 1) == dt.choose_photos(set(sorted(ids)), 10, 1)
    assert len(dt.choose_photos(ids, 10, 1)) == 10


def test_pairs_need_all_files_and_one_size_and_real_pairs_differ_less(tmp_path):
    sizes = {}

    def put(name, img, size):
        img.save(tmp_path / name)
        sizes[name] = size

    for photo in ("1", "2"):
        ref = noise(int(photo), (256, 200))
        edit = np.array(ref)
        edit[50:100, 50:100] = 0
        mask = np.zeros((200, 256), dtype=np.uint8)
        mask[45:105, 45:105] = 255
        put(f"{photo}_orig.png", ref, (256, 200))
        put(f"{photo}_segm_0.png", Image.fromarray(edit), (256, 200))
        put(f"{photo}_segm_1.png", Image.fromarray(edit), (999, 200))  # other original size
        put(f"{photo}_segm_mask.png", Image.fromarray(mask), (256, 200))
    pairs = dt.build_pairs(tmp_path, {"1", "2"}, sizes)
    assert pairs["query"].tolist() == ["1_segm_0.png", "2_segm_0.png"]
    assert (pairs["outside_diff"] < 1).all() and (pairs["control_diff"] > 10).all()
    assert pairs["source_id"].tolist() == ["coco_1", "coco_2"]
