"""Harmless-copy job: fixed mask choice, resume, and retry of unreadable files. The VAE is replaced."""
from pathlib import Path
import importlib.util

import numpy as np
import pandas as pd
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_harmless", ROOT / "scripts" / "make_harmless.py")
mh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mh)


def row(photo, edit):
    return {"src_path": f"sagid\\train\\coco\\original\\{photo}.jpg",
            "img_path": f"sagid\\train\\coco\\x\\image\\{edit}.jpg",
            "mask_path": f"sagid\\train\\coco\\x\\mask\\{edit}_mask.png"}


def write_inputs(job):
    for key in ("ref", "mask"):
        job[key].parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), (10, 20, 30)).save(job["ref"])
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[:, :32] = 255
    Image.fromarray(mask).save(job["mask"])


class FakeVae:
    def __init__(self):
        self.calls = 0

    def __call__(self, img):
        self.calls += 1
        return Image.new("RGB", img.size, (200, 200, 200))


def test_one_job_per_photo_and_the_mask_choice_ignores_row_order(tmp_path):
    rows = [row("p1", "b"), row("p1", "a"), row("p2", "c")]
    a = mh.plan(pd.DataFrame(rows), tmp_path / "in", tmp_path / "out")
    b = mh.plan(pd.DataFrame(rows[::-1]), tmp_path / "in", tmp_path / "out")
    assert len(a) == 2 and a == b
    assert next(j for j in a if j["ref"].stem == "p1")["mask"].name == "a_mask.png"


def test_same_file_name_for_two_photos_is_refused(tmp_path):
    other = row("p1", "z")
    other["src_path"] = other["src_path"].replace("coco", "raise")
    with pytest.raises(ValueError, match="same file name"):
        mh.plan(pd.DataFrame([row("p1", "a"), other]), tmp_path, tmp_path)


def test_makes_both_copies_then_skips_finished_photos(tmp_path):
    jobs = mh.plan(pd.DataFrame([row("p1", "a"), row("p2", "c")]), tmp_path / "in", tmp_path / "out")
    ready = next(j for j in jobs if j["ref"].stem == "p1")
    write_inputs(ready)  # p2 has not been downloaded yet
    vae = FakeVae()
    assert mh.run_pass(jobs, vae) == (1, [])
    assert mh.run_pass(jobs, vae) == (0, []) and vae.calls == 1

    with Image.open(ready["full"]) as im:
        assert im.getpixel((60, 24)) == (200, 200, 200)
    with Image.open(ready["spliced"]) as im:
        assert im.getpixel((2, 24)) == (200, 200, 200)  # inside the mask
        assert im.getpixel((62, 24)) == (10, 20, 30)    # outside it
    assert not list((tmp_path / "out").rglob("*.tmp"))


def test_unreadable_file_is_reported_and_tried_again(tmp_path):
    jobs = mh.plan(pd.DataFrame([row("p1", "a")]), tmp_path / "in", tmp_path / "out")
    write_inputs(jobs[0])
    good = jobs[0]["ref"].read_bytes()
    jobs[0]["ref"].write_bytes(good[:len(good) // 2])  # still being downloaded
    made, problems = mh.run_pass(jobs, FakeVae())
    assert made == 0 and len(problems) == 1 and not mh.is_done(jobs[0])
    jobs[0]["ref"].write_bytes(good)
    assert mh.run_pass(jobs, FakeVae()) == (1, [])
