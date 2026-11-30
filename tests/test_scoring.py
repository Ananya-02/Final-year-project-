"""Baseline scoring: an identical pair scores 0, and the names and directions are right."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageFilter
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.scoring import BITS, NOT_AVAILABLE, PhotoScorer  # noqa: E402


def picture(seed=0):
    small = np.random.default_rng(seed).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((512, 384), Image.Resampling.BICUBIC)


def tokens(seed=0):
    return np.random.default_rng(seed).normal(size=(257, 384)).astype(np.float16)


def test_identical_pair_scores_zero_for_every_baseline():
    scores = PhotoScorer(picture(), tokens()).score(picture(), tokens())
    assert set(scores) == set(BITS)
    assert all(v == 0 for v in scores.values())


def test_a_different_photo_scores_above_zero():
    scores = PhotoScorer(picture(0), tokens(0)).score(picture(1), tokens(1))
    assert all(v > 0 for v in scores.values())


def test_dino_signs_are_fractions_of_their_own_bits():
    changed = tokens()
    changed[0, :96] *= -1  # a quarter of the CLS signs, no patch signs
    scores = PhotoScorer(picture(), tokens()).score(picture(), changed)
    assert scores["dino_cls_sign"] == pytest.approx(0.25, abs=0.01)
    assert scores["dino_patch_sign"] == 0


def test_sharpness_counts_changes_in_both_directions():
    sharp, soft = picture(), picture().filter(ImageFilter.GaussianBlur(4))
    softer = PhotoScorer(sharp, tokens()).score(soft, tokens())["sharpness"]
    sharper = PhotoScorer(soft, tokens()).score(sharp, tokens())["sharpness"]
    assert softer > 0.1 and softer == pytest.approx(sharper)


def test_neuralhash_is_reported_and_not_replaced():
    assert "neuralhash" in NOT_AVAILABLE and "neuralhash" not in BITS
