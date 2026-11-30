"""White-box attack: limits, 8-bit output, gradients to the tokens, and before/after counting."""
from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.attack.pgd import pgd_minimise, to_8bit  # noqa: E402
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.losses import LossConfig, soft_distance  # noqa: E402
from is_mlph.models.hashnet import HashNet  # noqa: E402
from scripts.whitebox import summarise  # noqa: E402


def image(seed):
    return to_8bit(torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(seed)))


def test_attack_lowers_the_distance_and_respects_every_limit():
    start, goal = image(0), image(1)
    distance = lambda x: (x - goal).pow(2).mean()  # noqa: E731
    out = pgd_minimise(start, distance, eps=8 / 255, step=1 / 255, steps=20)
    assert distance(out) < distance(start)
    assert (out - start).abs().max() <= 8 / 255 + 1e-6
    assert out.min() >= 0 and out.max() <= 1
    assert torch.allclose(out, to_8bit(out), atol=1e-6)


def test_attack_is_repeatable():
    start, goal = image(0), image(1)
    distance = lambda x: (x - goal).abs().mean()  # noqa: E731
    a, b = (pgd_minimise(start, distance, 4 / 255, 1 / 255, 5) for _ in range(2))
    assert torch.equal(a, b)


def test_result_is_never_worse_than_the_start():
    start = image(2)
    distance = lambda x: (x - start).abs().mean()  # noqa: E731  already at the minimum
    assert torch.equal(pgd_minimise(start, distance, 8 / 255, 2 / 255, 10), start)


def test_start_must_be_an_8_bit_image():
    with pytest.raises(ValueError, match="8-bit"):
        pgd_minimise(torch.full((1, 3, 4, 4), 0.1234), lambda x: x.sum(), 0.1, 0.1, 1)


def test_gradient_version_gives_the_same_values_and_reaches_the_tokens():
    net = HashNet().eval().requires_grad_(False)
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randn(1, 257, 384, generator=gen, requires_grad=True)
    ref_tokens = torch.randn(1, 257, 384, generator=gen)
    ids, ref_ids = cluster_patches(tokens[:, 1:]), cluster_patches(ref_tokens[:, 1:])
    with_grad = net.compact_with_grad(tokens, ids)
    assert torch.equal(with_grad.detach(), net.compact(tokens, ids))
    assert not net.compact(tokens, ids).requires_grad
    ref = net.forward_compact(net.compact(ref_tokens, ref_ids))
    soft_distance(net.forward_compact(with_grad), ref, LossConfig()).sum().backward()
    assert torch.isfinite(tokens.grad).all()
    assert tokens.grad[:, 0].abs().sum() > 0 and tokens.grad[:, 1:].abs().sum() > 0


def test_edits_missed_before_the_attack_are_not_counted_as_attack_successes():
    res = pd.DataFrame({"attack": "a", "method": "m", "before": [0.1, 0.9, 0.9, 0.9],
                        "after": [0.1, 0.2, 0.8, 0.5],
                        "soft_before": [0.4] * 4, "soft_after": [0.1] * 4})
    row = summarise(res, {"m": 0.5}).iloc[0]  # a score of exactly 0.5 is not flagged
    assert row["missed_before"] == 1 and row["missed_after"] == 3
    assert row["caught_before"] == 3 and row["newly_evades"] == 2
    assert row["new_evasion_rate"] == pytest.approx(2 / 3)
    assert row["soft_drop"] == pytest.approx(0.75)
