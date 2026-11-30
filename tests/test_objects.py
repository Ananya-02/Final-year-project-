"""Pseudo-object clustering: repeatable, independent of the batch, and able to find clear groups."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.models.hashnet import HashConfig, HashNet  # noqa: E402


def random_patches(b=3, seed=0):
    return torch.randn(b, 256, 384, generator=torch.Generator().manual_seed(seed))


def test_clear_groups_are_found():
    gen = torch.Generator().manual_seed(1)
    truth = torch.arange(256) % 4
    directions = torch.eye(4, 32) * 10
    x = directions[truth] + 0.1 * torch.randn(256, 32, generator=gen)
    ids = cluster_patches(x.unsqueeze(0), k=4)[0]
    for group in range(4):
        assert len(ids[truth == group].unique()) == 1
    assert len(ids.unique()) == 4


def test_repeatable_and_in_range():
    x = random_patches()
    a, b = cluster_patches(x), cluster_patches(x.clone())
    assert torch.equal(a, b)
    assert a.shape == (3, 256) and a.min() >= 0 and a.max() < 6


def test_result_does_not_depend_on_the_other_images():
    x = random_patches()
    together = cluster_patches(x)
    for i in range(3):
        alone = cluster_patches(x[i:i + 1])[0]
        # rounding can differ with the batch size, so allow a few tied patches to move
        assert (alone == together[i]).float().mean() > 0.98


def test_identical_patches_do_not_fail():
    ids = cluster_patches(torch.ones(1, 256, 16))
    assert len(ids.unique()) == 1


def test_bad_k_is_refused():
    with pytest.raises(ValueError):
        cluster_patches(torch.randn(1, 4, 8), k=5)


def test_cluster_numbers_do_not_change_the_hash():
    cfg = HashConfig()
    net = HashNet(cfg).eval()
    tokens = torch.randn(2, 257, 384, generator=torch.Generator().manual_seed(2))
    ids = cluster_patches(tokens[:, 1:])
    renamed = torch.tensor([3, 5, 0, 1, 4, 2])[ids]
    with torch.no_grad():
        a, b = net(tokens, ids)["cell_pre"], net(tokens, renamed)["cell_pre"]
    assert torch.allclose(a, b, atol=1e-5)
    assert int(ids.max()) < cfg.max_objects
