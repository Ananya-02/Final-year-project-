"""MADPHash-lite on random weights and made-up images. No download and no real data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.madphash_lite import (HASH_VALUES, STORED_BITS, MadpHashLite,  # noqa: E402
                                             to_batch, triplet_losses)
from scripts.madphash_lite import pick_triplets  # noqa: E402


@pytest.fixture(scope="module")
def model():
    """Random weights, with batch-norm statistics measured first. Pretrained weights already have them.

    Without this, a random network with frozen batch norm gives identical hashes for every image, so
    the tamper head has no input (see scripts/check_madphash_gradients.py).
    """
    torch.manual_seed(0)
    net = MadpHashLite(pretrained=False)
    norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in norms:
        m.train()
        m.reset_running_stats()
        m.momentum = None   # plain average over the batches below
    with torch.no_grad():
        for seed in range(3):
            net.hashes(torch.randn(8, 3, 64, 64, generator=torch.Generator().manual_seed(100 + seed)))
    return net.eval()


def test_hash_size_and_repeatability(model):
    model.eval()
    images = [Image.new("RGB", (300, 200), (i * 60, 90, 30)) for i in range(2)]
    with torch.no_grad():
        a, b = model.hashes(to_batch(images)), model.hashes(to_batch(images))
    assert a.shape == (2, HASH_VALUES) and torch.equal(a, b)
    assert STORED_BITS == 2048


def test_batch_norm_statistics_stay_frozen_in_training(model):
    model.train()
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert model.training and norms and not any(m.training for m in norms)
    model.eval()


def test_triplet_terms_are_zero_only_when_the_margins_are_met(model):
    ref = torch.zeros(2, HASH_VALUES)
    ref[1, 0] = 10.0                # the two photos are 10 apart (margin 5 is met)
    edit = ref.clone()
    edit[:, 1] = 2.0                # 2 away from the reference (margin 1 is met)
    good = triplet_losses(model, ref, ref.clone(), edit)
    assert float(good["edit"]) < 1e-4 and float(good["other"]) < 1e-4
    bad = triplet_losses(model, ref, ref.clone(), ref.clone())
    assert float(bad["edit"].detach()) == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(ValueError):
        triplet_losses(model, ref[:1], ref[:1], edit[:1])


def test_gradients_reach_the_backbone_the_hash_layer_and_the_tamper_head(model):
    model.train()
    x = torch.randn(6, 3, 64, 64, generator=torch.Generator().manual_seed(1))
    triplet_losses(model, *model.hashes(x).split(2))["total"].backward()
    first = next(model.backbone.parameters())
    for grad in (first.grad, model.hash_layer.weight.grad, model.tamper[0].weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    model.zero_grad()
    model.eval()


def test_triplets_use_one_benign_copy_and_one_semantic_edit_per_photo():
    rows = []
    for r in "ab":
        rows += [{"ref_id": r, "ref_path": f"{r}.png", "kind": "benign", "label": "benign", "op": "jpeg50",
                  "query_path": f"{r}.png"},
                 {"ref_id": r, "ref_path": f"{r}.png", "kind": "edit", "label": "semantic_edit", "op": "none",
                  "query_path": f"{r}_edit.png"},
                 {"ref_id": r, "ref_path": f"{r}.png", "kind": "edit", "label": "ambiguous", "op": "none",
                  "query_path": f"{r}_unclear.png"},
                 {"ref_id": r, "ref_path": f"{r}.png", "kind": "harmless", "label": "harmless_regen",
                  "op": "none", "query_path": f"{r}_vae.png"}]
    out = pick_triplets(pd.DataFrame(rows), ["a", "b"], np.random.default_rng(0))
    assert sorted(t["edit_path"] for t in out) == ["a_edit.png", "b_edit.png"]
    assert {t["benign_op"] for t in out} == {"jpeg50"}
