"""Model checks on random numbers. These test the code, not accuracy."""
from pathlib import Path
import inspect
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.models.hashnet import (DecisionHead, HashConfig, HashNet, cosine_map,  # noqa: E402
                                    global_hamming, hamming_map, sign_ste)


def codes(*shape, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, shape, generator=gen).float() * 2 - 1


def batch(n=4, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(n, 257, 384, generator=gen), torch.randint(-1, 6, (n, 256), generator=gen)


def test_default_hash_is_640_bits_and_binary():
    net = HashNet()
    out = net(*batch())
    bits = out["global_code"][0].numel() + out["cell_code"][0].numel()
    assert bits == net.cfg.total_bits == 640
    for key in ("global_code", "cell_code"):
        assert set(out[key].detach().unique().tolist()) <= {-1.0, 1.0}


def test_hash_is_deterministic():
    net = HashNet().eval()
    tokens, ids = batch()
    assert torch.equal(net(tokens, ids)["cell_code"], net(tokens, ids)["cell_code"])


def test_sign_ste_values_and_gradient():
    x = torch.tensor([-2.0, 0.0, 0.5], requires_grad=True)
    y = sign_ste(x)
    assert y.tolist() == [-1.0, 1.0, 1.0]
    y.sum().backward()
    assert torch.allclose(x.grad, 1 - torch.tanh(x.detach()) ** 2)


def test_hamming_map_matches_brute_force():
    q, r = codes(2, 8, 8, 8, seed=1), codes(2, 8, 8, 8, seed=2)
    fast = hamming_map(q, r)
    for b in range(2):
        for y in range(8):
            for x in range(8):
                best = min(float((q[b, y, x] != r[b, i, j]).float().mean())
                           for i in range(max(0, y - 1), min(8, y + 2))
                           for j in range(max(0, x - 1), min(8, x + 2)))
                assert abs(float(fast[b, y, x]) - best) < 1e-6


def test_one_cell_shift_is_tolerated_but_two_are_not():
    ref = codes(1, 8, 8, 32, seed=3)
    assert hamming_map(ref, ref).max() == 0
    one = torch.roll(ref, 1, dims=2)
    assert hamming_map(one, ref)[:, :, 1:].max() == 0   # column 0 wrapped round, so it is left out
    two = torch.roll(ref, 2, dims=2)
    assert hamming_map(two, ref)[:, :, 2:].min() > 0


def test_cosine_map_is_zero_for_identical_cells_and_in_range():
    a, b = torch.randn(2, 8, 8, 8), torch.randn(2, 8, 8, 8)
    assert cosine_map(a, a).abs().max() < 1e-5
    assert 0 <= cosine_map(a, b).min() and cosine_map(a, b).max() <= 1


def test_global_hamming_is_a_fraction_of_bits():
    a = torch.ones(1, 128)
    b = a.clone()
    b[0, :32] = -1
    assert float(global_hamming(a, b)) == 0.25


def test_object_vectors_average_each_object_and_skip_unassigned():
    net = HashNet(HashConfig(dim=2))
    patches = torch.tensor([[[1.0, 1.0], [3.0, 3.0], [9.0, 9.0], [5.0, 5.0]]])
    out = net.object_vectors(patches, torch.tensor([[0, 0, -1, 1]]))
    assert out[0].tolist() == [[2.0, 2.0], [2.0, 2.0], [0.0, 0.0], [5.0, 5.0]]


@pytest.mark.parametrize("kwargs", [{}, {"use_object": False}, {"use_local": False}, {"gated": False},
                                    {"use_object": False, "gated": False}, {"cell_bits": 16}])
def test_every_parameter_gets_a_gradient_in_every_variant(kwargs):
    cfg = HashConfig(**kwargs)
    net = HashNet(cfg)
    tokens, ids = batch()
    out = net(tokens, ids if cfg.use_object else None)
    weights = torch.randn(out["cell_code"].shape)
    (out["global_code"].pow(2).sum() * 0 + (out["global_code"] * torch.randn(4, 128)).sum()
     + (out["cell_code"] * weights).sum()).backward()
    unused = [n for n, p in net.named_parameters() if p.grad is None]
    if not cfg.gated:  # the concatenation variant does not use the context layer
        unused = [n for n in unused if not n.startswith("context")]
    assert unused == []


def test_decision_head_takes_only_the_two_hashes():
    names = list(inspect.signature(DecisionHead.forward).parameters)
    assert names == ["self", "query_global", "query_cells", "ref_global", "ref_cells"]
    out = DecisionHead()(codes(3, 128), codes(3, 8, 8, 8), codes(3, 128, seed=1), codes(3, 8, 8, 8, seed=1))
    assert out["logits"].shape == (3, 3) and out["loc_logits"].shape == (3, 8, 8)


def test_one_training_step_reaches_both_hash_branches():
    net, head = HashNet(), DecisionHead()
    q, r = net(*batch(seed=1)), net(*batch(seed=2))
    out = head(q["global_code"], q["cell_code"], r["global_code"], r["cell_code"])
    loss = (F.cross_entropy(out["logits"], torch.tensor([0, 1, 2, 1]))
            + F.binary_cross_entropy_with_logits(out["loc_logits"], torch.zeros(4, 8, 8)))
    loss.backward()
    for layer in (net.global_hash, net.cell_hash, net.object_proj, net.local_proj, net.gate):
        assert layer.weight.grad.abs().sum() > 0
    total = sum(p.numel() for m in (net, head) for p in m.parameters())
    print(f"\ntrainable parameters: {total} (hash network {sum(p.numel() for p in net.parameters())}, "
          f"decision head {sum(p.numel() for p in head.parameters())})")
