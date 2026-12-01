import pytest
import torch

from is_mlph_v3.model import HashNet, Head, ModelConfig, align, edit_score, hash_distance, pack_bits


def small(**kw):
    return ModelConfig(**{**dict(dim=24, hidden=32, head_channels=16, global_bits=32, cell_bits=4), **kw})


def features(n=3, cfg=None, seed=0):
    cfg = cfg or small()
    return torch.randn(n, 1 + cfg.feature_grid ** 2, cfg.dim, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("cfg, bits", [(ModelConfig(grid=8, cell_bits=8), 640), (ModelConfig(cell_bits=2), 640),
                                       (ModelConfig(cell_bits=4), 1152),
                                       (ModelConfig(global_bits=256, cell_bits=7), 2048)])
def test_hash_sizes(cfg, bits):
    assert cfg.total_bits == bits


def test_stored_bytes_match_the_stated_size():
    cfg = small(global_bits=32, cell_bits=4)
    out = HashNet(cfg)(features(1, cfg))
    size = len(pack_bits(out["global_code"])) + len(pack_bits(out["cell_code"]))
    assert size * 8 == cfg.total_bits


@pytest.mark.parametrize("mixer", ["none", "conv", "attention"])
@pytest.mark.parametrize("grid", [8, 16])
@pytest.mark.parametrize("rich", [True, False])
def test_shapes_and_gradients(mixer, grid, rich):
    cfg = small(mixer=mixer, grid=grid, rich_head=rich)
    net, head = HashNet(cfg), Head(cfg)
    q, r = net(features(2, cfg, 1)), net(features(2, cfg, 2))
    assert set(q["cell_code"].detach().unique().tolist()) <= {-1.0, 1.0}
    out = head(q, r)
    assert out["logits"].shape == (2, 3) and out["loc"].shape == (2, grid, grid)
    (out["logits"].sum() + out["loc"].sum() + out["distance"].sum()).backward()
    assert net.cell_hash.weight.grad.abs().sum() > 0 and net.global_hash.weight.grad.abs().sum() > 0


def test_one_image_hashes_the_same_in_any_batch():
    cfg = small(mixer="attention")
    net = HashNet(cfg).eval()
    x = features(4, cfg)
    assert torch.allclose(net(x)["cell_pre"][2:3], net(x[2:3])["cell_pre"], atol=1e-5)


def test_head_sees_only_the_codes():
    cfg = small()
    net, head = HashNet(cfg), Head(cfg).eval()
    q, r = net(features(1, cfg, 1)), net(features(1, cfg, 2))
    codes = [{k: v for k, v in o.items() if k.endswith("code")} for o in (q, r)]
    assert torch.equal(head(q, r)["logits"], head(*codes)["logits"])


def test_align_finds_a_shifted_cell_and_uses_only_cells_inside_the_grid():
    g = torch.Generator().manual_seed(3)
    ref = torch.where(torch.rand(1, 8, 8, 32, generator=g) > 0.5, 1.0, -1.0)
    query = ref.roll(1, 2)                 # each cell moves one step to the right
    same, smallest, closest = align(query, ref)
    assert smallest[:, :, 1:].max() == 0 and same[:, :, 1:].mean() > 0.3
    assert torch.equal(closest[:, :, 1:], query[:, :, 1:])
    assert smallest.max() <= 1             # outside cells have distance 2, so one was never chosen


def test_identical_hashes_have_distance_zero():
    cfg = small()
    out = HashNet(cfg)(features(2, cfg))
    same, smallest, closest = align(out["cell_code"], out["cell_code"])
    assert smallest.abs().max() == 0
    assert hash_distance(smallest, torch.zeros(2), cfg).abs().max() == 0


def test_one_changed_cell_moves_the_new_score_more_than_the_v2_rule():
    new, old = ModelConfig(), ModelConfig(top_fraction=0.1, global_weight=0.5)
    cells = torch.zeros(1, 16, 16)
    cells[0, 5, 5] = 1.0
    assert hash_distance(cells, torch.zeros(1), new) > 4 * hash_distance(cells, torch.zeros(1), old)


def test_edit_score_rises_with_the_edit_logit():
    low, high = torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[0.0, 0.0, 5.0]])
    assert edit_score(high) > edit_score(low)


def test_unusable_settings_are_errors():
    with pytest.raises(ValueError):
        HashNet(small(grid=12))
    with pytest.raises(ValueError):
        HashNet(small(mixer="other"))
