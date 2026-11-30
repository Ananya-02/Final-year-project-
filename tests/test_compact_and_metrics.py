"""The compact shortcut must match the full calculation, and the metrics must match hand values."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.compact import load_compact  # noqa: E402
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.eval.metrics import (auc, fit_threshold, flag_rate, grouped_bootstrap,  # noqa: E402
                                  localization_scores)
from is_mlph.models.hashnet import HashNet, sign_ste  # noqa: E402


def tokens(n=5, seed=0):
    return torch.randn(n, 257, 384, generator=torch.Generator().manual_seed(seed))


def trained_like_net():
    net = HashNet().eval()
    with torch.no_grad():  # move the trained part of the normalisation away from its starting values
        net.norm_scale.copy_(1 + 0.5 * torch.randn(384, generator=torch.Generator().manual_seed(3)))
        net.norm_bias.copy_(0.5 * torch.randn(384, generator=torch.Generator().manual_seed(4)))
    return net


def test_compact_path_matches_normalising_every_token_first():
    """Rebuilds the original calculation: full LayerNorm on every token, then averaging."""
    net, x = trained_like_net(), tokens()
    ids = cluster_patches(x[:, 1:])
    with torch.no_grad():
        full = F.layer_norm(x, (384,)) * net.norm_scale + net.norm_bias
        patches = full[:, 1:]
        g = F.gelu(net.global_proj(full[:, 0]))
        wide = g[:, None, None, :].expand(-1, 8, 8, -1)
        obj = F.gelu(net.object_proj(net.to_grid(net.object_vectors(patches, ids))))
        local = F.gelu(net.local_proj(net.to_grid(patches)))
        gate = torch.sigmoid(net.gate(torch.cat([wide, obj, local], -1)))
        fused = gate * local + (1 - gate) * net.context(torch.cat([wide, obj], -1))
        out = net(x, ids)
    assert torch.allclose(out["global_pre"], net.global_hash(g), atol=1e-4)
    assert torch.allclose(out["cell_pre"], net.cell_hash(fused), atol=1e-4)
    assert torch.equal(out["global_code"], sign_ste(out["global_pre"]))


def test_loader_keeps_the_order_and_almost_all_bits_after_fp16(tmp_path):
    net, x = trained_like_net(), tokens()
    names = [f"img{i}" for i in range(5)]
    cache = FeatureCache(tmp_path)
    cache.add(names, x.numpy().astype(np.float16))
    order = names[::-1]
    data = load_compact(order, cache, net, k=6, batch=2)
    assert data.shape == (5, 129, 384) and data.dtype == np.float16

    stored = torch.from_numpy(np.stack([cache.get(i) for i in order])).float()
    with torch.no_grad():
        a = net.forward_compact(torch.from_numpy(data))
        b = net(stored, cluster_patches(stored[:, 1:]))
    for key in ("global_code", "cell_code"):
        assert (a[key] == b[key]).float().mean() > 0.99  # rounding can flip a value very close to 0


def test_loader_never_skips_a_missing_id(tmp_path):
    with pytest.raises(KeyError, match="not in the feature cache"):
        load_compact(["nope"], FeatureCache(tmp_path), HashNet(), k=6)


def test_threshold_keeps_the_false_positive_rate_at_1_percent():
    benign = np.arange(1000) / 1000
    threshold = fit_threshold(benign)
    assert flag_rate(benign, threshold) == pytest.approx(0.01)
    assert flag_rate([threshold, threshold + 0.001], threshold) == 0.5


def test_threshold_is_safe_with_many_equal_distances():
    benign = np.r_[np.zeros(900), np.full(100, 2.0)]
    assert flag_rate(benign, fit_threshold(benign)) == 0
    assert flag_rate([3.0, 2.0], fit_threshold(benign)) == 0.5


def test_auc_direction_and_bad_scores():
    assert auc([0, 1], [2, 3]) == 1.0 and auc([2, 3], [0, 1]) == 0.0
    with pytest.raises(ValueError):
        fit_threshold([0.1, np.nan])


def test_bootstrap_resamples_whole_photos():
    values = np.array([0.0] * 50 + [1.0] * 50)
    same_photo = grouped_bootstrap([0] * 50 + [1] * 50, lambda i: values[i].mean(), n=300)
    separate = grouped_bootstrap(np.arange(100), lambda i: values[i].mean(), n=300)
    assert same_photo[2] == separate[2] == 300
    assert same_photo[1] - same_photo[0] > 3 * (separate[1] - separate[0])


def test_localization_hand_values():
    target = np.zeros((1, 8, 8), dtype=bool)
    target[0, 0, :2] = True
    predicted = np.zeros_like(target)
    predicted[0, 0, 1:3] = True  # 1 shared cell, 3 in the union
    out = localization_scores(predicted, target)
    assert out["iou"] == pytest.approx(1 / 3) and out["f1"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="edited cell"):
        localization_scores(predicted, np.zeros_like(target))
