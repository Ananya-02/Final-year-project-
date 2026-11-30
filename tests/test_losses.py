"""Loss terms checked against hand-computed values. No real data."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.losses import (LossConfig, balance_loss, hard_loss, localization_loss,  # noqa: E402
                            order_loss, pick_hardest, pull_loss, soft_distance)

t = torch.tensor
CFG = LossConfig()


def outputs(seed, n=3):
    gen = torch.Generator().manual_seed(seed)
    return {"global_pre": torch.randn(n, 128, generator=gen), "cell_pre": torch.randn(n, 8, 8, 8, generator=gen)}


def test_order_loss_is_zero_when_every_gap_is_large_enough():
    # gaps: 0.2 >= margin_a 0.1, and 0.6 >= m0 + m1 * 1.0 = 0.5
    assert order_loss(t([0.1]), t([0.3]), t([0.9]), t([1.0]), CFG) == 0


def test_order_loss_matches_hand_values():
    # first: 0.2 + 0.1 - 0.25 = 0.05; second: 0.25 + (0.1 + 0.4 * 0.5) - 0.4 = 0.15
    loss = order_loss(t([0.2]), t([0.25]), t([0.4]), t([0.5]), CFG)
    assert float(loss) == pytest.approx(0.20, abs=1e-6)


def test_margin_grows_with_the_semantic_change_unless_it_is_fixed():
    args = (t([0.0]), t([0.2]), t([0.4]))
    small, large = (order_loss(*args, t([d]), CFG) for d in (0.0, 1.0))
    assert float(small) == 0 and float(large) == pytest.approx(0.3, abs=1e-6)
    fixed = LossConfig(scaled_margin=False)
    assert order_loss(*args, t([0.0]), fixed) == order_loss(*args, t([1.0]), fixed)


def test_missing_classes_give_a_finite_zero_loss_with_gradients():
    d = t([0.2, 0.3], requires_grad=True)
    empty = d[:0]
    loss = order_loss(d, empty, empty, t([]), CFG) + pull_loss(empty) + hard_loss(empty, empty, t([]), CFG)
    assert float(loss) == 0
    loss.backward()


def test_pick_hardest_takes_the_closest_edit_that_changes_the_meaning():
    dist = t([0.05, 0.30, 0.20, 0.10, 0.02])
    delta = t([0.10, 0.90, 0.80, 0.70, 0.20])
    ref = t([0, 0, 0, 1, 2])
    # ref 0: edit 0 is closest but below tau, so edit 2 wins; ref 1: edit 3; ref 2: nothing qualifies
    assert pick_hardest(dist, delta, ref, tau=0.5).tolist() == [2, 3]


def test_pick_hardest_includes_tau_and_handles_no_picks():
    assert pick_hardest(t([0.1]), t([0.5]), t([0]), tau=0.5).tolist() == [0]
    assert pick_hardest(t([0.1]), t([0.4]), t([0]), tau=0.5).tolist() == []


def test_hard_loss_matches_the_hand_value():
    # 0.1 + 0.1 + (0.1 + 0.4 * 0.5) - 0.2 = 0.3
    assert float(hard_loss(t([0.2]), t([0.1]), t([0.5]), CFG)) == pytest.approx(0.3, abs=1e-6)


def test_soft_distance_is_zero_for_the_same_hash_and_stays_in_range():
    a, b = outputs(1), outputs(2)
    assert soft_distance(a, a, CFG).abs().max() < 1e-5
    d = soft_distance(a, b, CFG)
    assert d.shape == (3,) and 0 <= d.min() and d.max() <= 1


def test_a_one_cell_change_is_not_averaged_away():
    a = outputs(1, n=1)
    b = {k: v.clone() for k, v in a.items()}
    b["cell_pre"][0, 4, 4] *= -1
    top = soft_distance(b, a, LossConfig(global_weight=0.0))
    every_cell = soft_distance(b, a, LossConfig(global_weight=0.0, top_fraction=1.0))
    assert top > 5 * every_cell > 0


def test_localization_rewards_the_right_area_and_penalises_false_alarms():
    target = torch.zeros(1, 8, 8)
    target[0, 2:4, 2:4] = 1
    right, wrong = (target * 2 - 1) * 8, (target * -2 + 1) * 8
    assert localization_loss(right, target) < 0.05 < localization_loss(wrong, target)
    empty = torch.zeros(1, 8, 8)  # a benign pair
    assert localization_loss(torch.full((1, 8, 8), -8.0), empty) < 0.05
    assert localization_loss(torch.full((1, 8, 8), 8.0), empty) > 1


def test_balance_penalises_constant_and_repeated_bits():
    gen = torch.Generator().manual_seed(0)
    good = torch.randn(4096, 8, generator=gen)
    assert balance_loss(good) < 0.01
    assert balance_loss(torch.full((64, 8), 3.0)) > 0.9
    assert balance_loss(good[:, :1].expand(-1, 8)) > 0.9


def test_all_terms_send_finite_gradients_to_the_hash_values():
    a, b = outputs(1), outputs(2)
    for out in (a, b):
        for v in out.values():
            v.requires_grad_(True)
    d = soft_distance(a, b, CFG)
    loss = (pull_loss(d[:1]) + order_loss(d[:1], d[1:2], d[2:], t([0.8]), CFG)
            + hard_loss(d[2:], d[:1], t([0.8]), CFG)
            + balance_loss(a["global_pre"]) + balance_loss(a["cell_pre"].flatten(0, 2)))
    loss.backward()
    for out in (a, b):
        for v in out.values():
            assert torch.isfinite(v.grad).all() and v.grad.abs().sum() > 0
