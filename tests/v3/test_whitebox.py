import pandas as pd
import pytest
import torch

from is_mlph.utils.config import ROOT
from scripts_v3 import whitebox as wb


def test_only_edits_caught_before_the_attack_can_be_newly_missed():
    rows = [{"model": "m", "target": "hash", "eps": 8, "before": b, "after": a, "cut": 0.5,
             "objective_before": 1.0, "objective_after": 0.5}
            for b, a in ((0.9, 0.1), (0.9, 0.8), (0.2, 0.1), (0.5, 0.4))]   # equal to the cut-off = not caught
    t = wb.summarise(pd.DataFrame(rows)).iloc[0]
    assert (t["caught_before"], t["caught_after"], t["newly_missed"]) == (2, 1, 1)
    assert t["attack_success"] == 0.5


def test_test_images_cannot_be_attacked_before_the_design_is_frozen(monkeypatch, tmp_path):
    from scripts_v3 import score_others

    monkeypatch.setattr(score_others, "FROZEN", tmp_path / "missing.md")
    with pytest.raises(SystemExit):
        wb.choose("new", 3)


def test_v2_attack_uses_both_targets_and_changes_the_objective():
    if not (ROOT / "outputs" / "checkpoints" / "main" / "best.pt").is_file():
        pytest.skip("the v2 model is not here")
    model = wb.V2()
    gen = torch.Generator().manual_seed(0)
    ref, query = (torch.randint(0, 256, (1, 3, 224, 224), generator=gen) / 255 for _ in range(2))
    fixed = model.reference(ref)
    for target in wb.TARGETS:
        x = query.clone().requires_grad_(True)
        grad, = torch.autograd.grad(model.objective(fixed, target)(x), x)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    assert set(model.exact(ref, query)) == set(wb.TARGETS)
