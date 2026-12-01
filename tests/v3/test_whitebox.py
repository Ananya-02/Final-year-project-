import pandas as pd
import pytest
import torch

from is_mlph.utils.config import ROOT
from scripts_v3 import whitebox as wb


def attack_rows(image, target, eps, hash_after, head_after, drop=1.0):
    return {"model": "m", "image_id": image, "source_id": image, "dataset": "d", "target": target, "eps": eps,
            "before_hash": 0.9, "before_head": 0.9, "after_hash": hash_after, "after_head": head_after,
            "cut_hash": 0.5, "cut_head": 0.5, "objective_before": 2.0, "objective_after": 2.0 - drop}


def test_only_edits_caught_before_the_attack_can_be_newly_missed():
    rows = [{"model": "m", "image_id": i, "source_id": i, "dataset": "d", "score": "hash", "eps": 8,
             "cut": 0.5, "before": b, "after": a}
            for i, (b, a) in enumerate(((0.9, 0.1), (0.9, 0.8), (0.2, 0.1), (0.5, 0.4)))]   # equal to cut = missed
    t = wb.summarise(pd.DataFrame(rows)).iloc[0]
    assert (t["caught_before"], t["caught_after"], t["newly_missed"]) == (2, 1, 1)
    assert t["attack_success"] == 0.5


def test_an_edit_is_missed_if_any_attack_within_the_limit_works():
    res = pd.DataFrame([attack_rows("a", "hash", 2, 0.4, 0.8), attack_rows("a", "both", 2, 0.7, 0.8),
                        attack_rows("a", "hash", 8, 0.9, 0.9), attack_rows("a", "both", 8, 0.9, 0.3)])
    w = wb.worst_case(res).set_index(["score", "eps"])["after"]
    assert w["hash", 2] == 0.4 and w["head", 2] == 0.8
    assert w["hash", 8] == 0.4          # the attack with the smaller limit still counts
    assert w["head", 8] == 0.3
    assert w["hash", 8] <= w["hash", 2]


def test_moved_shows_an_attack_that_does_not_lower_its_target():
    res = pd.DataFrame([attack_rows("a", "head", 8, 0.9, 0.9, 0.0), attack_rows("b", "head", 8, 0.9, 0.9, 0.5)])
    assert wb.moved(res).iloc[0]["lowered"] == 0.5


def test_an_edit_that_is_already_missed_stays_missed_and_is_not_counted_as_attacked():
    row = attack_rows("a", wb.NOT_ATTACKED, 8, 0.2, 0.2) | {"before_hash": 0.2, "before_head": 0.2,
                                                             "objective_before": float("nan"),
                                                             "objective_after": float("nan")}
    res = pd.DataFrame([row, attack_rows("b", "head", 8, 0.1, 0.1)])
    t = wb.summarise(wb.worst_case(res)).set_index("score").loc["head"]
    assert (t["edits"], t["caught_before"], t["newly_missed"], t["share_caught_before"]) == (2, 1, 1, 0.5)
    assert wb.moved(res)["edits"].sum() == 1


def test_smooth_codes_have_useful_gradients_even_for_very_large_values():
    pre = torch.tensor([[300.0, -200.0, 100.0]], requires_grad=True)
    cell = torch.full((1, 2, 2, 3), -500.0, requires_grad=True)
    out = wb.smooth_codes({"global_pre": pre, "cell_pre": cell})
    assert torch.equal(out["global_code"].sign(), pre.detach().sign())
    grad, = torch.autograd.grad(out["global_code"].sum(), pre)
    assert (grad.abs() > 1e-5).all()
    assert (torch.autograd.grad(torch.tanh(pre).sum(), pre)[0] == 0).all()     # the plain tanh has none


def test_unknown_attack_is_refused():
    with pytest.raises(ValueError):
        wb.combine(lambda x: (lambda: x, lambda codes: x), "other")(torch.ones(1))


def test_test_images_cannot_be_attacked_before_the_design_is_frozen(monkeypatch):
    def refuse():
        raise SystemExit("not frozen")

    monkeypatch.setattr(wb, "require_frozen", refuse)
    with pytest.raises(SystemExit, match="not frozen"):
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
    assert set(model.exact(ref, query)) == set(wb.SCORES)


def test_final_attacks_use_the_frozen_thresholds_and_models(monkeypatch):
    from scripts_v3 import predict

    frozen = {"cuts": {"all_benign": {"v2_hash": 0.1, "v2_head": 0.2, "r__hash": 0.3, "r__head": 0.4}}}
    checked = []
    monkeypatch.setattr(wb, "require_frozen", lambda: frozen)
    monkeypatch.setattr(predict, "check_models", lambda runs, f: checked.append((runs, f)))
    assert wb.final_cuts(["r"]) == {"v2": {"hash": 0.1, "head": 0.2}, "r": {"hash": 0.3, "head": 0.4}}
    assert checked == [(["r"], frozen)]


def test_validation_thresholds_have_the_layout_the_attack_needs():
    from scripts_v3.val_cuts import cuts_for

    frame = pd.DataFrame({"split": "val", "label": "benign",
                          **{c: range(200) for c in ("v2_hash", "v2_head", "r__hash", "r__head")}})
    cuts = cuts_for(frame, ["r"])
    assert set(cuts) == {"v2", "r"} and cuts["r"] == {"hash": 197.0, "head": 197.0}
    with pytest.raises(ValueError):
        cuts_for(frame.assign(split="new_test"), ["r"])
