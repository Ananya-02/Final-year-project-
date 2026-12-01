import numpy as np
import pandas as pd
import pytest
import torch

from is_mlph_v3 import training as tr
from is_mlph_v3.model import ModelConfig
from is_mlph_v3.store import Store, to_grid_bytes, to_int8

CFG = ModelConfig(dim=16, hidden=16, head_channels=16, global_bits=16, cell_bits=2)


@pytest.fixture()
def pairs(tmp_path):
    store, rng, rows, feats, grids = Store(tmp_path), np.random.default_rng(0), [], [], []
    for p in range(6):
        base = rng.normal(size=(257, 16))
        dataset = "ultraedit" if p == 5 else "pipe"
        for suffix, label, recipe in (("ref", "ref", "ref"), ("b1", "benign", "benign:jpeg:1"),
                                      ("b2", "benign", "hard:blur2"), ("h", "harmless_regen", "ai:taesd:full"),
                                      ("e", "semantic_edit", "file"), ("m", "semantic_edit", "made:1"),
                                      ("a", "ambiguous", "file")):
            x, share = base + rng.normal(size=base.shape) * 0.05, None
            if label == "semantic_edit":
                x[1:20] += 3
                if dataset != "ultraedit":
                    share = np.zeros((16, 16))
                    share[0] = 1
            rows.append({"image_id": f"{p}{suffix}", "ref_id": f"{p}ref", "source_id": f"s{p}", "label": label,
                         "dataset": dataset, "recipe": recipe})
            feats.append(to_int8(torch.tensor(x).float())[0])
            grids.append(to_grid_bytes(share, 16))
    items = pd.DataFrame(rows)
    store.add(items["image_id"].tolist(), np.stack(feats), np.stack(grids), [])
    return items, store, tr.Pairs(items, store, 16)


def test_ambiguous_edits_are_never_used(pairs):
    assert "ambiguous" not in set(pairs[2].frame["label"])


def test_area_is_only_known_where_a_mask_can_be_trusted(pairs):
    p = pairs[2]
    edit = p.label == tr.SEMANTIC
    ue = (p.frame["dataset"] == "ultraedit").to_numpy()
    assert p.known[~edit].all() and not p.known[edit & ue].any() and p.known[edit & ~ue].all()
    assert np.allclose(p.area[edit & ~ue], 1 / 16) and np.isnan(p.area[edit & ue]).all()


def test_pairs_need_every_feature(pairs):
    items, store, _ = pairs
    with pytest.raises(KeyError):
        tr.Pairs(pd.concat([items, items.head(1).assign(image_id="new")]), store, 16)


def test_batches_are_repeatable_and_hold_whole_photos(pairs):
    p, cfg = pairs[2], tr.TrainConfig(photos_per_batch=3, benign_per_photo=1)
    a = list(tr.epoch_batches(p, cfg, np.random.default_rng(1)))
    b = list(tr.epoch_batches(p, cfg, np.random.default_rng(1)))
    assert all((x == y).all() for x, y in zip(a, b)) and len(a) == 2
    assert (np.bincount(p.label[a[0]], minlength=3) == [3, 3, 6]).all()


def test_ablation_switches(pairs):
    items = pairs[0]
    assert "ultraedit" not in set(tr.keep_rows(items, drop_datasets=("ultraedit",))["dataset"])
    assert not tr.keep_rows(items, drop_recipes=("made",))["recipe"].str.startswith("made").any()


def test_loss_is_finite_and_trains_every_part(pairs):
    p = pairs[2]
    net, head = tr.build(CFG.to_dict())
    terms = tr.total_loss(net, head, p, np.arange(len(p)), tr.TrainConfig(feature_attack=0.1))
    assert all(torch.isfinite(v) for v in terms.values()) and "attack" in terms
    terms["total"].backward()
    unused = [n for m in (net, head) for n, w in m.named_parameters() if w.grad is None]
    assert not unused


def test_ranking_uses_only_the_hardest_non_edits():
    label = torch.tensor([0] * 10 + [2])
    easy = torch.full((11,), -20.0)
    easy[-1] = 5.0
    hard = easy.clone()
    hard[0] = 5.0
    assert tr.rank_loss(easy, label, 0.1) < 1e-6 < tr.rank_loss(hard, label, 0.1)


def test_unknown_areas_do_not_change_the_localization_loss():
    logits, target = torch.randn(2, 4, 4), torch.zeros(2, 4, 4)
    target[0, 0] = 1
    known = torch.tensor([True, False])
    other = logits.clone()
    other[1] += 9
    assert torch.equal(tr.loc_loss(logits, target, known), tr.loc_loss(other, target, known))
    assert tr.loc_loss(logits, target, torch.tensor([False, False])) == 0


def test_localization_loss_is_lower_for_a_correct_map():
    target = torch.zeros(1, 8, 8)
    target[0, :2] = 1
    known = torch.tensor([True])
    assert tr.loc_loss((target - 0.5) * 12, target, known) < tr.loc_loss((0.5 - target) * 12, target, known)


def test_distance_loss_compares_edits_only_with_their_own_photo():
    label, ref = torch.tensor([0, 2, 0, 2]), torch.tensor([0, 0, 1, 1])
    fine = tr.distance_loss(torch.tensor([0.0, 0.3, 0.0, 0.3]), label, ref, 0.25)
    bad = tr.distance_loss(torch.tensor([0.0, 0.1, 0.0, 0.3]), label, ref, 0.25)
    assert fine == 0 and bad > 0


def test_feature_attack_stays_within_its_limit_and_lowers_the_score(pairs):
    p = pairs[2]
    torch.manual_seed(0)
    net, head = tr.build(CFG.to_dict())
    feats, q_at, r_at = p.load(np.flatnonzero(p.label == tr.SEMANTIC))
    with torch.no_grad():
        ref = tr.pick(net(feats), r_at)
    x = tr.attack_features(net, head, feats[q_at], ref, 0.2)
    assert (x - feats[q_at]).abs().max() <= 0.2 + 1e-6

    def value(z):
        with torch.no_grad():
            q = net(z)
            return float(tr.edit_score(head(q, ref)["logits"]).mean() + 4 * tr.soft_distance(q, ref, CFG).mean())

    assert value(x) < value(feats[q_at])


def test_validation_report_has_each_dataset_and_leaves_out_made_up_edits(pairs):
    p = pairs[2]
    score = np.where(p.label == tr.SEMANTIC, 1.0, 0.0)
    score[p.frame["recipe"].str.startswith("made").to_numpy()] = -1.0
    pred = {"head_score": score, "hash_score": score, "loc_prob": p.target}
    rep = tr.validation_report(p, pred)
    assert rep["head_selection"] == rep["head_tpr_pipe"] == rep["head_tpr_ultraedit"] == 1.0
    assert rep["head_tpr_made_up"] == 0.0 and rep["iou"] == 1.0 and rep["head_fpr_blur2"] == 0.0


def test_predictions_do_not_depend_on_the_batch_size(pairs):
    net, head = tr.build(CFG.to_dict())
    a, b = (tr.predict(net, head, pairs[2], batch=n) for n in (3, 50))
    assert np.allclose(a["head_score"], b["head_score"], atol=1e-4)
    assert np.allclose(a["hash_score"], b["hash_score"], atol=1e-6)
