import numpy as np
import pandas as pd
import pytest
from PIL import Image

from is_mlph_v3.store import Store
from is_mlph_v4.colour import cell_stats, relative_mean
from is_mlph_v4.guard import guard_v4, require_frozen_v4
from is_mlph_v4.store import ColourStore
from scripts_v4 import compare_features, make_zips


def test_cell_stats_of_a_uniform_image():
    stats = cell_stats(Image.new("RGB", (64, 64), (255, 0, 51)), grid=4)
    assert stats.shape == (4, 4, 6) and stats.dtype == np.float16
    assert np.allclose(stats[..., :3], [1.0, 0.0, 0.2], atol=1e-3) and np.allclose(stats[..., 3:], 0, atol=1e-5)


def test_cell_stats_needs_equal_square_cells():
    with pytest.raises(ValueError):
        cell_stats(Image.new("RGB", (64, 48)), grid=4)


def test_relative_mean_ignores_a_uniform_brightness_shift():
    rng = np.random.default_rng(0)
    arr = rng.integers(20, 200, (64, 64, 3)).astype(np.uint8)
    a = relative_mean(cell_stats(Image.fromarray(arr), 8))
    b = relative_mean(cell_stats(Image.fromarray(arr + 30), 8))
    assert np.abs(a - b).max() < 2e-3


def test_a_small_pixel_change_moves_no_cell_mean_more_than_its_size():
    rng = np.random.default_rng(1)
    arr = rng.integers(10, 245, (64, 64, 3)).astype(np.int16)
    attacked = np.clip(arr + rng.integers(-2, 3, arr.shape), 0, 255).astype(np.uint8)
    a = cell_stats(Image.fromarray(arr.astype(np.uint8)), 8)[..., :3].astype(np.float32)
    b = cell_stats(Image.fromarray(attacked), 8)[..., :3].astype(np.float32)
    assert np.abs(a - b).max() <= 2 / 255 + 1e-3      # float16 storage adds at most about 5e-4


def _add(store, ids, colour=True):
    feats = np.arange(len(ids) * 5 * 4, dtype=np.int64).reshape(len(ids), 5, 4).astype(np.int8)
    grids = np.zeros((len(ids), 2, 2), np.uint8)
    col = np.full((len(ids), 2, 2, 6), 0.5, np.float16) if colour else None
    store.add(ids, feats, grids, [], col)
    return feats


def test_colour_store_round_trip_and_v3_can_read_it(tmp_path):
    store = ColourStore(tmp_path)
    feats = _add(store, ["a", "b"])
    again = ColourStore(tmp_path)
    assert np.array_equal(again.get("b"), feats[1]) and again.colour("a").shape == (2, 2, 6)
    assert np.array_equal(Store(tmp_path).get("a"), feats[0])
    with pytest.raises(ValueError):
        _add(store, ["c"], colour=False)


def test_compare_finds_identical_stores_identical(tmp_path):
    a, b = ColourStore(tmp_path / "a"), ColourStore(tmp_path / "b")
    _add(a, ["x", "y"])
    _add(b, ["x", "y"])
    df = compare_features.compare(a, b)
    assert len(df) == 2 and (df["same_int8"] == 1).all() and (df["cls_cosine"] > 0.9999).all()


def test_v4_guard_allows_training_and_blocks_tests_before_the_freeze(tmp_path):
    guard_v4(["train", "val"], root=tmp_path)
    with pytest.raises(SystemExit, match="FROZEN_v4"):
        guard_v4(["train", "fresh_test"], root=tmp_path)
    with pytest.raises(SystemExit):
        require_frozen_v4(tmp_path)


def test_zips_refuse_disc21_and_missing_files():
    with pytest.raises(SystemExit, match="forbidden"):
        make_zips.check_paths(["data/disc21/images/a.jpg"])
    with pytest.raises(SystemExit, match="missing"):
        make_zips.check_paths(["data/v3/no_such_file.png"])


def test_files_of_collects_every_path_column_once():
    df = pd.DataFrame({"ref_path": ["a", "a"], "query_path": ["b", ""], "mask_path": ["", "c"],
                       "donor_path": ["", ""], "donor_mask": ["d", ""]})
    assert make_zips.files_of(df) == {"a", "b", "c", "d"}


def test_base_recipes_repeat_v3_images_and_refuse_unknown_settings(tmp_path):
    from is_mlph_v3.recipes import Job
    from is_mlph_v4.recipes import BASE_OPS, V4Maker
    rng = np.random.default_rng(3)
    Image.fromarray(rng.integers(0, 255, (300, 400, 3)).astype(np.uint8)).save(tmp_path / "p.png")
    maker = V4Maker(str(tmp_path / "p.png"))
    for base, v3 in (("base:jpeg50", "v2:jpeg50"), ("base:crop25", "hard:crop25"), ("base:crop10", "v2:crop10")):
        a, b = maker.make(Job("a", base)).image, maker.make(Job("b", v3)).image
        assert np.array_equal(np.asarray(a), np.asarray(b))
    assert len(BASE_OPS) == 14
    with pytest.raises(ValueError):
        maker.make(Job("c", "base:jpeg33"))


def test_posthoc_guard_needs_v3_tests_a_posthoc_store_and_never_the_fresh_test(tmp_path):
    from is_mlph_v4.guard import guard_posthoc_v3, refuse_posthoc
    with pytest.raises(SystemExit, match="fresh test"):
        guard_posthoc_v3({"fresh_test"}, "posthoc_v3_x", root=tmp_path)
    with pytest.raises(SystemExit, match="only v3's test images"):
        guard_posthoc_v3({"new_test", "train"}, "posthoc_v3_x", root=tmp_path)
    with pytest.raises(SystemExit, match="posthoc_v3_"):
        guard_posthoc_v3({"new_test"}, "train_448_gpu", root=tmp_path)
    with pytest.raises(SystemExit):
        refuse_posthoc(tmp_path / "posthoc_v3_r4")
    refuse_posthoc(tmp_path / "train_448_gpu")


def test_pointing_hit_near_and_an_empty_map():
    from scripts_v4.posthoc_v3_tables import pointing
    share = np.zeros((3, 4, 4), np.float32)
    share[:, 1, 1] = 0.2                     # the edit touches only cell (1, 1)
    prob = np.zeros((3, 4, 4), np.float32)
    prob[0, 1, 1] = 0.9                      # points at the edit
    prob[1, 2, 2] = 0.9                      # one cell away (diagonal)
    hit, near = pointing(prob, share)        # image 2: empty map, points nowhere
    assert hit.tolist() == [True, False, False] and near.tolist() == [True, True, False]
    prob[1] = 0
    prob[1, 3, 3] = 0.9                      # two cells away
    assert pointing(prob, share)[1].tolist() == [True, False, False]


def test_pgd_stays_in_the_limit_on_8bit_values_and_is_never_worse_than_the_start():
    import torch
    from scripts_v4.attack_pixels import pgd, to_8bit
    x0 = to_8bit(torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(0)))
    target = to_8bit(torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(1)))

    def objective(x):
        return ((x - target) ** 2).flatten(1).sum(1)

    adv = pgd(x0, objective, 2, 20, 3, torch.Generator().manual_seed(2), False)
    assert float((adv - x0).abs().max()) * 255 <= 2 + 1e-4
    assert torch.allclose(adv, to_8bit(adv))
    assert float(objective(adv)) < float(objective(x0))
    flat = pgd(x0, lambda x: torch.zeros(len(x)) + 1.0 + 0 * x.sum((1, 2, 3)), 2, 5, 2,
               torch.Generator().manual_seed(3), False)
    assert torch.equal(flat, x0)                  # nothing better than the start: the start is kept


def test_a4_soft_mask_reproduces_splice():
    from is_mlph.data.vae_regen import splice
    from scripts_v4.attack_guided import soft_mask, to_tensor
    rng = np.random.default_rng(5)
    a = Image.fromarray(rng.integers(0, 255, (40, 60, 3)).astype(np.uint8))
    b = Image.fromarray(rng.integers(0, 255, (40, 60, 3)).astype(np.uint8))
    mask = np.zeros((20, 30), bool)
    mask[5:12, 8:20] = True
    want = np.asarray(splice(a, b, mask), np.float32) / 255
    soft = soft_mask(mask, a.size, "cpu")
    got = (soft * to_tensor(b, "cpu") + (1 - soft) * to_tensor(a, "cpu"))[0].permute(1, 2, 0).numpy()
    assert np.abs(got - want).max() <= 1.5 / 255          # PIL rounds the blend to 8 bits


def _toy_pairs(grid=4, n_ref=3):
    import numpy as np
    import pandas as pd
    from is_mlph_v3.training import Pairs

    class Toy:
        missing = set()

        def __init__(self):
            self.rng = np.random.default_rng(0)
            self.data = {}

        def __contains__(self, item):
            return True

        def get(self, item):
            if item not in self.data:
                self.data[item] = self.rng.integers(-60, 60, (1 + 16 * 16, 384)).astype(np.int8)
            return self.data[item]

        def grid(self, item):
            m = np.zeros((16, 16), np.float32)
            m[:2, :2] = 1.0 if item.endswith("e0") else 0.0
            m[:8, :8] = m[:8, :8] if item.endswith("e0") else 1.0
            return m

    rows = []
    for r in range(n_ref):
        rows.append({"image_id": f"r{r}", "ref_id": f"r{r}", "label": "ref", "recipe": "ref"})
        for k in range(3):
            rows.append({"image_id": f"r{r}b{k}", "ref_id": f"r{r}", "label": "benign", "recipe": "v2:jpeg50"})
        for k in range(2):
            rows.append({"image_id": f"r{r}e{k}", "ref_id": f"r{r}", "label": "semantic_edit", "recipe": "x"})
    return Pairs(pd.DataFrame(rows), Toy(), grid)


def test_v4_loss_with_no_change_equals_v3_loss_and_changes_alter_it():
    import numpy as np
    import torch
    from is_mlph_v3.training import TrainConfig, build, total_loss
    from is_mlph_v4.changes import make_loss

    pairs = _toy_pairs()
    model = {"grid": 4, "global_bits": 32, "cell_bits": 4, "hidden": 32, "head_channels": 16}
    rows = np.arange(len(pairs))
    cfg = TrainConfig()
    torch.manual_seed(0)
    net, head = build(model)
    a = total_loss(net, head, pairs, rows, cfg)
    b = make_loss({})(net, head, pairs, rows, cfg)
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    c = make_loss({"M6_small_edit_iou_loss": {"small_area": 0.03, "small_weight": 3.0}})(net, head, pairs, rows, cfg)
    assert not torch.allclose(a["loc"], c["loc"])
    d = make_loss({"M4_distil_hash": {"weight": 1.0}})(net, head, pairs, rows, cfg)
    assert "distil" in d and torch.allclose(d["total"], a["total"] + d["distil"], atol=1e-5)


def test_m2_moves_keep_codes_at_share_zero_and_search_never_raises_the_score():
    import torch
    from is_mlph_v3.training import build, predict
    from is_mlph_v4.changes import crop_moves, move_codes, predict_search

    codes = torch.where(torch.randn(2, 8, 8, 5) >= 0, 1.0, -1.0)
    assert torch.equal(move_codes(codes, 0.0, 0.0, 0.0), codes)
    assert len(crop_moves([0.025, 0.05, 0.1])) == 27
    shifted = move_codes(codes, 0.125, 0.125, 0.125)      # keeps 7/8: query cell 0 sits in reference cell 1
    assert shifted.abs().eq(1).all()
    pairs = _toy_pairs()
    torch.manual_seed(0)
    net, head = build({"grid": 4, "global_bits": 32, "cell_bits": 4, "hidden": 32, "head_channels": 16})
    plain, searched = predict(net, head, pairs), predict_search(net, head, pairs, [0.05, 0.1])
    assert (searched["head_score"] <= plain["head_score"] + 1e-6).all()
    assert (searched["hash_score"] == plain["hash_score"]).all()
