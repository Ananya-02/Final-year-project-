"""Every ablation config must load, change something, and build a model of the stated size."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.training import build_models  # noqa: E402
from is_mlph.utils.config import load_config  # noqa: E402

FILES = sorted([*(ROOT / "configs").glob("ablate_*.yaml"), *(ROOT / "configs").glob("bits_*.yaml")])


def test_all_planned_configs_exist():
    assert len(FILES) == 11


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_config_changes_the_default_and_builds(path):
    cfg = load_config(path)
    assert cfg != load_config()
    net, _ = build_models(cfg)
    if path.stem.startswith("bits_"):
        assert net.cfg.total_bits == int(path.stem.split("_")[1])


def test_default_is_the_640_bit_model():
    assert build_models(load_config())[0].cfg.total_bits == 640
