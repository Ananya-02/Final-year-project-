"""Project root and YAML config loading."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "configs" / "default.yaml"


def merge(base: dict, changes: dict, where: str = "") -> dict:
    """Recursive merge. A key that does not exist in base is an error, so typos cannot pass silently."""
    out = dict(base)
    for key, value in changes.items():
        if key not in base:
            raise KeyError(f"unknown config key: {where}{key}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"{where}{key} must be a mapping")
            out[key] = merge(base[key], value, f"{where}{key}.")
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> dict:
    """default.yaml, with the changes from another file (for example an ablation) on top."""
    with open(DEFAULT, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path is None or Path(path).resolve() == DEFAULT:
        return cfg
    with open(path, encoding="utf-8") as f:
        return merge(cfg, yaml.safe_load(f) or {})
