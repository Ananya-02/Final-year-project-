"""Train a combination of adopted changes (rule 5 of docs_v3/PLAN.md) with train.py's own code.

python scripts_v3/train_combined.py --run g16_640+no_rank [--seed 11]

The combinations are listed in configs_v3/combined.yaml, written after screening:
    g16_640+no_rank: {size: g16_640, changes: [no_rank]}
The settings are the base, then the size run, then each change from configs_v3/experiments.yaml. Lists (for
example the recipes left out) are joined. Two changes that set one value differently are refused.
train.py, the experiment list and the screening are not changed. The checkpoint folder is <run>_s<seed>.
"""
from pathlib import Path
import copy
import json
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.model import ModelConfig  # noqa: E402
from is_mlph_v3.training import TrainConfig  # noqa: E402
from scripts_v3 import train  # noqa: E402


def join(a: dict, b: dict, where: str = "") -> dict:
    """Like train.merge, but lists are joined and a different value for the same key is an error."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = join(out[k], v, f"{where}{k}.")
        elif isinstance(v, (list, tuple)) and isinstance(out.get(k), (list, tuple)):
            out[k] = sorted(set(out[k]) | set(v))
        elif k in out and out[k] != v:
            raise SystemExit(f"two parts set {where}{k} differently: {out[k]} and {v}")
        else:
            out[k] = copy.deepcopy(v)
    return out


def combined_settings(run: str, seed: int | None, plan_path: Path | None = None, list_path: Path | None = None) -> dict:
    plan = yaml.safe_load((plan_path or ROOT / "configs_v3" / "experiments.yaml").read_text(encoding="utf-8"))
    combos = yaml.safe_load((list_path or ROOT / "configs_v3" / "combined.yaml").read_text(encoding="utf-8"))
    if run not in combos:
        raise SystemExit(f"{run} is not in configs_v3/combined.yaml")
    spec = combos[run]
    if not spec.get("changes"):
        raise SystemExit("a combination needs at least one change")
    changes = {}
    for name in spec["changes"]:
        if name not in plan["changes"]:
            raise SystemExit(f"{name} is not a change of the experiment list")
        changes = join(changes, plan["changes"][name] or {})
    cfg = train.merge(plan["base"], plan["sizes"][spec["size"]] or {})
    cfg = train.merge(cfg, {k: v for k, v in changes.items()})      # a change may override the base defaults
    trained = train.merge(TrainConfig().to_dict(), cfg.get("train", {}))
    trained["seed"] = seed or plan["seeds"][0]
    return json.loads(json.dumps({"model": ModelConfig(**cfg["model"]).to_dict(),
                                  "train": TrainConfig(**trained).to_dict()}))


def main() -> None:
    args = sys.argv[1:]
    run = args[args.index("--run") + 1]
    train.settings = lambda name, seed, path=None: combined_settings(name, seed)
    print("settings:", json.dumps(combined_settings(run, None)), flush=True)
    train.main()


if __name__ == "__main__":
    main()
