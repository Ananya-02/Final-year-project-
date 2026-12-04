"""Train one v4 run from a v4 feature store with v3's own training code. Rerun the same command to resume.

python scripts_v4/train.py --run g16_2048+v2_score_weights --seed 2522 --store train_448_gpu
python scripts_v4/train.py --run g8_640+v2_score_weights --seed 11 --store train_448_gpu --smoke 5

With every switch of configs_v4/v4.yaml off, this is v3 trained again: the settings come from v3's committed
experiment lists (scripts_v3/train_combined.combined_settings) and must be identical to the settings stored in
v3's own checkpoint of the same run and seed; otherwise it stops. Only training and validation images are read,
and never a post-hoc test store (posthoc_v3_*). Checkpoints: outputs/v4/checkpoints/<store>/<run>_s<seed>/,
so models trained on different feature stores (machines) are never mixed. Gate G2 compares them with v3.
Changes (M3-M12) are added here as switches when they are built; a switch that is on but not built stops the run.
--change M6_small_edit_iou_loss (or several) turns changes on for this run only, with their settings from
configs_v4/changes.yaml; checkpoints then go to outputs/v4/checkpoints/<store>/<changes joined by +>/<run>_s<seed>/.
"""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd
import psutil
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.training import Pairs, keep_rows  # noqa: E402
from is_mlph_v4 import manifest  # noqa: E402
from is_mlph_v4.changes import make_loss  # noqa: E402
from is_mlph_v4.guard import guard_v4, refuse_posthoc  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402
from scripts_v3 import train as v3_train  # noqa: E402
from scripts_v3.train_combined import combined_settings  # noqa: E402

BUILT_SWITCHES = {"M4_distil_hash", "M6_small_edit_iou_loss"}
CHANGES = ROOT / "configs_v4" / "changes.yaml"


def switches(path: Path = ROOT / "configs_v4" / "v4.yaml") -> dict[str, bool]:
    on = {k: v for k, v in yaml.safe_load(path.read_text(encoding="utf-8"))["switches"].items() if v}
    unknown = set(on) - BUILT_SWITCHES
    if unknown:
        raise SystemExit(f"switches on but not built yet: {sorted(unknown)}")
    return on


def v3_config(run: str, seed: int) -> dict | None:
    path = ROOT / "outputs" / "v3" / "checkpoints" / f"{run}_s{seed}" / "best.pt"
    if not path.is_file():
        return None
    return json.loads(torch.load(path, weights_only=True)["config"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--store", required=True, help="a store in cache/v4/, or a path")
    ap.add_argument("--items", default="data/v3/items_clean.parquet")
    ap.add_argument("--smoke", type=int, default=0, help="this many photos per dataset and split, 1 epoch")
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--change", nargs="*", default=[], help="changes to turn on for this run")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    on = {**switches(), **{c: True for c in args.change}}
    unknown = set(on) - BUILT_SWITCHES
    if unknown:
        raise SystemExit(f"changes not built: {sorted(unknown)}")
    cfg = combined_settings(args.run, args.seed)
    known = v3_config(args.run, args.seed)
    if known is None or known != cfg:
        raise SystemExit("the base settings must equal v3's checkpoint of this run and seed")
    plan = yaml.safe_load(CHANGES.read_text(encoding="utf-8"))
    settings = {name: plan[name] for name in sorted(on)}
    if settings:
        cfg["v4_changes"] = settings
        v3_train.total_loss = make_loss(settings)
    folder_in = Path(args.store) if ("/" in args.store or "\\" in args.store) else ROOT / "cache" / "v4" / args.store
    refuse_posthoc(folder_in)
    items = pd.read_parquet(ROOT / args.items)
    guard_v4(items["split"].unique())
    if not set(items["split"]) <= {"train", "val"}:
        raise SystemExit("only training and validation images may be used here")
    if args.smoke:
        photos = items[["dataset", "split", "ref_id"]].drop_duplicates()
        keep = photos.groupby(["dataset", "split"])["ref_id"].apply(
            lambda s: s.sample(min(args.smoke, len(s)), random_state=1))
        items = items[items["ref_id"].isin(set(keep))]
        cfg["train"]["epochs"] = 1
    store = ColourStore(folder_in)
    tc = cfg["train"]
    train_items = keep_rows(items[items["split"] == "train"], tc["drop_datasets"], tc["drop_recipes"])
    train = Pairs(train_items, store, cfg["model"]["grid"])
    val = Pairs(items[items["split"] == "val"], store, cfg["model"]["grid"])
    for name, p in (("train", train), ("val", val)):
        print(f"{name}: photos={len(p.groups)} pairs={len(p)} {p.frame['label'].value_counts().to_dict()}")
    print(f"process RAM {psutil.Process().memory_info().rss / 1e9:.1f} GB, switches on: {sorted(on) or 'none'}",
          flush=True)
    name = f"{args.run}_s{args.seed}" + ("_smoke" if args.smoke else "")
    folder = ROOT / "outputs" / "v4" / "checkpoints" / folder_in.name
    if on:
        folder = folder / "+".join(sorted(on))
    folder = folder / name
    manifest.write(folder, ROOT, f"train_{name}", vars(args), {"switches": sorted(on)})
    result = v3_train.fit(cfg, train, val, folder, v3_train.fingerprint(items, folder_in.name))
    (folder / "result.json").write_text(json.dumps({**result, "config": cfg, "switches": sorted(on),
                                                    "store": folder_in.name}, indent=2), encoding="utf-8")
    print("DONE", name, result)


if __name__ == "__main__":
    main()
