"""Train one v3 run from stored features. Rerun the same command to resume. Test data is never read.

python scripts_v3/train.py --run g16_1152 [--seed 11] [--store train_448]
python scripts_v3/train.py --run g16_1152 --smoke 20
"""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.model import ModelConfig  # noqa: E402
from is_mlph_v3.store import Store  # noqa: E402
from is_mlph_v3.training import (Pairs, TrainConfig, build, epoch_batches, keep_rows, predict,  # noqa: E402
                                 total_loss, validation_report)

GROUPS = ("sizes", "changes", "unseen_source")


def merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def settings(run: str, seed: int | None, path: Path | None = None) -> dict:
    """The complete settings of a run, with every default written out."""
    plan = yaml.safe_load((path or ROOT / "configs_v3" / "experiments.yaml").read_text(encoding="utf-8"))
    found = [plan[g][run] for g in GROUPS if run in plan.get(g, {})]
    if len(found) != 1:
        raise SystemExit(f"{run} must be in the experiment list exactly once")
    cfg = merge(plan["base"], found[0] or {})
    train = merge(TrainConfig().to_dict(), cfg["train"])
    train["seed"] = seed or plan["seeds"][0]
    return json.loads(json.dumps({"model": ModelConfig(**cfg["model"]).to_dict(),
                                  "train": TrainConfig(**train).to_dict()}))


def fingerprint(items: pd.DataFrame, store: str) -> str:
    """Changes when the list of images changes, so that a resumed run never mixes two data sets."""
    cols = items[["image_id", "recipe", "label", "split"]].sort_values("image_id")
    return store + ":" + hashlib.sha256(cols.to_csv(index=False).encode()).hexdigest()[:16]


def save(state: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def fit(cfg: dict, train: Pairs, val: Pairs, folder: Path, data_id: str) -> dict:
    """The best epoch has the highest head_selection (mean validation TPR over the datasets at a 1% FPR)."""
    tc = TrainConfig(**cfg["train"])
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(tc.seed)
    net, head = build(cfg["model"])
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=tc.lr, weight_decay=tc.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs)
    first, best, history = 0, -1.0, []
    key = json.dumps({"config": cfg, "data": data_id}, sort_keys=True)
    last = folder / "last.pt"
    if last.is_file():
        state = torch.load(last, weights_only=True)
        if state["key"] != key:
            raise SystemExit(f"{folder.name} was trained with other settings or data. Use another name.")
        net.load_state_dict(state["net"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        first, best, history = state["epoch"] + 1, state["best"], state["history"]
        print(f"resumed after epoch {first}", flush=True)
    for epoch in range(first, tc.epochs):
        start, sums, count = time.perf_counter(), {}, 0
        net.train()
        head.train()
        torch.manual_seed(tc.seed * 1000 + epoch)      # for the feature attack
        for rows in epoch_batches(train, tc, np.random.default_rng([tc.seed, epoch])):
            terms = total_loss(net, head, train, rows, tc)
            if not torch.isfinite(terms["total"]):
                raise SystemExit("the loss is not finite: " + str({k: float(v) for k, v in terms.items()}))
            opt.zero_grad()
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
            opt.step()
            count += 1
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach())
        schedule.step()
        report = validation_report(val, predict(net, head, val))
        seconds = time.perf_counter() - start
        history.append({"epoch": epoch, "seconds": seconds, **{f"loss_{k}": v / count for k, v in sums.items()},
                        **report})
        improved = report["head_selection"] > best
        best = max(best, report["head_selection"])
        state = {"net": net.state_dict(), "head": head.state_dict(), "epoch": epoch, "key": key,
                 "config": json.dumps(cfg, sort_keys=True)}
        if improved:
            save(state, folder / "best.pt")
            (folder / "val_report.json").write_text(json.dumps({"epoch": epoch, **report}, indent=2),
                                                    encoding="utf-8")
        save({**state, "opt": opt.state_dict(), "schedule": schedule.state_dict(), "best": best,
              "history": history}, last)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        shown = " ".join(f"{k}={report[k]:.3f}" for k in ("head_selection", "hash_selection", "head_tpr_small",
                                                          "iou") if k in report)
        print(f"epoch {epoch + 1}/{tc.epochs} {seconds:.0f}s loss {sums['total'] / count:.3f} | validation: "
              f"{shown}{' *best' if improved else ''}", flush=True)
    return {"best_selection": best, "epochs": len(history), "seconds": sum(h["seconds"] for h in history)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--store", default="train_448")
    ap.add_argument("--items", default="data/v3/items_clean.parquet")
    ap.add_argument("--smoke", type=int, default=0, help="this many photos per dataset and split, 1 epoch")
    ap.add_argument("--threads", type=int, default=15)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = settings(args.run, args.seed)
    items = pd.read_parquet(ROOT / args.items)
    if not set(items["split"]) <= {"train", "val"}:
        raise SystemExit("only training and validation images may be used here")
    if args.smoke:
        photos = items[["dataset", "split", "ref_id"]].drop_duplicates()
        keep = photos.groupby(["dataset", "split"])["ref_id"].apply(lambda s: s.sample(min(args.smoke, len(s)),
                                                                                       random_state=1))
        items = items[items["ref_id"].isin(set(keep))]
        cfg["train"]["epochs"] = 1
    tc = cfg["train"]
    store = Store(ROOT / "cache" / "v3" / args.store)
    train_items = keep_rows(items[items["split"] == "train"], tc["drop_datasets"], tc["drop_recipes"])
    train = Pairs(train_items, store, cfg["model"]["grid"])
    val = Pairs(items[items["split"] == "val"], store, cfg["model"]["grid"])     # always every dataset
    for name, p in (("train", train), ("val", val)):
        print(f"{name}: photos={len(p.groups)} pairs={len(p)} {p.frame['label'].value_counts().to_dict()}")
    print(f"process RAM {psutil.Process().memory_info().rss / 1e9:.1f} GB", flush=True)
    name = f"{args.run}_s{tc['seed']}" + ("_smoke" if args.smoke else "")
    folder = ROOT / "outputs" / "v3" / "checkpoints" / name
    result = fit(cfg, train, val, folder, fingerprint(items, args.store))
    (folder / "result.json").write_text(json.dumps({**result, "config": cfg}, indent=2), encoding="utf-8")
    print("DONE", name, result)


if __name__ == "__main__":
    main()
