"""Train IS-MLPH from cached features. Rerun the same command to resume.

python scripts/train.py --run main
python scripts/train.py --run ablate_no_object --config configs/ablate_no_object.yaml
python scripts/train.py --run smoke --smoke 20        # 20 training photos, 2 epochs, speed check only

Only SAGI-D train and val rows are loaded. Test rows are never read here.
"""
from pathlib import Path
import argparse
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
from is_mlph.data.compact import load_compact  # noqa: E402
from is_mlph.data.feature_cache import FeatureCache  # noqa: E402
from is_mlph.eval.metrics import auc, fit_threshold, flag_rate  # noqa: E402
from is_mlph.training import (BENIGN, SEMANTIC, BatchMaker, PairTable, build_models,  # noqa: E402
                              loss_config, predict, total_loss)
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def validate(net, head, table, lc) -> dict:
    """Used to choose the epoch. The 1% FPR threshold is fitted on these same validation pairs."""
    pred = predict(net, head, table, lc)
    out = {}
    for name in ("head_score", "hash_score"):
        benign, edits = pred[name][table.label == BENIGN], pred[name][table.label == SEMANTIC]
        out[f"{name}_tpr"] = flag_rate(edits, fit_threshold(benign))
        out[f"{name}_auc"] = auc(benign, edits)
    return out


def save(state: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def fit(cfg: dict, train: PairTable, val: PairTable, tau_scaled: float, folder: Path, epochs: int) -> dict:
    """Early stopping on (validation head TPR at 1% FPR, then AUC). Keeps best.pt and last.pt."""
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    net, head = build_models(cfg)
    params = [*net.parameters(), *head.parameters()]
    tc = cfg["train"]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lc = loss_config(cfg, tau_scaled)
    batches = BatchMaker(train, tc["refs_per_batch"], tc["benign_per_ref"])
    first, best, stale, seconds, history = 0, (-1.0, -1.0), 0, 0.0, []

    last = folder / "last.pt"
    if last.is_file():
        state = torch.load(last, weights_only=True)
        if state["config"] != json.dumps(cfg, sort_keys=True) or state["epochs"] != epochs:
            raise SystemExit(f"{folder.name} was trained with other settings. Use a new --run name.")
        net.load_state_dict(state["net"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        first, best, stale = state["epoch"] + 1, tuple(state["best"]), state["stale"]
        seconds, history = state["seconds"], state["history"]
        print(f"resumed after epoch {first}", flush=True)

    for epoch in range(first, epochs):
        if stale >= tc["patience"]:
            break
        start, sums, count = time.perf_counter(), {}, 0
        net.train()
        head.train()
        # the random choices depend only on the seed and the epoch, so a resumed run matches a full one
        for rows in batches.epoch(np.random.default_rng([cfg["seed"], epoch])):
            terms = total_loss(net, head, train, rows, lc, cfg)
            if not torch.isfinite(terms["total"]):
                raise SystemExit(f"the loss is not finite: { {k: float(v.detach()) for k, v in terms.items()} }")
            opt.zero_grad()
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
            opt.step()
            count += 1
            for name, value in terms.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach())
        schedule.step()
        metrics = validate(net, head, val, lc)
        took = time.perf_counter() - start
        seconds += took
        key = (metrics["head_score_tpr"], metrics["head_score_auc"])
        improved = key > best
        best, stale = (key, 0) if improved else (best, stale + 1)
        history.append({"epoch": epoch, "seconds": took, **{f"loss_{k}": v / count for k, v in sums.items()},
                        **metrics})
        state = {"net": net.state_dict(), "head": head.state_dict(), "epoch": epoch, "epochs": epochs,
                 "tau_scaled": tau_scaled, "config": json.dumps(cfg, sort_keys=True)}
        if improved:
            save(state, folder / "best.pt")
        save({**state, "opt": opt.state_dict(), "schedule": schedule.state_dict(), "best": list(best),
              "stale": stale, "seconds": seconds, "history": history}, last)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(f"epoch {epoch + 1}/{epochs} {took:.1f}s loss {sums['total'] / count:.3f} | validation: "
              + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()) + (" *best" if improved else ""),
              flush=True)
    return {"best_val_tpr": best[0], "best_val_auc": best[1], "epochs_run": len(history),
            "train_seconds": round(seconds, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--labels", default="data/labeled.parquet")
    args = ap.parse_args()

    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config(args.config)
    cache_dir = ROOT / cfg["paths"]["cache"]
    df = pd.read_parquet(ROOT / args.labels)
    df = df[(df["dataset"] == "sagi_d") & df["split"].isin(["train", "val"])]
    n_train_photos = df.loc[df["split"] == "train", "ref_id"].nunique()
    if args.smoke:
        keep = pd.concat([pd.Series(g["ref_id"].unique()).sample(
            min(args.smoke, g["ref_id"].nunique()), random_state=cfg["seed"]) for _, g in df.groupby("split")])
        df = df[df["ref_id"].isin(set(keep))]
    rule = json.loads((ROOT / args.labels).with_suffix(".json").read_text(encoding="utf-8"))
    stored = np.load((ROOT / args.labels).with_suffix(".grids.npz"))
    grids = dict(zip(stored["ids"].tolist(), stored["grids"]))

    feat = cfg["features"]
    cache = FeatureCache(cache_dir / f"{feat['model'].split('/')[-1]}_{feat['size']}")
    shape_net, _ = build_models(cfg)

    def load(ids):
        return load_compact(ids, cache, shape_net, cfg["objects"]["k"])

    start = time.perf_counter()
    tables = {s: PairTable.build(df[df["split"] == s], load, grids) for s in ("train", "val")}
    for split, t in tables.items():
        print(f"{split}: photos={len(np.unique(t.ref))} pairs={len(t)} "
              f"labels={t.frame['label'].value_counts().to_dict()} features={t.features.nbytes / 1e9:.2f}GB")
    print(f"loaded in {time.perf_counter() - start:.1f}s, process RAM "
          f"{psutil.Process().memory_info().rss / 1e9:.2f}GB", flush=True)

    folder = ROOT / cfg["paths"]["outputs"] / "checkpoints" / args.run
    result = fit(cfg, tables["train"], tables["val"], rule["tau_scaled"], folder,
                 2 if args.smoke else cfg["train"]["epochs"])
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (folder / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("DONE", result)
    if args.smoke:
        photos = len(np.unique(tables["train"].ref))
        per_epoch = result["train_seconds"] / result["epochs_run"]
        print(f"ESTIMATE, scaled by photos: {per_epoch / photos * n_train_photos * cfg['train']['epochs'] / 60:.1f}"
              f" min for at most {cfg['train']['epochs']} epochs. Smoke scores are not results.")


if __name__ == "__main__":
    main()
