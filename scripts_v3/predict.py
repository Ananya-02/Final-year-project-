"""Score images with trained v3 models, from stored features and exact hashes only. Nothing is trained.

python scripts_v3/predict.py --items data/v3/items_clean.parquet --split val --store train_448 --name val --runs g16_1152_s2522
python scripts_v3/predict.py --items data/v3/test_new.parquet --store test_448 --name new --runs ...   # frozen only

Writes cache/v3/pred_<name>/<run>.parquet. For test images, the design must be frozen, and each model file
must be exactly the one recorded in frozen.json.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import guard, require_frozen  # noqa: E402
from is_mlph_v3.model import edit_score  # noqa: E402
from is_mlph_v3.store import Store, to_float  # noqa: E402
from is_mlph_v3.training import build, pick  # noqa: E402


def checkpoint(run: str, root: Path = ROOT) -> Path:
    return root / "outputs" / "v3" / "checkpoints" / run / "best.pt"


def file_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(run: str, root: Path = ROOT):
    state = torch.load(checkpoint(run, root), weights_only=True)
    net, head = build(json.loads(state["config"])["model"])
    net.load_state_dict(state["net"])
    head.load_state_dict(state["head"])
    return net.eval(), head.eval()


def check_models(runs: list[str], frozen: dict, root: Path = ROOT) -> None:
    for run in runs:
        known = frozen["checkpoints"].get(run)
        if known is None:
            raise SystemExit(f"{run} is not one of the frozen models")
        if file_hash(checkpoint(run, root)) != known:
            raise SystemExit(f"{run} is not the model file that was frozen")


@torch.no_grad()
def score(net, head, queries: pd.DataFrame, store: Store, batch: int = 256) -> pd.DataFrame:
    """queries: image_id and ref_id. One row per query, with the edit map as bytes (0 to 255 for 0 to 1)."""
    parts = []
    for start in range(0, len(queries), batch):
        q = queries.iloc[start:start + batch]
        ids = q["image_id"].tolist() + q["ref_id"].tolist()
        unique = list(dict.fromkeys(ids))
        at = {name: k for k, name in enumerate(unique)}
        out = net(to_float(np.stack([store.get(i) for i in unique])))
        codes = {k: v for k, v in out.items() if k.endswith("code")}
        n = len(q)
        pred = head(pick(codes, torch.tensor([at[i] for i in ids[:n]])),
                    pick(codes, torch.tensor([at[i] for i in ids[n:]])))
        maps = torch.sigmoid(pred["loc"]).numpy()
        parts.append(pd.DataFrame({
            "image_id": q["image_id"].to_numpy(), "hash": pred["distance"].numpy(),
            "head": edit_score(pred["logits"]).numpy(), "cls": pred["logits"].argmax(1).numpy(),
            "map": [np.round(m * 255).astype(np.uint8).tobytes() for m in maps]}))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--split")
    ap.add_argument("--store", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=15)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    items = pd.read_parquet(ROOT / args.items)
    guard(items["split"].unique())
    if not set(items["split"]) <= {"train", "val"}:
        check_models(args.runs, require_frozen())
    if args.split:
        items = items[items["split"] == args.split]
    store = Store(ROOT / "cache" / "v3" / args.store)
    queries = items[items["label"] != "ref"]
    absent = [i for i in {*queries["image_id"], *queries["ref_id"]} if i not in store]
    if absent:
        raise SystemExit(f"{len(absent)} images have no stored features, for example {absent[:2]}")
    queries = queries[~queries["image_id"].isin(store.missing)]
    out = ROOT / "cache" / "v3" / f"pred_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        start = time.perf_counter()
        res = score(*load(run), queries, store)
        tmp = out / "tmp"
        res.to_parquet(tmp, index=False)
        os.replace(tmp, out / f"{run}.parquet")
        print(f"{run}: {len(res)} images in {time.perf_counter() - start:.0f}s", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
