"""Train and score MADPHash-lite, a REDUCED REIMPLEMENTATION (see is_mlph/baselines/madphash_lite.py).

python scripts/madphash_lite.py train
python scripts/madphash_lite.py score

Both steps can resume. Training uses SAGI-D training photos with a semantic edit. The settings are fixed
in configs/default.yaml and there is no tuning or model selection: the last epoch is used. Scoring covers
the same validation, test and external pairs as score_baselines.py. The score is the L2 distance.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.madphash_lite import MadpHashLite, to_batch, triplet_losses  # noqa: E402
from is_mlph.data.images import canonical, make_variant  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

NAME = "madphash_lite"


def open_raw(path: str) -> Image.Image:
    with Image.open(ROOT / path) as im:
        return im.convert("RGB")


def load_triplet(row: dict) -> tuple[Image.Image, Image.Image, Image.Image]:
    raw = open_raw(row["ref_path"])
    ref = canonical(raw)
    return ref, make_variant(raw, row["benign_op"], ref), canonical(open_raw(row["edit_path"]))


def pick_triplets(df: pd.DataFrame, refs: list[str], rng: np.random.Generator) -> list[dict]:
    """One random benign variant and one random semantic edit per photo, in random photo order."""
    rows = []
    for ref_id in rng.permutation(refs):
        g = df[df["ref_id"] == ref_id]
        benign, edits = g[g["kind"] == "benign"], g[g["label"] == "semantic_edit"]
        b = benign.iloc[int(rng.integers(len(benign)))]
        e = edits.iloc[int(rng.integers(len(edits)))]
        rows.append({"ref_path": b["ref_path"], "benign_op": b["op"], "edit_path": e["query_path"]})
    return rows


def train(cfg: dict, folder: Path) -> None:
    mc = cfg["madphash_lite"]
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "train")]
    usable = sorted(df.loc[df["label"] == "semantic_edit", "ref_id"].unique())
    rng = np.random.default_rng(cfg["seed"])
    refs = [usable[i] for i in rng.permutation(len(usable))[:mc["photos"]]]
    df = df[df["ref_id"].isin(refs)]

    torch.manual_seed(cfg["seed"])
    model = MadpHashLite()
    opt = torch.optim.AdamW(model.parameters(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    first, history = 0, []
    last = folder / "last.pt"
    if last.is_file():
        state = torch.load(last, weights_only=True)
        if state["config"] != json.dumps(mc, sort_keys=True):
            raise SystemExit("the settings have changed since the saved run")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        first, history = state["epoch"] + 1, state["history"]
    print(f"photos={len(refs)} epochs={mc['epochs']} starting at epoch {first + 1}", flush=True)

    for epoch in range(first, mc["epochs"]):
        model.train()
        torch.manual_seed(cfg["seed"] + epoch)   # dropout, so that a resumed run repeats it
        triplets = pick_triplets(df, refs, np.random.default_rng([cfg["seed"], epoch]))
        batches = [triplets[s:s + mc["batch"]] for s in range(0, len(triplets), mc["batch"])]
        batches = [b for b in batches if len(b) >= 2]
        sums, start = {}, time.perf_counter()
        with ThreadPoolExecutor(4) as pool:
            for n, batch in enumerate(batches, 1):
                refs_, benign, edits = zip(*pool.map(load_triplet, batch))
                out = model.hashes(to_batch([*refs_, *benign, *edits]))
                losses = triplet_losses(model, *out.split(len(batch)))
                if not torch.isfinite(losses["total"]):
                    raise SystemExit("the loss is not finite")
                opt.zero_grad()
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                for k, v in losses.items():
                    sums[k] = sums.get(k, 0.0) + float(v.detach())
                if n == 3 or n % 20 == 0:
                    per = (time.perf_counter() - start) / n
                    print(f"epoch {epoch + 1} batch {n}/{len(batches)} {per:.1f}s per batch, "
                          f"whole training about {per * len(batches) * mc['epochs'] / 3600:.2f}h", flush=True)
                    if n == 3 and per * len(batches) * mc["epochs"] / 3600 > mc["max_hours"]:
                        raise SystemExit("the estimate is over the limit: lower madphash_lite.photos")
        history.append({"epoch": epoch + 1, "seconds": round(time.perf_counter() - start, 1),
                        **{k: round(v / len(batches), 4) for k, v in sums.items()}})
        tmp = folder / "last.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "history": history, "config": json.dumps(mc, sort_keys=True)}, tmp)
        os.replace(tmp, last)
        print(f"epoch {epoch + 1} done: {history[-1]}", flush=True)
    (folder / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print("DONE training", history)


@torch.no_grad()
def score(cfg: dict, folder: Path, out: Path) -> None:
    mc = cfg["madphash_lite"]
    state = torch.load(folder / "last.pt", weights_only=True)
    if state["epoch"] + 1 != mc["epochs"]:
        raise SystemExit("training has not finished")
    model = MadpHashLite(pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    df = df[df["split"] != "train"]
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(out.glob("part_*.parquet"))
    done = set().union(*[set(pd.read_parquet(p, columns=["image_id"])["image_id"]) for p in parts])
    groups = [g for _, g in df[~df["image_id"].isin(done)].groupby("ref_id", sort=True)]
    number = 1 + max((int(p.stem.split("_")[1]) for p in parts), default=-1)
    print(f"pairs={len(df)} already scored={len(done)} photos to do={len(groups)}", flush=True)

    def load(g: pd.DataFrame) -> list[Image.Image]:
        raw = open_raw(g.iloc[0]["ref_path"])
        ref = canonical(raw)
        return [ref] + [make_variant(raw, r.op, ref) if r.kind == "benign" else canonical(open_raw(r.query_path))
                        for r in g.itertuples()]

    start = time.perf_counter()
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, len(groups), 50):
            rows = []
            for k in range(s, min(s + 50, len(groups)), 4):
                chunk = groups[k:min(k + 4, s + 50, len(groups))]
                for g, images in zip(chunk, pool.map(load, chunk)):
                    h = torch.cat([model.hashes(to_batch(images[i:i + 16])) for i in range(0, len(images), 16)])
                    dist = (h[1:] - h[:1]).norm(dim=1).numpy()
                    rows += [{"image_id": i, NAME: float(d)} for i, d in zip(g["image_id"], dist)]
            tmp = out / f"tmp_{number:05d}"
            pd.DataFrame(rows).to_parquet(tmp, index=False)
            os.replace(tmp, out / f"part_{number:05d}.parquet")
            number += 1
            count = min(s + 50, len(groups))
            print(f"photos {count}/{len(groups)} {count / (time.perf_counter() - start):.2f}/s", flush=True)
    print(f"DONE scoring {time.perf_counter() - start:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "score"])
    args = ap.parse_args()
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    folder = ROOT / cfg["paths"]["outputs"] / "checkpoints" / NAME
    folder.mkdir(parents=True, exist_ok=True)
    if args.what == "train":
        train(cfg, folder)
    else:
        score(cfg, folder, ROOT / cfg["paths"]["cache"] / "madphash_scores")


if __name__ == "__main__":
    main()
