"""Phase 5 extras on SAGI-D TEST photos: robustness curves, and DISC21 distractors.

python scripts/evaluate_extra.py --run main robustness
python scripts/evaluate_extra.py --run main distractors

Run evaluate.py first. Its validation thresholds are used unchanged and nothing is tuned here. The
DISC21 licence is not verified (see DECISIONS.md), so only numbers are saved and no image is shown.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.scoring import BITS, PhotoScorer  # noqa: E402
from is_mlph.data import images as im_ops  # noqa: E402
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.eval.metrics import flag_rate, grouped_bootstrap  # noqa: E402
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.training import PairTable, build_models, loss_config, predict  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

OURS = ["hash_score", "head_score"]
LEVELS = {
    "jpeg": [100, 90, 85, 80, 75, 70, 60, 50],
    "crop": [2, 5, 10, 25, 50],           # crop 1 and crop 2 are the same on a 512-pixel image
    "resize": [0.75, 0.5, 0.25],
    "webp": [90, 75, 50],
    "blur": [0.5, 1.0, 2.0],
    "noise": [2, 4, 8],
}
APPLY = {"jpeg": im_ops.jpeg, "crop": im_ops.crop_lines, "resize": im_ops.resize_back,
         "webp": im_ops.webp, "blur": im_ops.blur, "noise": im_ops.noise}


class Scorer:
    """IS-MLPH and every baseline for (reference, query) image pairs, straight from pixels."""

    def __init__(self, run: str) -> None:
        state = torch.load(ROOT / "outputs" / "checkpoints" / run / "best.pt", weights_only=True)
        self.cfg = json.loads(state["config"])
        self.net, self.head = build_models(self.cfg)
        self.net.load_state_dict(state["net"])
        self.head.load_state_dict(state["head"])
        self.lc = loss_config(self.cfg, state["tau_scaled"])
        self.backbone = DinoBackbone(self.cfg["features"]["model"], self.cfg["features"]["size"])

    def tokens(self, images: list[Image.Image]) -> np.ndarray:
        size = self.cfg["features"]["batch"]
        return np.concatenate([self.backbone.extract(images[i:i + size]) for i in range(0, len(images), size)])

    def compact(self, tokens: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(tokens).float()
        ids = cluster_patches(x[:, 1:], self.cfg["objects"]["k"]) if self.net.cfg.use_object else None
        return self.net.compact(x, ids).numpy().astype(np.float16)

    def ours(self, features: np.ndarray, query: np.ndarray, ref: np.ndarray) -> pd.DataFrame:
        """query and ref are row numbers in features."""
        n, grid = len(query), self.net.cfg.grid
        table = PairTable(features, np.asarray(query), np.asarray(ref), np.zeros(n, int),
                          np.zeros(n, np.float32), np.zeros((n, grid, grid), np.float32), pd.DataFrame())
        pred = predict(self.net, self.head, table, self.lc)
        return pd.DataFrame({name: pred[name] for name in OURS})


def open_canonical(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im_ops.canonical(im)


LABELS_FILE = "data/labeled.parquet"   # changed only by --labels (practice run)


def test_photos() -> pd.DataFrame:
    df = pd.read_parquet(ROOT / LABELS_FILE)
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "test") & (df["kind"] == "benign")]
    return df.drop_duplicates("ref_id")[["ref_id", "ref_path", "source_id"]].reset_index(drop=True)


def rate_table(scores: pd.DataFrame, keys: list[str], thresholds: dict, below: bool, seed: int) -> pd.DataFrame:
    """Share above the threshold (flagged), or at or below it (accepted as a match) when below=True."""
    rows = []
    for key, g in scores.groupby(keys, sort=False):
        groups = g["source_id"].to_numpy()
        for m in OURS + list(BITS):
            value = g[m].to_numpy(float)

            def rate(i, value=value, m=m):
                share = flag_rate(value[i], thresholds[m])
                return 1 - share if below else share

            low, high, _ = grouped_bootstrap(groups, rate, 1000, seed)
            rows.append({**dict(zip(keys, key if isinstance(key, tuple) else (key,))), "method": m,
                         "pairs": len(g), "photos": g["source_id"].nunique(),
                         "rate": rate(np.arange(len(g))), "low": low, "high": high})
    return pd.DataFrame(rows)


def robustness(scorer: Scorer, limit: int) -> pd.DataFrame:
    """One row per photo and level. A pair above the threshold is a false alarm."""
    photos = test_photos()
    photos = photos.sample(min(limit, len(photos)), random_state=scorer.cfg["seed"])
    settings = [(op, level) for op, levels in LEVELS.items() for level in levels]
    frames, start = [], time.perf_counter()
    for n, p in enumerate(photos.itertuples(), 1):
        ref = open_canonical(ROOT / p.ref_path)
        queries = [APPLY[op](ref, level) for op, level in settings]
        tokens = scorer.tokens([ref, *queries])
        base = PhotoScorer(ref, tokens[0])
        rows = pd.DataFrame([base.score(q, t) for q, t in zip(queries, tokens[1:])])
        ours = scorer.ours(scorer.compact(tokens), np.arange(1, len(tokens)), np.zeros(len(queries), int))
        info = pd.DataFrame(settings, columns=["op", "level"]).assign(source_id=p.source_id)
        frames.append(pd.concat([info, ours, rows], axis=1))
        if n % 20 == 0:
            print(f"photos {n}/{len(photos)} {n / (time.perf_counter() - start):.2f} photos/s", flush=True)
    return pd.concat(frames, ignore_index=True)


def distractors(scorer: Scorer, limit: int) -> pd.DataFrame:
    """Each DISC21 image is compared with one random SAGI-D test photo (an unrelated pair)."""
    files = sorted((ROOT / "data" / "disc21" / "images").glob("*.*"))
    files = [f for f in files if f.suffix.lower() in (".jpg", ".jpeg", ".png")][:limit]
    if not files:
        raise SystemExit("no DISC21 images were found")
    photos = test_photos()
    rng = np.random.default_rng(scorer.cfg["seed"])
    partner = rng.integers(0, len(photos), len(files))
    frames, start = [], time.perf_counter()
    for number, index in enumerate(np.unique(partner), 1):
        p = photos.iloc[index]
        ref = open_canonical(ROOT / p["ref_path"])
        with ThreadPoolExecutor(4) as pool:
            queries = list(pool.map(open_canonical, [files[i] for i in np.flatnonzero(partner == index)]))
        tokens = scorer.tokens([ref, *queries])
        base = PhotoScorer(ref, tokens[0])
        rows = pd.DataFrame([base.score(q, t) for q, t in zip(queries, tokens[1:])])
        ours = scorer.ours(scorer.compact(tokens), np.arange(1, len(tokens)), np.zeros(len(queries), int))
        frames.append(pd.concat([ours, rows], axis=1).assign(source_id=p["source_id"]))
        if number % 50 == 0:
            print(f"references {number} {number / (time.perf_counter() - start):.2f}/s", flush=True)
    return pd.concat(frames, ignore_index=True).assign(set="disc21")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("what", choices=["robustness", "distractors"])
    ap.add_argument("--limit", type=int, default=0, help="photos (default 200) or DISC21 images (default 3000)")
    ap.add_argument("--labels", default=LABELS_FILE)
    args = ap.parse_args()
    globals()["LABELS_FILE"] = args.labels
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))

    out = ROOT / "outputs" / "eval" / args.run
    thresholds = json.loads((out / "thresholds.json").read_text(encoding="utf-8"))
    scorer = Scorer(args.run)
    start = time.perf_counter()
    if args.what == "robustness":
        scores = robustness(scorer, args.limit or 200)
        table = rate_table(scores, ["op", "level"], thresholds, below=False, seed=scorer.cfg["seed"])
        meaning = "false-alarm rate (a benign change scored above the threshold)"
    else:
        scores = distractors(scorer, args.limit or 3000)
        table = rate_table(scores, ["set"], thresholds, below=True, seed=scorer.cfg["seed"])
        meaning = ("false-match rate (an unrelated photo scored at or below the threshold). head_score is a "
                   "semantic-edit score and not a distance, so use hash_score for matching.")
    scores.to_parquet(out / f"{args.what}_scores.parquet", index=False)
    table.to_csv(out / f"{args.what}.csv", index=False)
    print(f"\n{meaning}\n{table.round(4).to_string(index=False)}")
    print(f"DONE {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
