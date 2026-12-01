"""Score v2, MADPHash-lite and every baseline on the v3 images, with their own unchanged code.

python scripts_v3/score_others.py --items data/v3/items_clean.parquet --split val --name val [--limit 20]
python scripts_v3/score_others.py --check       # the same scores as v2 saved for its validation images?

v2 uses its own 224-pixel features and saved weights. Nothing is trained or tuned. MADPHash-lite is this
project's reduced reimplementation, and the PhotoDNA baseline is an approximation. Neither is official.
Results go to cache/v3/scores_<name>/. Rerun to resume. Test names are refused until the design is frozen.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.madphash_lite import MadpHashLite, to_batch  # noqa: E402
from is_mlph.baselines.scoring import BITS, PhotoScorer  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph.training import PairTable, predict  # noqa: E402
from is_mlph_v3.recipes import Job, Maker, TinyRoundTrip  # noqa: E402
from scripts.evaluate_extra import Scorer  # noqa: E402
from scripts_v3.extract import FIELDS, TAESD_REVISION  # noqa: E402

METHODS = ["v2_hash", "v2_head", "madphash_lite", *BITS]
FROZEN = ROOT / "docs_v3" / "FROZEN.md"      # written and committed before any final test is scored


class Others:
    def __init__(self) -> None:
        self.v2 = Scorer("main")
        self.v2.net.eval()
        self.v2.head.eval()
        state = torch.load(ROOT / "outputs" / "checkpoints" / "madphash_lite" / "last.pt", weights_only=True)
        self.mad = MadpHashLite(pretrained=False)
        self.mad.load_state_dict(state["model"])
        self.mad.eval()

    @torch.no_grad()
    def score(self, images: list) -> pd.DataFrame:
        """images: the canonical reference first, then the queries. One row per query.

        v2_map holds v2's 8x8 edit map as 64 bytes (0 to 255 for 0 to 1), for the localization comparison.
        """
        tokens = self.v2.tokens(images)
        n, grid = len(images) - 1, self.v2.net.cfg.grid
        table = PairTable(self.v2.compact(tokens), np.arange(1, n + 1), np.zeros(n, int), np.zeros(n, int),
                          np.zeros(n, np.float32), np.zeros((n, grid, grid), np.float32), pd.DataFrame())
        ours = predict(self.v2.net, self.v2.head, table, self.v2.lc)      # the same steps as Scorer.ours
        base = PhotoScorer(images[0], tokens[0])
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda k: base.score(images[k], tokens[k]), range(1, n + 1)))
        h = torch.cat([self.mad.hashes(to_batch(images[i:i + 16])) for i in range(0, len(images), 16)])
        out = pd.DataFrame(rows)
        out["v2_hash"], out["v2_head"] = ours["hash_score"], ours["head_score"]
        out["madphash_lite"] = (h[1:] - h[:1]).norm(dim=1).numpy()
        out["v2_map"] = [np.round(m * 255).astype(np.uint8).tobytes() for m in ours["loc_prob"]]
        return out[[*METHODS, "v2_map"]]


def photo_images(group: pd.DataFrame, models: dict) -> tuple[list[str], list]:
    """(ids of the queries, [reference, *queries]). Made-up edits that could not be made are left out."""
    maker = Maker(group["ref_path"].iloc[0], models)
    ids, images = [], [maker.ref]
    for r in group.itertuples():
        made = maker.make(Job(**{f: getattr(r, f) for f in FIELDS}))
        if made is not None:
            ids.append(r.image_id)
            images.append(made.image)
    return ids, images


def check() -> None:
    """Scores again v2's saved validation pairs (edits, harmless copies and benign variants)."""
    saved = pd.read_parquet(ROOT / "outputs" / "eval" / "main" / "scores.parquet",
                            filters=[("set", "==", "sagi_d_val")])
    from is_mlph.data.images import canonical, make_variant
    from is_mlph_v3.recipes import open_image

    others, worst = Others(), {}
    for _, g in list(saved.groupby("ref_id"))[::18][:15]:
        raw = open_image(g["ref_path"].iloc[0])
        ref = canonical(raw)
        images = [ref] + [make_variant(raw, r.op, ref) if r.kind == "benign" else
                          canonical(open_image(r.query_path)) for r in g.itertuples()]
        new = others.score(images)
        names = {"v2_hash": "hash_score", "v2_head": "head_score"}
        for m in METHODS:
            diff = np.abs(new[m].to_numpy() - g[names.get(m, m)].to_numpy()).max()
            worst[m] = max(worst.get(m, 0.0), float(diff))
    print("largest difference from the scores that v2 saved:")
    print({k: round(v, 6) for k, v in worst.items()})
    limits = {"photodna_approx": 1e-2, "madphash_lite": 1e-2}
    bad = [m for m, v in worst.items() if v > limits.get(m, 1e-3)]
    print("DONE check:", f"DIFFERENT for {bad}" if bad else "all methods match")
    sys.exit(1 if bad else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items")
    ap.add_argument("--split")
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.check:
        check()
    if not (args.items and args.name):
        raise SystemExit("--items and --name are needed")
    items = pd.read_parquet(ROOT / args.items)
    if not set(items["split"]) <= {"train", "val"} and not FROZEN.is_file():
        raise SystemExit("test images may be scored only after docs_v3/FROZEN.md is committed")
    items = items[items["label"] != "ref"]
    if args.split:
        items = items[items["split"] == args.split]
    if args.limit:
        items = items[items["ref_id"].isin(set(items["ref_id"].drop_duplicates().sample(args.limit, random_state=1)))]
    out = ROOT / "cache" / "v3" / f"scores_{args.name}{'_smoke' if args.limit else ''}"
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(out.glob("part_*.parquet"))
    seen = pd.concat([pd.read_parquet(p, columns=["ref_id"]) for p in parts])["ref_id"] if parts else pd.Series()
    groups = [g for _, g in items[~items["ref_id"].isin(set(seen))].groupby("ref_id", sort=True)]
    number = len(parts)
    print(f"images={len(items)} photos done={seen.nunique()} photos to do={len(groups)}", flush=True)
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}
    if items["recipe"].str.startswith("ai:sdxl").any():
        from is_mlph.data.vae_regen import VaeRoundTrip
        models["sdxl"] = VaeRoundTrip("stabilityai/sdxl-vae")
    others, start, count = Others(), time.perf_counter(), 0
    with ThreadPoolExecutor(2) as pool:
        for s in range(0, len(groups), 20):
            chunk = groups[s:s + 20]
            rows = []
            for a in range(0, len(chunk), 4):
                part = chunk[a:a + 4]
                for g, (ids, images) in zip(part, pool.map(lambda g: photo_images(g, models), part)):
                    rows.append(others.score(images).assign(image_id=ids, ref_id=g["ref_id"].iloc[0]))
                    count += len(ids)
            tmp = out / "tmp"
            pd.concat(rows).to_parquet(tmp, index=False)
            os.replace(tmp, out / f"part_{number:05d}.parquet")
            number += 1
            took = time.perf_counter() - start
            print(f"photos {s + len(chunk)}/{len(groups)} {count / took:.2f} images/s, about "
                  f"{(len(groups) - s - len(chunk)) / (s + len(chunk)) * took / 60:.0f} min left", flush=True)
    print(f"DONE images={count} {time.perf_counter() - start:.0f}s RAM={psutil.Process().memory_info().rss / 1e9:.1f}GB")


if __name__ == "__main__":
    main()
