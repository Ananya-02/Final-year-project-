"""Where are small edits lost? Uses SAGI-D VALIDATION photos only, without any training.

python scripts_v3/diagnose.py --limit 20
python scripts_v3/diagnose.py

For each feature model and input size, raw float patch features (no hash) are compared with a 3x3 shift
tolerance. The result shows what the features alone can detect, by edited area. It also covers blur,
strong resizing and crops, which v2 training never sees.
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data import images as im_ops  # noqa: E402
from is_mlph.eval.metrics import auc, fit_threshold, flag_rate  # noqa: E402
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.models.hashnet import hamming_map_from_unit  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

SETTINGS = [("facebook/dinov2-small", 224), ("facebook/dinov2-small", 448), ("facebook/dinov2-base", 224)]
HARD = {"blur2": lambda im: im_ops.blur(im, 2.0), "resize25": lambda im: im_ops.resize_back(im, 0.25),
        "crop50": lambda im: im_ops.crop_lines(im, 50), "noise8": lambda im: im_ops.noise(im, 8)}
BUCKETS = [(0, 0.03, "under 3%"), (0.03, 0.15, "3-15%"), (0.15, 1.01, "over 15%")]
BATCH = 8


def open_image(path: str) -> Image.Image:
    with Image.open(ROOT / path) as im:
        im.load()
        return im.convert("RGB")


def jobs_for(photo: pd.DataFrame) -> tuple[Image.Image, list[tuple[str, float, Image.Image]]]:
    """The canonical reference and (kind, edited area, canonical query) for one photo."""
    raw = open_image(photo["ref_path"].iloc[0])
    ref = im_ops.canonical(raw)
    out = []
    for r in photo.itertuples():
        if r.kind == "benign":
            out.append(("benign", 0.0, im_ops.make_variant(raw, r.op, ref)))
        else:
            out.append((r.label, r.edit_area_fraction, im_ops.canonical(open_image(r.query_path))))
    out += [(name, 0.0, fn(ref)) for name, fn in HARD.items()]
    return ref, out


def patch_scores(tokens: torch.Tensor, grid: int) -> dict[str, np.ndarray]:
    """tokens: reference first. Scores use the largest patch distances (no hash, no training)."""
    x = F.normalize(tokens[:, 1:].float(), dim=-1).reshape(len(tokens), grid, grid, -1)
    ref = x[:1].expand(len(tokens) - 1, -1, -1, -1)
    dist = hamming_map_from_unit(x[1:], ref).flatten(1)
    cls = F.normalize(tokens[:, 0].float(), dim=-1)
    k = max(1, round(0.01 * dist.shape[1]))
    return {"top 1% of patches": dist.topk(k, 1).values.mean(1).numpy(),
            "mean of patches": dist.mean(1).numpy(),
            "whole image (CLS)": ((1 - (cls[1:] * cls[:1]).sum(-1)) / 2).numpy()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="number of photos, 0 for all")
    args = ap.parse_args()
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "val")]
    photos = [g for _, g in df.groupby("ref_id")]
    if args.limit:
        photos = photos[:args.limit]
    out = ROOT / "outputs" / "v3" / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    rows, speed = [], []
    for name, size in SETTINGS:
        net = DinoBackbone(name, size)
        seconds, count, start = 0.0, 0, time.perf_counter()
        with ThreadPoolExecutor(2) as pool:
            for n, (photo, (ref, queries)) in enumerate(zip(photos, pool.map(jobs_for, photos)), 1):
                images = [ref, *(q for _, _, q in queries)]
                t0 = time.perf_counter()
                tokens = np.concatenate([net.extract(images[i:i + BATCH]) for i in range(0, len(images), BATCH)])
                seconds, count = seconds + time.perf_counter() - t0, count + len(images)
                scores = patch_scores(torch.from_numpy(tokens), net.grid)
                for i, (kind, area, _) in enumerate(queries):
                    rows.append({"model": name.split("/")[-1], "size": size, "kind": kind, "area": area,
                                 "source_id": photo["source_id"].iloc[0], **{k: v[i] for k, v in scores.items()}})
                if n % 40 == 0:
                    print(f"{name} {size}: {n}/{len(photos)} photos, {time.perf_counter() - start:.0f}s", flush=True)
        speed.append({"model": name, "size": size, "images": count, "model_images_per_s": count / seconds})
        print(json.dumps(speed[-1]), flush=True)
        del net
    res = pd.DataFrame(rows)
    res.to_parquet(out / ("scores_smoke.parquet" if args.limit else "scores.parquet"), index=False)

    table = []
    for (model, size), g in res.groupby(["model", "size"], sort=False):
        for s in ("top 1% of patches", "mean of patches", "whole image (CLS)"):
            benign = g.loc[g["kind"] == "benign", s]
            cut = fit_threshold(benign)
            row = {"model": model, "size": size, "score": s}
            edits = g[g["kind"] == "semantic_edit"]
            row["auc"], row["tpr"] = auc(benign, edits[s]), flag_rate(edits[s], cut)
            for low, high, label in BUCKETS:
                e = edits[(edits["area"] >= low) & (edits["area"] < high)]
                if len(e):
                    row[f"tpr {label} (n={len(e)})"] = flag_rate(e[s], cut)
                    row[f"auc {label}"] = auc(benign, e[s])
            for kind in ("harmless_regen", "ambiguous", *HARD):
                row[f"flagged {kind}"] = flag_rate(g.loc[g["kind"] == kind, s], cut)
            table.append(row)
    table = pd.DataFrame(table)
    table.to_csv(out / ("table_smoke.csv" if args.limit else "table.csv"), index=False)
    (out / "speed.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    print("The 1% threshold is fitted on the same validation photos, so TPR is for comparing settings only.")
    print(table.round(3).T.to_string())
    print("DONE")


if __name__ == "__main__":
    main()
