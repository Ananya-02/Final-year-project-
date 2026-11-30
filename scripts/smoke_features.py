"""Phase 1 smoke test: DINOv2 token shapes and measured CPU speed on 20 SAGI-D images.

The distances printed here are a sanity check on a handful of images, not a research result.
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import BENIGN, canonical  # noqa: E402
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    base = ROOT / cfg["paths"]["data"] / "sagi_d"
    files_root = base / "raw" / "datasets" / cfg["sagid"]["handle"]
    sel = pd.read_csv(base / "selection.csv")

    pairs = []  # 10 complete pairs = 20 images, training split only
    for _, row in sel[sel["split"] == "train"].iterrows():
        src, edit = (files_root / row[c].replace("\\", "/").split("/", 1)[1] for c in ("src_path", "img_path"))
        if src.is_file() and edit.is_file():
            try:
                pairs.append(tuple(canonical(Image.open(p)) for p in (src, edit)))
            except OSError as exc:  # a file that is still being written
                print(f"skipped an unreadable pair: {exc}")
        if len(pairs) == 10:
            break
    print(f"pairs={len(pairs)} threads={torch.get_num_threads()}", flush=True)
    if not pairs:
        raise SystemExit("no complete pairs on disk yet")

    start = time.perf_counter()
    net = DinoBackbone()
    print(f"model ready in {time.perf_counter() - start:.1f}s", flush=True)

    images = [im for pair in pairs for im in pair]
    net.extract(images[:2])  # warm-up, not timed
    start = time.perf_counter()
    feats = np.concatenate([net.extract(images[i:i + 10]) for i in range(0, len(images), 10)])
    took = time.perf_counter() - start
    print(f"shape={feats.shape} dtype={feats.dtype} finite={bool(np.isfinite(feats).all())}")
    print(f"MEASURED {len(images) / took:.2f} images/s (resize to 224 + model, batches of 10), "
          f"{feats[0].nbytes / 1e3:.0f} kB per image, "
          f"process RAM {psutil.Process().memory_info().rss / 1e9:.2f}GB")

    n_images = len(sel) + sel["src_path"].nunique() * (1 + len(BENIGN))
    print(f"ESTIMATE for {n_images} SAGI-D images (edits, references and {len(BENIGN)} benign variants each): "
          f"{n_images / (len(images) / took) / 3600:.2f}h, {n_images * feats[0].nbytes / 1e9:.2f}GB. "
          f"Reading files and making the variants take extra time.")

    def cls_distance(a: np.ndarray, b: np.ndarray) -> float:
        a, b = a[0].astype(np.float32), b[0].astype(np.float32)
        return 1 - float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    jpeg = net.extract([BENIGN["jpeg50"](src) for src, _ in pairs])
    benign = [cls_distance(feats[2 * i], jpeg[i]) for i in range(len(pairs))]
    edited = [cls_distance(feats[2 * i], feats[2 * i + 1]) for i in range(len(pairs))]
    print(f"sanity check, median CLS cosine distance over {len(pairs)} pairs: "
          f"jpeg50={np.median(benign):.4f} edit={np.median(edited):.4f}")


if __name__ == "__main__":
    main()
