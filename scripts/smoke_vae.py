"""Time the VAE round trip on a few SAGI-D TRAINING photos and save a contact sheet. Not a result."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.semantic import ClipDelta  # noqa: E402
from is_mlph.data.vae_regen import VaeRoundTrip, splice  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

COUNT = 4
MIN_FREE_GB = 3.0


def main() -> None:
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    df = pd.read_parquet(ROOT / "data" / "manifest_partial.parquet")
    pool = df[(df["op"] == "none") & (df["dataset"] == "sagi_d") & (df["split"] == "train")]
    rows = list(pool.drop_duplicates("ref_id").sample(COUNT, random_state=cfg["seed"]).itertuples())

    free = psutil.virtual_memory().available / 1e9
    print(f"free RAM before loading: {free:.1f}GB", flush=True)
    if free < MIN_FREE_GB:
        raise SystemExit(f"less than {MIN_FREE_GB}GB RAM is free, so the test was not run")
    start = time.perf_counter()
    vae = VaeRoundTrip(cfg["harmless"]["vae"])
    print(f"VAE ready in {time.perf_counter() - start:.1f}s", flush=True)

    shown, times, lowest = [], [], free
    for row in rows:
        with Image.open(ROOT / row.ref_path) as im:
            ref = canonical(im)
        start = time.perf_counter()
        regen = vae(ref)
        times.append(time.perf_counter() - start)
        lowest = min(lowest, psutil.virtual_memory().available / 1e9)
        part = splice(ref, regen, load_mask(ROOT / row.mask_path, row.mask_kind))
        diff = np.abs(np.asarray(ref, dtype=np.float32) - np.asarray(regen, dtype=np.float32)).mean()
        shown.append((row, ref, regen, part))
        print(f"{ref.size} {times[-1]:.1f}s mean pixel change {diff:.2f} of 255, "
              f"free RAM after {psutil.virtual_memory().available / 1e9:.1f}GB", flush=True)
    del vae

    # the first image includes warm-up, so it is left out of the timing
    per_image = float(np.mean(times[1:]))
    selection = pd.read_csv(ROOT / cfg["paths"]["data"] / "sagi_d" / "selection.csv")
    n = selection["src_path"].nunique()
    print(f"MEASURED {per_image:.1f}s per image after warm-up (other jobs may be running). "
          f"Lowest free RAM seen between images: {lowest:.1f}GB")
    print(f"ESTIMATE for {n} SAGI-D photos: {n * per_image / 3600:.2f}h (limit 6h)")

    clip = ClipDelta(cfg["clip"]["model"], cfg["clip"]["pretrained"])
    deltas = clip([s[1] for s in shown], [s[2] for s in shown])
    print("CLIP delta, original against full round trip (whole image): "
          + ", ".join(f"{v:.4f}" for v in deltas))

    tile, top = 300, 18
    sheet = Image.new("RGB", (3 * tile, COUNT * (tile + top)), "white")
    draw = ImageDraw.Draw(sheet)
    for line, ((row, ref, regen, part), delta) in enumerate(zip(shown, deltas)):
        for k, (name, img) in enumerate((("original", ref), (f"VAE full, CLIP {delta:.3f}", regen),
                                         ("VAE inside the mask", part))):
            x, y = k * tile, line * (tile + top)
            draw.text((x + 2, y + 3), name, fill="black")
            view = img.copy()
            view.thumbnail((tile - 4, tile - 4))
            sheet.paste(view, (x, y + top))
    out = ROOT / "outputs" / "checks" / "vae_smoke.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)
    print(f"contact sheet: {out}")


if __name__ == "__main__":
    main()
