"""Does a very light blur really change an image? Synthetic images and 5 SAGI-D TRAINING photos."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import blur, canonical  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)
    smooth = Image.fromarray(rng.integers(0, 256, (12, 16, 3), dtype=np.uint8))
    images = {"smooth (the test image)": smooth.resize((512, 384), Image.Resampling.BICUBIC),
              "detailed (random pixels)": Image.fromarray(rng.integers(0, 256, (384, 512, 3), dtype=np.uint8))}
    df = pd.read_parquet(ROOT / "data" / "manifest_partial.parquet")
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "train")].drop_duplicates("ref_id")
    for path in df.sample(5, random_state=load_config()["seed"])["ref_path"]:
        with Image.open(ROOT / path) as im:
            images[f"real {Path(path).stem}"] = canonical(im)
    print("share of colour values changed / mean absolute change (0-255)")
    for name, img in images.items():
        a = np.asarray(img, dtype=np.float32)
        cells = []
        for radius in (0.25, 0.5, 0.75, 1.0, 2.0):
            d = np.abs(a - np.asarray(blur(img, radius), dtype=np.float32))
            cells.append(f"r={radius}: {(d > 0).mean():.3f} / {d.mean():.3f}")
        print(f"{name}\n   " + "   ".join(cells))


if __name__ == "__main__":
    main()
