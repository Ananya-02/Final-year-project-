"""Contact sheet for one v3 data set: reference, query, mask. It looks at the data only, never at scores.

python scripts_v3/view_pairs.py humanedit
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

SIDE, ROWS, COLS = 190, 5, 2


def main() -> None:
    name = sys.argv[1]
    df = pd.read_csv(ROOT / "data" / "v3" / name / "pairs.csv", keep_default_na=False)
    df = df.sample(min(ROWS * COLS, len(df)), random_state=7)
    sheet = Image.new("RGB", (SIDE * 3 * COLS, SIDE * ROWS), "white")
    for i, r in enumerate(df.itertuples()):
        tiles = []
        for p in (r.ref_path, r.query_path):
            with Image.open(ROOT / p) as im:
                tiles.append(canonical(im))
        same = tiles[0].size == tiles[1].size
        a, b = (np.asarray(t.resize((128, 128)), dtype=np.float32) for t in tiles)
        note = f"{r.generator} {r.edit_type} sizes {tiles[0].size} {tiles[1].size} same={same}"
        if r.mask_path:
            m = load_mask(ROOT / r.mask_path, r.mask_kind)
            tiles.append(Image.fromarray(m.astype(np.uint8) * 255).convert("RGB"))
            small = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((128, 128))) > 127
            diff = np.abs(a - b).mean(-1)
            note += (f" mask={m.mean():.3f} inside={diff[small].mean() if small.any() else float('nan'):.1f}"
                     f" outside={diff[~small].mean() if (~small).any() else float('nan'):.1f}")
        print(i, note)
        for k, t in enumerate(tiles):
            t.thumbnail((SIDE - 4, SIDE - 4))
            sheet.paste(t, ((i % COLS) * 3 * SIDE + k * SIDE, (i // COLS) * SIDE))
    out = ROOT / "outputs" / "v3" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    sheet.save(out / f"pairs_{name}.jpg", quality=85)


if __name__ == "__main__":
    main()
