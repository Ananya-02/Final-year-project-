"""Contact sheet of the CLIP smoke-test crops, from the lowest to the highest raw delta.

Uses the SAGI-D training edits of the smoke test only. The crops are the ones CLIP was given.
"""
from pathlib import Path
import sys

import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compute_semantic_delta import load_pair  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    scores = pd.read_csv(ROOT / cfg["paths"]["cache"] / "semantic_delta_raw_smoke.csv")
    df = pd.read_parquet(ROOT / "data" / "manifest_partial.parquet")
    rows = scores.merge(df[df["kind"] == "edit"], on="image_id", validate="one_to_one")
    if not ((rows["dataset"] == "sagi_d") & (rows["split"] == "train")).all():
        raise SystemExit("only SAGI-D training edits may be viewed here")
    rows = rows[rows["delta_raw"].notna()].sort_values("delta_raw")

    tile, top, columns = 190, 30, 4
    lines = -(-len(rows) // columns)
    sheet = Image.new("RGB", (columns * (2 * tile + 14), lines * (tile + top)), "white")
    draw = ImageDraw.Draw(sheet)
    for n, row in enumerate(rows.itertuples()):
        _, ref, query, problem = load_pair(row)
        if problem:
            print(f"left out: {row.image_id} ({problem})")
            continue
        x, y = (n % columns) * (2 * tile + 14), (n // columns) * (tile + top)
        draw.text((x + 2, y + 1), f"{n + 1}. delta {row.delta_raw:.3f}  area {row.edit_area_fraction:.2f}  "
                                  f"{row.edit_type}", fill="black")
        draw.text((x + 2, y + 15), f"{row.generator[:48]}  (original | edited)", fill="black")
        for k, img in enumerate((ref, query)):
            sheet.paste(img.resize((tile - 4, tile - 4)), (x + k * tile, y + top))
    out = ROOT / "outputs" / "checks" / "semantic_delta_smoke.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    print(f"pairs shown: {len(rows)}; contact sheet: {out}")


if __name__ == "__main__":
    main()
