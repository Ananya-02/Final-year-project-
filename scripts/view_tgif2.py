"""TGIF2 pair check: outside-mask differences per mask type, and a contact sheet.

The sheet shows the 2 largest outside differences and 2 random edits for each mask type (fixed seed).
It checks that files match. It is not used to choose labels, thresholds or model settings.
"""
from pathlib import Path
import sys

import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    base = ROOT / "data" / "tgif2"
    df = pd.read_csv(base / "pairs.csv")
    seed = load_config()["seed"]
    both = df.dropna(subset=["outside_diff", "control_diff"])
    print(f"pairs={len(df)} scorable={len(both)} not scorable={len(df) - len(both)}")
    print(df.groupby("mask_type")[["outside_diff", "control_diff"]]
          .agg(["count", "min", "median", "max"]).round(2).to_string())
    print(f"pairs at or above their own control: {int((both['outside_diff'] >= both['control_diff']).sum())}")
    print(f"largest real difference {both['outside_diff'].max():.2f}, "
          f"smallest control difference {both['control_diff'].min():.2f}")
    for limit in (1, 2, 5, 10, 20):
        print(f"real pairs above {limit}: {int((both['outside_diff'] > limit).sum())}")

    tile, top = 180, 18
    sheet = Image.new("RGB", (6 * tile, 6 * (tile + top)), "white")
    pen = ImageDraw.Draw(sheet)
    for block, (mask_type, g) in enumerate(both.groupby("mask_type")):
        worst = g.nlargest(2, "outside_diff")
        rest = g.drop(worst.index).sample(2, random_state=seed)
        for col, (kind, rows) in enumerate((("largest", worst), ("random", rest))):
            for line, row in enumerate(rows.itertuples()):
                for k, name in enumerate(("ref", "query", "mask")):
                    x, y = (col * 3 + k) * tile, (block * 2 + line) * (tile + top)
                    with Image.open(base / "files" / getattr(row, name)) as im:
                        sheet.paste(im.convert("RGB").resize((tile - 4, tile - 4)), (x, y + top))
                    pen.text((x + 2, y + 3), f"{mask_type} {kind} {row.outside_diff:.2f} {name}", fill="black")
    out = ROOT / "outputs" / "checks" / "tgif2_pairs.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    print(f"contact sheet: {out}")


if __name__ == "__main__":
    main()
