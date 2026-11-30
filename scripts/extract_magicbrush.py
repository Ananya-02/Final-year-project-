"""Save the MagicBrush TEST images as files and find out what mask_img really contains.

The stored bytes are written unchanged. Existing files are skipped, so it can be rerun.
"""
from pathlib import Path
import io
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.sources import coco_id  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def small(path: Path, mode: str = "RGB") -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert(mode).resize((128, 128), Image.Resampling.BOX), dtype=np.float32)


def main() -> None:
    import pyarrow.parquet as pq

    cfg = load_config()
    base = ROOT / cfg["paths"]["data"] / "magicbrush"
    files_dir = base / "files"
    files_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted((base / "data").glob("test-*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(batch_size=8):  # small batches keep RAM use low
            for row in batch.to_pylist():
                name = f"{row['img_id']}_t{row['turn_index']}"
                rec = {"name": name, "source_id": coco_id(row["img_id"]),
                       "turn_index": row["turn_index"], "instruction": row["instruction"]}
                for col in ("source_img", "mask_img", "target_img"):
                    data = row[col]["bytes"]
                    with Image.open(io.BytesIO(data)) as im:
                        ext, size, mode = EXT[im.format], im.size, im.mode
                    target = files_dir / f"{name}_{col}{ext}"
                    if not target.is_file() or target.stat().st_size != len(data):
                        target.write_bytes(data)
                    rec[col], rec[f"{col}_size"], rec[f"{col}_mode"] = target.name, str(size), mode
                rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(base / "pairs.csv", index=False)
    same = (df["source_img_size"] == df["mask_img_size"]) & (df["source_img_size"] == df["target_img_size"])
    print(f"rows={len(df)} unique names={df['name'].nunique()} photos={df['source_id'].nunique()}")
    print(f"turns: {df['turn_index'].value_counts().sort_index().to_dict()}")
    print(f"all three sizes match: {int(same.sum())} of {len(df)}")
    print(f"mask_img modes: {df['mask_img_mode'].value_counts().to_dict()}")

    # What does mask_img contain? Measured on a random sample at 128x128.
    sample = df.sample(60, random_state=cfg["seed"])
    stats = []
    for _, r in sample.iterrows():
        src, mask, tgt = (small(files_dir / r[c]) for c in ("source_img", "mask_img", "target_img"))
        white = (mask > 245).all(-1)
        black = (mask < 10).all(-1)
        edit = np.abs(src - tgt).mean(-1)
        stats.append({"white": white.mean(), "black": black.mean(),
                      "mask_vs_source_off_white": np.abs(mask - src)[~white].mean() if (~white).any() else np.nan,
                      "edit_in_white": edit[white].mean() if white.any() else np.nan,
                      "edit_off_white": edit[~white].mean() if (~white).any() else np.nan})
    print("\nmedian over 60 sampled rows (differences on a 0-255 scale):")
    print(pd.DataFrame(stats).median().round(3).to_string())
    print("A small mask_vs_source_off_white means mask_img is the source photo with a white area.")
    print("A large black share means it is a black-and-white mask.")

    tile, top, shown = 200, 18, sample.head(5)
    sheet = Image.new("RGB", (3 * tile, len(shown) * (tile + top)), "white")
    draw = ImageDraw.Draw(sheet)
    for line, (_, r) in enumerate(shown.iterrows()):
        for k, col in enumerate(("source_img", "mask_img", "target_img")):
            x, y = k * tile, line * (tile + top)
            with Image.open(files_dir / r[col]) as im:
                # show any transparent area in magenta so that it cannot be mistaken for white
                rgba = im.convert("RGBA").resize((tile - 4, tile - 4))
            back = Image.new("RGBA", rgba.size, (255, 0, 255, 255))
            sheet.paste(Image.alpha_composite(back, rgba).convert("RGB"), (x, y + top))
            draw.text((x + 2, y + 3), f"{r['name']} {col}", fill="black")
    out = ROOT / "outputs" / "checks" / "magicbrush.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    print(f"contact sheet: {out}")


if __name__ == "__main__":
    main()
