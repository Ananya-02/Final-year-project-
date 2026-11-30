"""Save the checked OpenSDI FLUX pairs, plus a contact sheet for checking them by eye.

Keeps pairs that check_opensdi_pairs.py could score. Existing files are skipped, so it can be rerun.
"""
from pathlib import Path
import io
import sys

import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

FAKE, REAL = "partial/flux/fake/", "partial/flux/real/"


def save(cell: dict, folder: Path, stem: str) -> None:
    """Write the stored bytes unchanged, so no extra compression is added."""
    data = cell["bytes"]
    ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[Image.open(io.BytesIO(data)).format]
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{stem}{ext}"
    if not target.is_file() or target.stat().st_size != len(data):
        target.write_bytes(data)


def find(folder: Path, stem: str) -> Path | None:
    return next(iter(folder.glob(f"{stem}.*")), None)


def main() -> None:
    import pyarrow.parquet as pq

    cfg = load_config()
    base = ROOT / cfg["paths"]["data"] / "opensdi"
    check = pd.read_csv(base / "pair_check.csv", dtype={"id": str})
    scored = check[check["paired"].notna()]
    print(f"pairs checked={len(check)} scored={len(scored)} excluded (not scorable)={len(check) - len(scored)}")
    wanted_ids = set(scored["id"])

    pairs = base / "pairs"
    for f in sorted((base / "data").glob("flux-*.parquet")):
        pf = pq.ParquetFile(f)
        for group in range(pf.num_row_groups):
            names = pf.read_row_group(group, columns=["key"])["key"].to_pylist()
            wanted = [i for i, k in enumerate(names)
                      if k.startswith((FAKE, REAL)) and Path(k).stem in wanted_ids]
            if not wanted:
                continue
            table = pf.read_row_group(group, columns=["image", "mask"]).take(wanted)
            for i, row in zip(wanted, table.to_pylist()):
                stem = Path(names[i]).stem
                if names[i].startswith(FAKE):
                    save(row["image"], pairs / "fake", stem)
                    save(row["mask"], pairs / "mask", stem)
                else:
                    save(row["image"], pairs / "real", stem)

    rows, size_differs = [], 0
    for _, r in scored.iterrows():
        files = {name: find(pairs / name, r["id"]) for name in ("real", "fake", "mask")}
        if any(v is None for v in files.values()):
            print(f"incomplete pair left out: {r['id']}")
            continue
        with Image.open(files["real"]) as a, Image.open(files["fake"]) as b:
            size_differs += a.size != b.size
        rows.append({"id": r["id"], "paired_diff": r["paired"],
                     **{k: v.relative_to(base).as_posix() for k, v in files.items()}})
    table = pd.DataFrame(rows)
    table.to_csv(base / "pairs.csv", index=False)
    print(f"saved pairs={len(table)}, real and fake sizes differ in {size_differs}")

    worst = table.nlargest(4, "paired_diff")
    rest = table.drop(worst.index).sample(4, random_state=cfg["seed"])
    tile, top = 220, 20
    sheet = Image.new("RGB", (6 * tile, 4 * (tile + top)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, group in enumerate((worst, rest)):
        for line, (_, r) in enumerate(group.iterrows()):
            for k, name in enumerate(("real", "fake", "mask")):
                x, y = (col * 3 + k) * tile, line * (tile + top)
                with Image.open(base / r[name]) as im:
                    sheet.paste(im.convert("RGB").resize((tile - 4, tile - 4)), (x, y + top))
                label = "largest diff" if col == 0 else "random"
                draw.text((x + 2, y + 4), f"{label} {r['paired_diff']:.2f} {name}", fill="black")
    out = ROOT / "outputs" / "checks" / "opensdi_pairs.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)
    print(f"contact sheet: {out}")


if __name__ == "__main__":
    main()
