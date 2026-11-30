"""Contact sheets of labelled SAGI-D TRAINING examples, for checking the labels by eye.

python scripts/view_labels.py            # final labels
python scripts/view_labels.py --partial

Examples follow fixed rules (closest to tau, random with the fixed seed, or highest delta), so they
cannot be hand-picked. The crops are the ones CLIP was given. No validation or test image is shown.
"""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402
from scripts.compute_semantic_delta import load_pair  # noqa: E402

COUNT = 12


def groups(train: pd.DataFrame, tau: float, seed: int, count: int = COUNT) -> dict[str, pd.DataFrame]:
    """Which examples go on which sheet. train holds SAGI-D training edits and harmless copies only."""
    if not ((train["dataset"] == "sagi_d") & (train["split"] == "train")).all():
        raise ValueError("only SAGI-D training rows may be shown")
    known = train[train["delta_raw"].notna()]
    edits = known[known["kind"] == "edit"]
    above = edits[edits["label"] == "semantic_edit"]
    below = edits[edits["label"] == "ambiguous"]
    harmless = known[known["kind"] == "harmless"]

    def pick(df: pd.DataFrame) -> pd.DataFrame:
        return df.sample(min(count, len(df)), random_state=seed)

    return {"semantic_closest_to_tau": above.nsmallest(count, "delta_raw"),
            "ambiguous_closest_to_tau": below.nlargest(count, "delta_raw"),
            "semantic_random": pick(above),
            "ambiguous_random": pick(below),
            "harmless_random": pick(harmless),
            "harmless_highest_delta": harmless.nlargest(count, "delta_raw")}


def draw(name: str, rows: pd.DataFrame, tau: float, out: Path) -> None:
    tile, top, columns = 190, 30, 4
    lines = -(-len(rows) // columns)
    width = 2 * tile + 14
    sheet = Image.new("RGB", (columns * width, 24 + lines * (tile + top)), "white")
    pen = ImageDraw.Draw(sheet)
    pen.text((4, 5), f"{name}   tau (raw) = {tau:.4f}   left: original, right: edited or copied", fill="black")
    for n, row in enumerate(rows.itertuples()):
        _, ref, query, problem = load_pair(row)
        x, y = (n % columns) * width, 24 + (n // columns) * (tile + top)
        pen.text((x + 2, y + 1), f"{n + 1}. delta {row.delta_raw:.4f}  area {row.edit_area_fraction:.2f}  "
                                 f"{row.edit_type}", fill="black")
        pen.text((x + 2, y + 15), problem or str(row.generator)[:48], fill="black")
        if not problem:
            for k, img in enumerate((ref, query)):
                sheet.paste(img.resize((tile - 4, tile - 4)), (x + k * tile, y + top))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    suffix = "_partial" if args.partial else ""
    labels = ROOT / "data" / f"labeled{suffix}.parquet"
    rule = json.loads(labels.with_suffix(".json").read_text(encoding="utf-8"))
    df = pd.read_parquet(labels)
    train = df[(df["dataset"] == "sagi_d") & (df["split"] == "train") & (df["kind"] != "benign")]
    print("rule:", json.dumps(rule))
    print(train.groupby(["kind", "label"]).size().to_string())
    for name, rows in groups(train, rule["tau_raw"], load_config()["seed"]).items():
        if rows.empty:
            print(f"{name}: no examples")
            continue
        out = ROOT / "outputs" / "checks" / f"labels{suffix}_{name}.jpg"
        draw(name, rows, rule["tau_raw"], out)
        print(f"{name}: {len(rows)} examples -> {out}")


if __name__ == "__main__":
    main()
