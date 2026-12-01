"""Do SAGI-D references and edits line up? TRAINING pairs only. Nothing is changed or filtered here.

Two checks at 256x256 (one cell of the 8x8 map is 32 pixels):
- shift: phase correlation between reference and query, with the edited area blanked in both. Images
  shifted by a known amount show whether the method can measure a shift at all.
- difference outside the mask (0-255), compared with a different photo under the same mask.
Fully regenerated (fr) edits may change the whole image, so they are reported apart from spliced ones.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

SIDE, CELL = 256, 32
KNOWN_SHIFT = 12.0


def gray(img: Image.Image) -> np.ndarray:
    small = img.convert("L").resize((SIDE, SIDE), Image.Resampling.BICUBIC)
    return np.asarray(small, dtype=np.float32)


def estimate_shift(ref: np.ndarray, query: np.ndarray, keep: np.ndarray) -> tuple[float, float]:
    """(length in pixels, response). The response is low when there is no clear match."""
    window = cv2.createHanningWindow((SIDE, SIDE), cv2.CV_32F)
    a, b = (np.where(keep, x - x[keep].mean(), 0).astype(np.float32) for x in (ref, query))
    (dx, dy), response = cv2.phaseCorrelate(a, b, window)
    return float(np.hypot(dx, dy)), float(response)


def measure(item) -> dict | None:
    row, other_path = item
    try:
        with Image.open(ROOT / row.ref_path) as a, Image.open(ROOT / row.query_path) as b:
            ref, query = gray(canonical(a)), gray(canonical(b))
        with Image.open(ROOT / other_path) as c:
            other = gray(canonical(c))
        mask = load_mask(ROOT / row.mask_path, row.mask_kind)
    except OSError as exc:
        print(f"left out {row.image_id}: {exc}")
        return None
    soft = Image.fromarray(mask.astype(np.uint8) * 255).resize((SIDE, SIDE), Image.Resampling.BOX)
    grown = cv2.dilate((np.asarray(soft) > 0).astype(np.uint8), np.ones((9, 9), np.uint8))
    keep = grown == 0
    if keep.mean() < 0.2:   # too little unedited area to measure
        return {"edit_type": row.edit_type, "usable": False}
    shift, response = estimate_shift(ref, query, keep)
    # control: the reference itself, moved right by a known number of pixels
    moved = cv2.warpAffine(ref, np.float32([[1, 0, KNOWN_SHIFT], [0, 1, 0]]), (SIDE, SIDE),
                           borderMode=cv2.BORDER_REFLECT)
    known, known_response = estimate_shift(ref, moved, keep)
    return {"edit_type": row.edit_type, "usable": True, "same_size": row.ref_w == row.query_w
            and row.ref_h == row.query_h, "shift": shift, "response": response,
            "known_shift_found": known, "known_response": known_response,
            "outside_diff": float(np.abs(ref - query)[keep].mean()),
            "control_diff": float(np.abs(other - query)[keep].mean()), "image_id": row.image_id}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest_partial.parquet")
    ap.add_argument("--pairs", type=int, default=300)
    args = ap.parse_args()
    seed = load_config()["seed"]
    df = pd.read_parquet(ROOT / args.manifest)
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "train") & (df["kind"] == "edit")]
    df = df.sample(min(args.pairs, len(df)), random_state=seed).reset_index(drop=True)
    others = df["ref_path"].to_numpy()
    rows = []
    for i, row in enumerate(df.itertuples()):
        step = len(df) // 2
        while others[(i + step) % len(df)] == row.ref_path:
            step += 1
        rows.append((row, others[(i + step) % len(df)]))
    with ThreadPoolExecutor(3) as pool:
        res = pd.DataFrame([r for r in pool.map(measure, rows) if r is not None])
    ok = res[res["usable"]].copy()
    ok["usable"] = True
    print(f"pairs={len(res)} usable={len(ok)} too little unedited area={len(res) - len(ok)}")
    error = (ok["known_shift_found"] - KNOWN_SHIFT).abs()
    print(f"control, known shift of {KNOWN_SHIFT:g} px: found within 1 px in {(error <= 1).mean():.3f} of pairs "
          f"(median found {ok['known_shift_found'].median():.2f})")
    cols = ["shift", "response", "outside_diff", "control_diff"]
    print(ok.groupby("edit_type")[cols].quantile([.5, .95, 1.0]).round(3).to_string())
    for kind, g in ok.groupby("edit_type"):
        print(f"{kind}: n={len(g)}, shift over 4 px: {int((g['shift'] > 4).sum())}, over half a cell "
              f"({CELL // 2} px): {int((g['shift'] > CELL / 2).sum())}, outside_diff >= control_diff: "
              f"{int((g['outside_diff'] >= g['control_diff']).sum())}")
    print("\nlargest shifts (a low response means that the shift is not reliable):")
    print(ok.nlargest(6, "shift")[["image_id", "edit_type", "same_size", "shift", "response", "outside_diff",
                                   "control_diff"]].round(3).to_string(index=False))
    out = ROOT / "outputs" / "checks" / "alignment_sagid_train.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    ok.to_csv(out, index=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
