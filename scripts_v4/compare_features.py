"""Compare two feature stores image by image (the CPU-against-GPU check of docs_v4/PLAN_v4.md, gate G1).

python scripts_v4/compare_features.py cache/v3/train_448_smoke cache/v4/smoke_gpu [--out file.csv]

For every id in both stores: cosine of the CLS vector, mean and lowest cosine of the cell vectors, share of
identical int8 values and largest difference in int8 steps. The limits were fixed in PLAN_v4.md before any
GPU feature was made. Exit code 0 means the check passed.
"""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.store import Store  # noqa: E402

MEAN_CELL_COSINE = 0.999      # over all images
LOWEST_CLS_COSINE = 0.99      # every single image
LOWEST_CELL_COSINE = 0.98     # every single image


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def compare(a: Store, b: Store) -> pd.DataFrame:
    rows = []
    for item in sorted(set(a.where) & set(b.where)):
        x, y = a.get(item), b.get(item)
        cells = cosine(x[1:], y[1:])
        rows.append({"id": item, "cls_cosine": float(cosine(x[0], y[0])), "cell_cosine_mean": float(cells.mean()),
                     "cell_cosine_min": float(cells.min()), "same_int8": float((x == y).mean()),
                     "max_step": int(np.abs(x.astype(np.int16) - y.astype(np.int16)).max())})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    a, b = Store(ROOT / args.a), Store(ROOT / args.b)
    df = compare(a, b)
    only_a, only_b = len(set(a.where) - set(b.where)), len(set(b.where) - set(a.where))
    print(f"images compared: {len(df)} (only in a: {only_a}, only in b: {only_b})")
    if df.empty:
        raise SystemExit("FAIL: no image is in both stores")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out, index=False)
    recipe = df["id"].str.extract(r"~(.*)$")[0].fillna("ref").str.replace(r"[:_]\d+$", "", regex=True)
    print(df.drop(columns="id").groupby(recipe).agg(["mean", "min"]).round(5).to_string())
    checks = {f"mean cell cosine >= {MEAN_CELL_COSINE}": df["cell_cosine_mean"].mean() >= MEAN_CELL_COSINE,
              f"every CLS cosine >= {LOWEST_CLS_COSINE}": df["cls_cosine"].min() >= LOWEST_CLS_COSINE,
              f"every lowest cell cosine >= {LOWEST_CELL_COSINE}": df["cell_cosine_min"].min() >= LOWEST_CELL_COSINE,
              "no image missing in b": only_a == 0}
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    print(f"overall: mean cell cosine {df['cell_cosine_mean'].mean():.6f}, lowest CLS cosine "
          f"{df['cls_cosine'].min():.6f}, identical int8 values {df['same_int8'].mean():.4f}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
