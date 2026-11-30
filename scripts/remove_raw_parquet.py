"""Remove the MagicBrush and OpenSDI parquet downloads after every extracted image has been verified.

python scripts/remove_raw_parquet.py            # verify only, nothing is removed
python scripts/remove_raw_parquet.py --delete   # verify, then remove

Each dataset is handled separately. Every image named in its pairs.csv must exist and decode fully.
Only files matching the two patterns below are removed. They can be downloaded again with
download_magicbrush.py and check_opensdi_pairs.py.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

# dataset: (expected pairs, image columns, folder of the images, parquet pattern, parquet files)
DATASETS = {
    "magicbrush": (1053, ("source_img", "mask_img", "target_img"), "files", "test-*.parquet", 6),
    "opensdi": (423, ("real", "fake", "mask"), "", "flux-*.parquet", 7),
}


def problem(path: Path) -> str:
    try:
        with Image.open(path) as im:
            im.load()
        return ""
    except OSError as exc:
        return f"{path.name}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    data = ROOT / load_config()["paths"]["data"]
    all_ok = True
    for name, (expected, columns, folder, pattern, n_parquet) in DATASETS.items():
        base = data / name
        pairs = pd.read_csv(base / "pairs.csv", dtype=str)
        images = [base / folder / v for c in columns for v in pairs[c]]
        with ThreadPoolExecutor(4) as pool:
            problems = [p for p in pool.map(problem, images) if p]
        parquet = sorted((base / "data").glob(pattern))
        size = sum(p.stat().st_size for p in parquet) / 1e9
        ok = len(pairs) == expected and not problems and len(parquet) in (0, n_parquet)
        all_ok &= ok
        print(f"{name}: pairs={len(pairs)}/{expected} images={len(images)} problems={len(problems)} "
              f"parquet={len(parquet)} ({size:.2f}GB) -> {'verified' if ok else 'NOT VERIFIED, kept'}")
        for line in problems[:5]:
            print("  ", line)
        if ok and args.delete:
            for p in parquet:
                p.unlink()
            print(f"   removed {len(parquet)} parquet files")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
