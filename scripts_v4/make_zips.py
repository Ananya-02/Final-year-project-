"""Build the zips for Google Drive (docs_v4/STEPS.md). Paths inside each zip are relative to the project root.

python scripts_v4/make_zips.py [train] [newtest] [smoke]       # default: all three

- ismlph_train.zip:   every image file that v3 training and validation use (data/v3/items_clean.parquet),
                      the images of v3's smoke store, and the item tables data/v3/*.parquet
- ismlph_newtest.zip: every image file of v3's new tests (data/v3/test_new.parquet), only for post-hoc tests
                      of the frozen v3 (attacks A1 to A4)
- ismlph_smoke.zip:   v3's CPU smoke features, for the CPU-against-GPU check

The fresh v4 test is never zipped here: it goes to Drive only after v4 is frozen. DISC21 is never included.
Each zip holds ZIP_CONTENTS.csv (path, bytes). After writing, every member is read back and checked (CRC),
and the SHA-256 of each zip goes to upload_drive/SHA256SUMS.txt.
"""
from pathlib import Path
import argparse
import hashlib
import io
import sys
import zipfile

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v4.extract import ids_in  # noqa: E402

OUT = ROOT / "upload_drive"
PATH_COLUMNS = ("ref_path", "query_path", "mask_path", "donor_path", "donor_mask")
FORBIDDEN = ("data/disc21",)


def files_of(items: pd.DataFrame) -> set[str]:
    return {p for c in PATH_COLUMNS if c in items for p in items[c] if isinstance(p, str) and p}


def train_files() -> list[str]:
    clean = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    every = pd.read_parquet(ROOT / "data" / "v3" / "items.parquet")
    smoke = every[every["image_id"].isin(ids_in(ROOT / "cache" / "v3" / "train_448_smoke"))]
    tables = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "data" / "v3").glob("*.parquet"))
    return sorted(files_of(clean) | files_of(smoke)) + tables


def newtest_files() -> list[str]:
    return sorted(files_of(pd.read_parquet(ROOT / "data" / "v3" / "test_new.parquet")))


def smoke_files() -> list[str]:
    return sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "cache" / "v3" / "train_448_smoke").iterdir()
                  if p.is_file())


ZIPS = {"train": ("ismlph_train.zip", train_files), "newtest": ("ismlph_newtest.zip", newtest_files),
        "smoke": ("ismlph_smoke.zip", smoke_files)}


def check_paths(paths: list[str]) -> None:
    bad = [p for p in paths if p.startswith(FORBIDDEN) or ".." in p or Path(p).is_absolute()]
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if bad or missing:
        raise SystemExit(f"stopped: {len(bad)} forbidden paths {bad[:3]}, {len(missing)} missing {missing[:3]}")


def build(name: str, paths: list[str]) -> Path:
    check_paths(paths)
    target, tmp = OUT / name, OUT / (name + ".tmp")
    sizes = [(p, (ROOT / p).stat().st_size) for p in paths]
    print(f"{name}: {len(paths)} files, {sum(s for _, s in sizes) / 1e9:.2f} GB", flush=True)
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:     # images are already compressed
        for n, (p, _) in enumerate(sizes, 1):
            z.write(ROOT / p, p)
            if n % 2000 == 0:
                print(f"  {n}/{len(sizes)}", flush=True)
        listing = io.StringIO()
        pd.DataFrame(sizes, columns=["path", "bytes"]).to_csv(listing, index=False)
        z.writestr("ZIP_CONTENTS.csv", listing.getvalue())
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        names = set(z.namelist())
    if bad or names != {p for p, _ in sizes} | {"ZIP_CONTENTS.csv"}:
        raise SystemExit(f"{name}: the check failed (bad member {bad})")
    tmp.replace(target)
    return target


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("which", nargs="*", default=list(ZIPS), choices=list(ZIPS))
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    sums = OUT / "SHA256SUMS.txt"
    lines = sums.read_text().splitlines() if sums.is_file() else []
    known = dict(line.strip().split("  ")[::-1] for line in lines if line.strip())
    for key in args.which:
        name, lister = ZIPS[key]
        path = build(name, lister())
        known[name] = sha256(path)
        print(f"DONE {name}: {path.stat().st_size / 1e9:.2f} GB, sha256 {known[name]}", flush=True)
    # LF line endings (write_text would write CRLF on Windows): sha256sum on Colab reads this file
    sums.write_bytes("".join(f"{h}  {n}\n" for n, h in sorted(known.items())).encode())


if __name__ == "__main__":
    main()
