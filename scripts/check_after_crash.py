"""After an unexpected stop: find half-written SAGI-D images, so that they are downloaded again.

python scripts/check_after_crash.py --minutes 30   # images written in the last 30 minutes before the stop
python scripts/check_after_crash.py                # every image (slower)

The downloader skips every file that is not empty, so a half-written image would count as finished.
Damaged files are moved to data/sagi_d/damaged and are not deleted. Do not run this during a download.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def is_damaged(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.load()
        return False
    except (OSError, SyntaxError, ValueError):   # what Pillow raises for broken files
        return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0, help="0 checks every image")
    args = ap.parse_args()
    cfg = load_config()
    base = ROOT / cfg["paths"]["data"] / "sagi_d"
    root = base / "raw" / "datasets" / cfg["sagid"]["handle"]
    files = [p for p in root.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and p.is_file()]
    if not files:
        raise SystemExit("no images were found")
    if args.minutes:
        newest = max(p.stat().st_mtime for p in files)
        chosen = [p for p in files if p.stat().st_mtime >= newest - args.minutes * 60]
    else:
        chosen = files
    with ThreadPoolExecutor(4) as pool:
        damaged = [p for p, bad in zip(chosen, pool.map(is_damaged, chosen)) if bad]
    print(f"images={len(files)} checked={len(chosen)} damaged={len(damaged)}")
    for p in damaged:
        rel = p.relative_to(root)
        target = base / "damaged" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        p.replace(target)
        print(f"  moved: {rel.as_posix()} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
