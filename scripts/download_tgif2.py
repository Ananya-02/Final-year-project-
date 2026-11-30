"""TGIF2 test subset: FLUX.1 Fill spliced edits with object masks and random masks. External test only.

Archives are read as streams and never stored. Only the selected files are decoded, and they are saved
under names made here, so a name inside an archive cannot choose a path. Photos and edits are saved as
canonical lossless PNG. Masks keep their full size. The size before resizing is kept in files.csv.

An archive that stops halfway is read again from the start (the server has no partial downloads), but
files that are already saved are kept. Finished archives are skipped. Licence: CC BY-SA 4.0.
"""
from pathlib import Path, PurePosixPath
import csv
import io
import os
import re
import sys
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.sources import coco_id  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

BASE = "https://cloud.ilabt.imec.be/index.php/s/{}/download"
TGIF, FLUX, RANDOM = "xEeAzrY7ES9KA8o", "KG48tLZZzifC5WE", "GDGewtTFcHccaNj"
# key, share, folder, archive. Masks come first: the list of photos is chosen from them.
ARCHIVES = [
    ("mask_object", TGIF, "masks", "masks_testing.tar.gz"),
    ("mask_random", RANDOM, "masks-flux", "masks-flux_testing.tar.gz"),
    ("orig", FLUX, "orig-flux", "orig-flux_testing.tar.gz"),
    ("edit_random", RANDOM, "flux1filldev-sp", "flux1filldev-sp_testing.tar.gz"),
    ("edit_object", FLUX, "flux1filldev-sp", "flux1filldev-sp_testing.tar.gz"),
]
PATTERNS = {
    "mask_object": re.compile(r"^(\d+)_mask_(bbox|segm)\.png_ps_mask\.png$"),
    "mask_random": re.compile(r"^(\d+)_mask_(random)\.png$"),
    "orig": re.compile(r"^(\d+)_(orig)\.png$"),
    "edit_object": re.compile(r"^(\d+)_mask_(bbox|segm)\.png_ps_mask\.png_flux1filldev_([012])\.png$"),
    "edit_random": re.compile(r"^(\d+)_mask_(random)\.png_spliced_flux1filldev_([012])\.png$"),
}
MAX_MEMBER_BYTES = 50_000_000
MASK_TYPES = ("segm", "bbox", "random")


def parse(key: str, member_name: str) -> tuple[str, str] | None:
    """(photo id, file name to save) for a wanted member, otherwise None."""
    m = PATTERNS[key].match(PurePosixPath(member_name).name)
    if not m:
        return None
    photo = str(int(m.group(1)))
    if key == "orig":
        return photo, f"{photo}_orig.png"
    if key.startswith("mask"):
        return photo, f"{photo}_{m.group(2)}_mask.png"
    return photo, f"{photo}_{m.group(2)}_{m.group(3)}.png"


def choose_photos(ids: set[str], count: int, seed: int) -> set[str]:
    ordered = sorted(ids, key=int)
    return {ordered[i] for i in np.random.default_rng(seed).permutation(len(ordered))[:count]}


def save_image(img: Image.Image, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    img.save(tmp, "PNG")
    os.replace(tmp, path)


def read_archive(fileobj, key: str, out: Path, photos: set[str] | None, sizes: dict[str, tuple]) -> int:
    """Save the wanted members of one .tar.gz stream. photos=None keeps every photo (used for masks)."""
    saved = 0
    with tarfile.open(fileobj=fileobj, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile() or member.size > MAX_MEMBER_BYTES:
                continue
            wanted = parse(key, member.name)
            if wanted is None or (photos is not None and wanted[0] not in photos):
                continue
            target = out / wanted[1]
            if target.is_file() and wanted[1] in sizes:
                continue
            with Image.open(io.BytesIO(tar.extractfile(member).read())) as im:
                im.load()
                sizes[wanted[1]] = im.size
                save_image(im.convert("L") if key.startswith("mask") else canonical(im), target)
            saved += 1
            if saved % 200 == 0:
                print(f"  {key}: {saved} files saved", flush=True)
    return saved


def load_sizes(path: Path) -> dict[str, tuple]:
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    return {r.file: (r.width, r.height) for r in df.itertuples()}


def save_sizes(sizes: dict[str, tuple], path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "width", "height"])
        writer.writerows([name, w, h] for name, (w, h) in sorted(sizes.items()))
    os.replace(tmp, path)


def outside_difference(a: Image.Image, b: Image.Image, mask: np.ndarray) -> float:
    """Mean absolute difference (0-255) well outside the mask, at 128x128. NaN if too little is left."""
    size = (128, 128)
    soft = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX)
    keep = np.asarray(soft) < 4
    if keep.mean() <= 0.05:
        return float("nan")
    x, y = (np.asarray(im.convert("RGB").resize(size, Image.Resampling.BOX), dtype=np.float32) for im in (a, b))
    return float(np.abs(x - y)[keep].mean())


def build_pairs(files: Path, photos: set[str], sizes: dict[str, tuple]) -> pd.DataFrame:
    """One row per complete edit. Different sizes are left out. Control: another photo of the same size."""
    ordered = sorted(photos, key=int)
    rows, reasons = [], {"missing file": 0, "size differs": 0}
    for photo in ordered:
        for mask_type in MASK_TYPES:
            for var in range(3):
                names = (f"{photo}_orig.png", f"{photo}_{mask_type}_{var}.png", f"{photo}_{mask_type}_mask.png")
                if not all((files / n).is_file() and n in sizes for n in names):
                    reasons["missing file"] += 1
                elif len({sizes[n] for n in names}) != 1:
                    reasons["size differs"] += 1
                else:
                    w, h = sizes[names[0]]
                    rows.append({"name": names[1][:-4], "source_id": coco_id(photo), "photo": photo,
                                 "mask_type": mask_type, "variation": var, "ref": names[0],
                                 "query": names[1], "mask": names[2], "width": w, "height": h})
    print(f"complete edits={len(rows)} left out={reasons}", flush=True)
    for i, row in enumerate(rows):
        mask = load_mask(files / row["mask"], "white")
        with Image.open(files / row["ref"]) as ref, Image.open(files / row["query"]) as query:
            row["outside_diff"] = outside_difference(ref, query, mask)
            other = rows[(i + len(rows) // 2) % len(rows)]
            with Image.open(files / other["ref"]) as wrong:
                row["control_diff"] = outside_difference(wrong, query, mask)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    base = ROOT / cfg["paths"]["data"] / "tgif2"
    files = base / "files"
    files.mkdir(parents=True, exist_ok=True)
    sizes = load_sizes(base / "files.csv")
    photos: set[str] | None = None

    for key, token, folder, name in ARCHIVES:
        if not key.startswith("mask") and photos is None:
            ids = {n.split("_")[0] for n in sizes if n.endswith("_random_mask.png")}
            ids &= {n.split("_")[0] for n in sizes if n.endswith("_segm_mask.png")}
            ids &= {n.split("_")[0] for n in sizes if n.endswith("_bbox_mask.png")}
            photos = choose_photos(ids, cfg["tgif2"]["photos"], cfg["seed"])
            print(f"photos with all three masks={len(ids)} chosen={len(photos)}", flush=True)
        done = base / f"{key}.done"
        if done.is_file():
            print(f"{key}: already finished", flush=True)
            continue
        for attempt in range(1, 4):
            start = time.perf_counter()
            try:
                with requests.get(BASE.format(token), params={"path": f"/{folder}", "files": name},
                                  timeout=(10, 120), stream=True) as r:
                    r.raise_for_status()
                    size = int(r.headers.get("content-length", 0)) / 1e9
                    print(f"{key}: reading {folder}/{name} ({size:.2f}GB)", flush=True)
                    saved = read_archive(r.raw, key, files, photos, sizes)
                save_sizes(sizes, base / "files.csv")
                done.write_text("ok", encoding="utf-8")
                print(f"{key}: finished, saved {saved}, {(time.perf_counter() - start) / 60:.1f} min", flush=True)
                break
            except (requests.RequestException, tarfile.TarError, OSError, EOFError) as exc:
                save_sizes(sizes, base / "files.csv")
                status = getattr(getattr(exc, "response", None), "status_code", None)
                print(f"{key}: attempt {attempt}/3 failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                if status in (401, 403, 404) or attempt == 3:
                    raise SystemExit(f"stopped at {key}. Rerun to resume.")
                time.sleep(20 * attempt)

    pairs = build_pairs(files, photos, sizes)
    pairs.to_csv(base / "pairs.csv", index=False)
    print("\ndifference outside the mask (0-255), real pair against a different photo:")
    print(pairs[["outside_diff", "control_diff"]].describe(percentiles=[.05, .5, .95, .99]).round(2).to_string())
    print("edits per mask type:", pairs["mask_type"].value_counts().to_dict())
    print("edits per photo:", pairs.groupby("photo").size().value_counts().sort_index().to_dict())
    print(f"DONE pairs={len(pairs)} photos={pairs['photo'].nunique()} "
          f"{sum(f.stat().st_size for f in files.glob('*.png')) / 1e9:.2f}GB")
    print("No cut-off is applied to outside_diff here. Compare the two columns before using the pairs.")


if __name__ == "__main__":
    main()
