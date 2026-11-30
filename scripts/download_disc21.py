"""Download a capped random sample of DISC21 reference images (distractors, test only). Resumable.

LICENCE NOT VERIFIED: the licence link on the official dataset page returns 404. See DECISIONS.md.
The images stay on this PC. They are never used for training and never shown in figures or reports.

Only the selected images are read from the official ZIP. After the first 20 new images the script
estimates time and size, and stops if either one is over the limit.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import io
import os
import sys
import threading
import time
import zipfile

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.remote_zip import open_remote  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

TRIAL = 20
local = threading.local()


def image_members(names: list[str]) -> dict[str, str]:
    """Plain file name -> member name. Only the file name is kept, so a path cannot leave the folder."""
    out: dict[str, str] = {}
    for name in names:
        base = PurePosixPath(name.replace("\\", "/")).name
        if not base.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        if base in out:
            raise ValueError(f"two members share the file name {base}")
        out[base] = name
    return out


def select(members: dict[str, str], count: int, seed: int) -> list[str]:
    """Random file names that do not depend on the order inside the ZIP."""
    names = sorted(members)
    picked = np.random.default_rng(seed).permutation(len(names))[:count]
    return [names[i] for i in picked]


def estimate_problem(seconds: float, size: int, done: int, total: int, max_hours: float,
                     max_gb: float) -> str:
    """Empty when the full job fits the limits."""
    hours, gb = seconds / done * total / 3600, size / done * total / 1e9
    print(f"ESTIMATE from {done} images for {total}: {hours:.2f}h (limit {max_hours}h), "
          f"{gb:.2f}GB (limit {max_gb}GB)", flush=True)
    return "over the limit" if hours > max_hours or gb > max_gb else ""


def fetch(url: str, name: str, member: str, out: Path) -> int:
    """Returns the number of bytes written. zipfile checks each member's CRC."""
    if not hasattr(local, "zip"):   # one connection per thread
        local.zip = zipfile.ZipFile(open_remote(url))
    data = local.zip.read(member)
    with Image.open(io.BytesIO(data)) as im:
        im.load()
    tmp = out / f"{name}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, out / name)
    return len(data)


def main() -> None:
    cfg = load_config()
    disc = cfg["disc21"]
    out = ROOT / cfg["paths"]["data"] / "disc21" / "images"
    out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    with zipfile.ZipFile(open_remote(disc["url"])) as z:
        members = image_members(z.namelist())
    chosen = select(members, disc["count"], cfg["seed"])
    todo = [n for n in chosen if not (out / n).is_file()]
    print(f"images in the ZIP={len(members)} chosen={len(chosen)} already here={len(chosen) - len(todo)} "
          f"list read in {time.perf_counter() - start:.1f}s", flush=True)

    failed: list[str] = []
    size = done = 0

    def job(name: str) -> int:
        try:
            return fetch(disc["url"], name, members[name], out)
        except PermissionError:      # the server refused a range request: stop everything
            raise
        except Exception as exc:     # recorded below, and tried again on the next run
            failed.append(f"{name}: {type(exc).__name__}: {exc}")
            return 0

    start = time.perf_counter()
    with ThreadPoolExecutor(disc["workers"]) as pool:
        chunks = [todo[:TRIAL]] + [todo[s:s + 100] for s in range(TRIAL, len(todo), 100)]
        for number, chunk in enumerate(c for c in chunks if c):
            sizes = list(pool.map(job, chunk))
            size += sum(sizes)
            done += sum(1 for v in sizes if v)
            took = time.perf_counter() - start
            print(f"new {done}/{len(todo)} failed={len(failed)} {size / 1e6:.0f}MB "
                  f"{done / took:.2f} images/s", flush=True)
            if not done:
                raise SystemExit(f"nothing could be downloaded, for example {failed[:1]}")
            if number == 0 and len(todo) > TRIAL:
                problem = estimate_problem(took, size, done, len(todo), disc["max_hours"], disc["max_gb"])
                if problem:
                    raise SystemExit(f"stopped: the estimate is {problem}")
            if len(failed) > 50:
                raise SystemExit(f"stopped after {len(failed)} failures, for example {failed[-1]}")

    have = sum((out / n).is_file() for n in chosen)
    total = sum((out / n).stat().st_size for n in chosen if (out / n).is_file())
    print(f"DONE {have}/{len(chosen)} images, {total / 1e9:.2f}GB, failed={len(failed)}")
    for line in failed[:5]:
        print("  failed:", line)
    sys.exit(0 if have == len(chosen) else 1)


if __name__ == "__main__":
    main()
