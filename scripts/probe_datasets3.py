"""Third round of availability probes.

Usage: python scripts/probe_datasets3.py kaggle|tgif
"""
from pathlib import Path
import os
import struct
import sys
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = (10, 20)


def probe_kaggle() -> None:
    """Ask the official client for exactly one named file, with no login."""
    os.environ["KAGGLEHUB_CACHE"] = str(ROOT / "data" / "kagglehub_probe")
    import kagglehub
    from PIL import Image

    print("kagglehub", kagglehub.__version__, flush=True)
    rel = "test/coco/brushnet/image/coco_000000001584_brushnet_sd1-5_1_None.jpg"
    start = time.perf_counter()
    try:
        path = Path(kagglehub.dataset_download("giakop/sagi-d", path=rel))
    except Exception as exc:
        print(f"{type(exc).__name__}: {str(exc)[:600]}")
        return
    print(f"saved {path} is_file={path.is_file()} {time.perf_counter() - start:.1f}s")
    if path.is_file():
        with Image.open(path) as im:
            im.load()
            print(f"bytes={path.stat().st_size} image={im.size} {im.mode}")


def probe_tgif() -> None:
    """Print the first ZIP entries of each share. Reads at most 6 MB or 15 s per share, saves nothing."""
    for token in ("xEeAzrY7ES9KA8o", "KG48tLZZzifC5WE", "GDGewtTFcHccaNj"):
        print(f"=== {token}", flush=True)
        buf = bytearray()
        start = time.perf_counter()
        try:
            url = f"https://cloud.ilabt.imec.be/index.php/s/{token}/download"
            with requests.get(url, timeout=TIMEOUT, stream=True) as r:
                print(f"HTTP {r.status_code}")
                for chunk in r.iter_content(65536):
                    buf += chunk
                    if len(buf) >= 6_000_000 or time.perf_counter() - start > 15:
                        break
        except (requests.ConnectionError, requests.Timeout) as exc:
            print(f"{type(exc).__name__} after {len(buf)} bytes")
        took = time.perf_counter() - start
        print(f"read {len(buf) / 1e6:.1f}MB in {took:.1f}s = {len(buf) / 1e6 / max(took, 1e-6):.2f}MB/s")
        # A PK\x03\x04 match inside image data is possible, so only plausible headers are printed.
        pos, shown = 0, 0
        while shown < 12:
            pos = buf.find(b"PK\x03\x04", pos)
            if pos < 0 or pos + 30 > len(buf):
                break
            (_, version, flags, method, _, _, _, csize, _, nlen, _) = struct.unpack("<IHHHHHIIIHH", buf[pos:pos + 30])
            name = bytes(buf[pos + 30:pos + 30 + nlen])
            if version <= 63 and method in (0, 8) and 0 < nlen < 400 and len(name) == nlen:
                print(f"  {name.decode('utf-8', 'replace')} method={method} "
                      f"size_in_header={csize} size_after_data={bool(flags & 8)}")
                shown += 1
            pos += 4


if __name__ == "__main__":
    {"kaggle": probe_kaggle, "tgif": probe_tgif}[sys.argv[1]]()
