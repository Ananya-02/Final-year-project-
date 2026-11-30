"""Second round of availability probes: URL forms, the plain share link, full key comparison.

Usage: python scripts/probe_datasets2.py sagid|tgif|opensdi
"""
from pathlib import Path
from urllib.parse import quote
import io
import sys
import time

import requests
from PIL import Image

TIMEOUT = (10, 20)
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/giakop/sagi-d/"


def get_with_retry(url: str, tries: int = 2, **kwargs):
    """Retry connection problems only. HTTP error codes are returned to the caller as they are."""
    for attempt in range(1, tries + 1):
        try:
            return requests.get(url, timeout=TIMEOUT, **kwargs)
        except (requests.ConnectionError, requests.Timeout) as exc:
            print(f"  attempt {attempt}/{tries}: {type(exc).__name__}", flush=True)
            if attempt < tries:
                time.sleep(2)
    return None


def probe_sagid() -> None:
    paths = {
        "from Kaggle file list": "test/coco/brushnet/image/coco_000000001584_brushnet_sd1-5_1_None.jpg",
        "from CSV (404 before)": "train/raise/powerpaint/image/raise_rc25e858bt_Q83_powerpaint_realisticvision_1_Blended.jpg",
    }
    for label, rel in paths.items():
        for form, safe in (("plain slashes", "/"), ("%2F slashes", "")):
            r = get_with_retry(KAGGLE + quote(rel, safe=safe))
            if r is None:
                print(f"{label} | {form}: no connection", flush=True)
                continue
            line = f"{label} | {form}: HTTP {r.status_code} {r.headers.get('content-type')} {len(r.content)} bytes"
            if r.ok:
                try:
                    im = Image.open(io.BytesIO(r.content))
                    im.load()
                    line += f" image={im.size}"
                except Exception as exc:
                    line += f" not an image ({type(exc).__name__}) first bytes={r.content[:4]!r}"
            print(line, flush=True)


def probe_tgif() -> None:
    for token in ("xEeAzrY7ES9KA8o", "KG48tLZZzifC5WE", "GDGewtTFcHccaNj"):
        # the plain public share link; read the first bytes only, then close the connection
        r = get_with_retry(f"https://cloud.ilabt.imec.be/index.php/s/{token}/download", tries=1, stream=True)
        if r is None:
            print(f"{token}: no connection", flush=True)
            continue
        with r:
            head = next(r.iter_content(64), b"")
            print(f"{token}: HTTP {r.status_code} {r.headers.get('content-type')} "
                  f"length={r.headers.get('content-length')} "
                  f"disposition={r.headers.get('content-disposition')} first bytes={head[:8]!r}", flush=True)


def probe_opensdi() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob("datasets/nebula/OpenSDI_test/data/flux-*.parquet"))
    print(f"flux parquet files: {len(files)}", flush=True)
    ids = {}
    start = time.perf_counter()
    for i, name in enumerate(files, 1):
        with fs.open(name, "rb", block_size=2**16) as f:
            keys = pq.ParquetFile(f).read(columns=["key"])["key"].to_pylist()
        for key in keys:
            group, _, stem = key.rpartition("/")
            ids.setdefault(group, set()).add(Path(stem).stem)
        print(f"  {i}/{len(files)} rows={len(keys)} {time.perf_counter() - start:.0f}s", flush=True)
    for group, values in sorted(ids.items()):
        print(f"{group}: {len(values)} ids")
    fake, real = ids.get("partial/flux/fake", set()), ids.get("partial/flux/real", set())
    print(f"partial ids in both fake and real: {len(fake & real)}")


if __name__ == "__main__":
    {"sagid": probe_sagid, "tgif": probe_tgif, "opensdi": probe_opensdi}[sys.argv[1]]()
