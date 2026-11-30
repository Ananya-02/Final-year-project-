"""Can single archives be fetched through the ordinary public TGIF share link? Reads a few bytes only.

Paths marked 'seen' were in the ZIP listings. The others follow the same naming pattern and are guesses.
"""
import io

import pandas as pd
import requests

TIMEOUT = (10, 45)
BASE = "https://cloud.ilabt.imec.be/index.php/s/{}/download"
RAW = "https://raw.githubusercontent.com/IDLabMedia/tgif-dataset/main/{}"
TGIF, FLUX, RANDOM = "xEeAzrY7ES9KA8o", "KG48tLZZzifC5WE", "GDGewtTFcHccaNj"

FILES = [
    (TGIF, "orig", "orig_training.tar.gz", "seen"),
    (TGIF, "orig", "orig_testing.tar.gz", "guess"),
    (TGIF, "masks", "masks_testing.tar.gz", "guess"),
    (FLUX, "flux1filldev-fr", "flux1filldev-fr_testing.tar.gz", "seen"),
    (FLUX, "flux1filldev-sp", "flux1filldev-sp_testing.tar.gz", "guess"),
    (FLUX, "original-flux", "original-flux_testing.tar.gz", "guess"),
    (FLUX, "orig-flux", "orig-flux_testing.tar.gz", "guess"),
    (FLUX, "masks-flux", "masks-flux_testing.tar.gz", "guess"),
    (RANDOM, "metadata", "flux1dev_testing.csv", "seen"),
    (RANDOM, "masks-flux", "masks-flux_testing.tar.gz", "guess"),
    (RANDOM, "flux1filldev-sp", "flux1filldev-sp_testing.tar.gz", "guess"),
]


def probe(token: str, folder: str, name: str, origin: str) -> None:
    label = f"{origin:5} {folder}/{name}"
    try:
        with requests.get(BASE.format(token), params={"path": f"/{folder}", "files": name},
                          timeout=TIMEOUT, stream=True) as r:
            head = next(r.iter_content(16), b"")
            size = r.headers.get("content-length")
            size = f"{int(size) / 1e9:.2f}GB" if size else "size not given"
            kind = ("gzip" if head[:2] == b"\x1f\x8b" else "zip" if head[:2] == b"PK" else
                    "html" if head.lstrip()[:1] == b"<" else "other")
            print(f"{label}: HTTP {r.status_code} {kind} {size} ranges={r.headers.get('accept-ranges')}",
                  flush=True)
    except requests.RequestException as exc:
        print(f"{label}: {type(exc).__name__}", flush=True)


def show_metadata(path: str) -> None:
    try:
        r = requests.get(RAW.format(path), timeout=TIMEOUT)
        if not r.ok:
            print(f"{path}: HTTP {r.status_code}")
            return
        df = pd.read_csv(io.StringIO(r.text))
        print(f"\n{path}: {len(df)} rows, columns {list(df.columns)}")
        for key, value in df.iloc[0].items():
            print(f"   {key} = {str(value)[:110]}")
    except (requests.RequestException, ValueError) as exc:
        print(f"{path}: {type(exc).__name__}: {str(exc)[:120]}")


if __name__ == "__main__":
    for item in FILES:
        probe(*item)
    for csv in ("metadata-flux/flux1filldev_testing.csv", "metadata-flux/orig-flux_testing.csv"):
        show_metadata(csv)
