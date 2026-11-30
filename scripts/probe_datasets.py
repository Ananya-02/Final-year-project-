"""Small availability probes (a few files only). Every request has a short timeout.

Usage: python scripts/probe_datasets.py sagid|tgif|opensdi
"""
from pathlib import Path
from urllib.parse import quote
import io
import sys
import time

import pandas as pd
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = (10, 30)


def probe_sagid() -> None:
    df = pd.read_csv(ROOT / "data" / "sagi_d" / "sagid.csv")
    counts = df.groupby("src_path")["img_path"].transform("size")
    row = df[(df["split"] == "train") & (counts >= 3)].iloc[0]
    print(f"type={row['type']} model={row['inpainting_model']} prompt={row['prompt']!r}")
    for col in ("img_path", "mask_path", "src_path"):
        # the index paths start with 'sagid\'; the Kaggle listing starts at the split folder
        rel = row[col].replace("\\", "/").split("/", 1)[1]
        url = "https://www.kaggle.com/api/v1/datasets/download/giakop/sagi-d/" + quote(rel, safe="/")
        start = time.perf_counter()
        r = requests.get(url, timeout=TIMEOUT)
        line = (f"{col}: HTTP {r.status_code} {r.headers.get('content-type')} "
                f"{len(r.content) / 1e6:.2f}MB {time.perf_counter() - start:.1f}s")
        if r.ok:
            try:
                im = Image.open(io.BytesIO(r.content))
                im.load()
                line += f" image={im.size} {im.mode}"
            except Exception as exc:
                line += f" not an image ({type(exc).__name__}); first bytes={r.content[:4]!r}"
        print(line + f"  {rel}", flush=True)


def probe_tgif() -> None:
    for folder in ("metadata", "metadata-flux", "metadata-random"):
        r = requests.get(f"https://api.github.com/repos/IDLabMedia/tgif-dataset/contents/{folder}", timeout=TIMEOUT)
        names = [f"{x['name']} ({x['size'] // 1024}KB)" for x in r.json()] if r.ok else r.status_code
        print(f"{folder}: {names}", flush=True)
    # the ordinary public share download link; read only the first bytes, then close
    url = "https://cloud.ilabt.imec.be/index.php/s/xEeAzrY7ES9KA8o/download"
    with requests.get(url, params={"path": "/original", "files": "testing"}, timeout=TIMEOUT, stream=True) as r:
        head = next(r.iter_content(64), b"")
        print(f"public download link: HTTP {r.status_code} {r.headers.get('content-type')} "
              f"length={r.headers.get('content-length')} first bytes={head[:16]!r}")


def probe_opensdi() -> None:
    ids = {"fake": set(), "real": set()}
    for offset in (10000, 10100, 15000, 15100):
        r = requests.get("https://datasets-server.huggingface.co/rows", timeout=TIMEOUT, params={
            "dataset": "nebula/OpenSDI_test", "config": "default", "split": "flux",
            "offset": offset, "length": 100})
        if not r.ok:
            print(f"offset {offset}: HTTP {r.status_code}", flush=True)
            continue
        for item in r.json()["rows"]:
            key = item["row"]["key"]
            if key.startswith("partial/"):
                ids["fake" if "/fake/" in key else "real"].add(Path(key).stem)
    print(f"partial fake ids={len(ids['fake'])} real ids={len(ids['real'])} "
          f"in both={len(ids['fake'] & ids['real'])}")
    print("fake sample:", sorted(ids["fake"])[:5])
    print("real sample:", sorted(ids["real"])[:5])
    print("note: a small sample; no overlap here would not prove there are no pairs")


if __name__ == "__main__":
    {"sagid": probe_sagid, "tgif": probe_tgif, "opensdi": probe_opensdi}[sys.argv[1]]()
