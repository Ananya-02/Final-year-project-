"""Resumable, capped SAGI-D download through the official kagglehub client (no login).

python scripts/download_sagid.py --smoke 20   # 20 edits, then size checks and an estimate
python scripts/download_sagid.py              # the full capped subset; rerun to resume
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import sys
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

CFG = load_config()
SAGID = CFG["sagid"]
BASE = ROOT / CFG["paths"]["data"] / "sagi_d"
os.environ["KAGGLEHUB_CACHE"] = str(BASE / "raw")
os.environ["KAGGLEHUB_VERBOSITY"] = "error"  # no per-file lines in the log
import kagglehub  # noqa: E402  (reads KAGGLEHUB_CACHE)

COLS = ("img_path", "mask_path", "src_path")
FILES_ROOT = BASE / "raw" / "datasets" / SAGID["handle"]


def rel(path: str) -> str:
    """'sagid\\train\\...' in the index -> 'train/...' on Kaggle."""
    return path.replace("\\", "/").split("/", 1)[1]


def select(df: pd.DataFrame) -> pd.DataFrame:
    """Pick whole source groups per official split, multi-edit sources first."""
    rng = np.random.default_rng(CFG["seed"])
    df = df.assign(n_variants=df.groupby("src_path")["img_path"].transform("size"))
    parts = []
    for split, cap in SAGID["caps"].items():
        pool = df[df["split"] == split]
        multi = pool[pool["n_variants"] >= 2]
        single = pool[pool["n_variants"] == 1]
        taken = 0
        for group, budget in ((multi, round(cap * SAGID["multi_variant_share"])), (single, None)):
            budget = cap - taken if budget is None else budget
            sources = np.sort(group["src_path"].unique())
            rng.shuffle(sources)
            sizes = group.groupby("src_path").size().reindex(sources).to_numpy()
            keep = sources[np.cumsum(sizes) <= budget]   # never cuts a source group in half
            chosen = group[group["src_path"].isin(keep)]
            taken += len(chosen)
            parts.append(chosen)
    return pd.concat(parts).sample(frac=1, random_state=CFG["seed"]).reset_index(drop=True)


class Downloader:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.failed: list[tuple[str, str]] = []
        self.consecutive = self.done = self.skipped = self.new_bytes = 0
        raw = BASE / "raw"
        self.existing_bytes = sum(f.stat().st_size for f in raw.rglob("*") if f.is_file()) if raw.exists() else 0
        self.limit_bytes = SAGID["max_total_gb"] * 1e9
        self.hit_size_limit = False
        print(f"already on disk: {self.existing_bytes / 1e9:.2f}GB, limit {SAGID['max_total_gb']}GB", flush=True)
        self.start = time.perf_counter()

    def fetch(self, path: str) -> None:
        target = FILES_ROOT / path
        if target.is_file() and target.stat().st_size > 0:
            with self.lock:
                self.skipped += 1
            return
        if self.stop.is_set():
            return
        error = None
        for attempt in range(3):
            try:
                size = Path(kagglehub.dataset_download(SAGID["handle"], path=path)).stat().st_size
                with self.lock:
                    self.done += 1
                    self.consecutive = 0
                    self.new_bytes += size
                    if self.existing_bytes + self.new_bytes >= self.limit_bytes and not self.stop.is_set():
                        # files already in flight may still finish, so the total can pass the limit slightly
                        print(f"STOPPING: reached the {SAGID['max_total_gb']}GB limit", flush=True)
                        self.hit_size_limit = True
                        self.stop.set()
                    if self.done % 100 == 0:
                        took = time.perf_counter() - self.start
                        print(f"new={self.done} skipped={self.skipped} failed={len(self.failed)} "
                              f"{self.new_bytes / 1e9:.2f}GB {self.done / took:.2f} files/s", flush=True)
                return
            except Exception as exc:  # recorded below, never hidden
                error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403, 404):  # refused or missing: retrying will not help
                    break
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
        with self.lock:
            self.failed.append((path, f"{type(error).__name__}: {str(error)[:200]}"))
            self.consecutive += 1
            if self.consecutive >= SAGID["max_consecutive_failures"] and not self.stop.is_set():
                print(f"STOPPING after {self.consecutive} failures in a row: {self.failed[-1]}", flush=True)
                self.stop.set()

    def run(self, paths: list[str]) -> None:
        with ThreadPoolExecutor(SAGID["workers"]) as pool:
            list(pool.map(self.fetch, paths))


def check(rows: pd.DataFrame) -> None:
    """Do the edit, the mask and the original open, and do their sizes match?"""
    from PIL import Image

    out = []
    for _, row in rows.iterrows():
        files = [FILES_ROOT / rel(row[c]) for c in COLS]
        if not all(f.is_file() for f in files):
            continue
        edit, mask, src = (Image.open(f) for f in files)
        m = np.asarray(mask.convert("L")) > 127
        out.append({"type": row["type"], "edit": edit.size, "mask": mask.size, "src": src.size,
                    "all_same": edit.size == mask.size == src.size, "mask_white": round(float(m.mean()), 3),
                    "MB": round(sum(f.stat().st_size for f in files) / 1e6, 2)})
    res = pd.DataFrame(out)
    print(f"\ncomplete triplets: {len(res)} of {len(rows)}")
    if len(res):
        print(res.to_string())
        print(f"all three sizes match: {int(res['all_same'].sum())} of {len(res)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()

    selection = select(pd.read_csv(BASE / "sagid.csv"))
    selection.to_csv(BASE / "selection.csv", index=False)
    print(selection.groupby("split").agg(edits=("img_path", "size"), sources=("src_path", "nunique"),
                                         multi_edits=("n_variants", lambda s: int((s >= 2).sum()))))
    total_files = len({rel(p) for c in COLS for p in selection[c]})
    rows = selection.head(args.smoke) if args.smoke else selection
    paths = list(dict.fromkeys(rel(p) for _, r in rows.iterrows() for p in (r[c] for c in COLS)))
    print(f"unique files: {len(paths)} now, {total_files} in the full subset", flush=True)

    dl = Downloader()
    dl.run(paths)
    took = time.perf_counter() - dl.start
    print(f"DONE new={dl.done} skipped={dl.skipped} failed={len(dl.failed)} stopped={dl.stop.is_set()} "
          f"size_limit={dl.hit_size_limit} "
          f"{dl.new_bytes / 1e6:.1f}MB {took:.1f}s")
    for item in dl.failed[:10]:
        print("  failed:", item)
    if dl.failed:
        pd.DataFrame(dl.failed, columns=["path", "error"]).to_csv(BASE / "failed.csv", index=False)
    if args.smoke:
        check(rows)
        if dl.done:
            gb = dl.new_bytes / dl.done * total_files / 1e9
            print(f"\nESTIMATE for the full subset, from {dl.done} files: {gb:.1f}GB, "
                  f"{took / dl.done * total_files / 3600:.2f}h (limit {SAGID['max_total_gb']}GB, 6h)")
    sys.exit(1 if dl.stop.is_set() else 0)


if __name__ == "__main__":
    main()
