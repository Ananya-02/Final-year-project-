"""Make two VAE copies of every SAGI-D source photo: the full image, and spliced into one edit mask.

python scripts/make_harmless.py            # the photos that are on disk now
python scripts/make_harmless.py --follow   # keep going until the whole subset has arrived and is done

Finished photos are skipped, so it can be rerun. The mask comes from the first edit of the photo in
alphabetical order, so the choice does not depend on what has been downloaded so far.
"""
from pathlib import Path
import argparse
import os
import sys
import time

import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.vae_regen import VaeRoundTrip, splice  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

WAIT_SECONDS = 120
MAX_IDLE_SECONDS = 3600   # --follow gives up if nothing new can be made for this long
MIN_FREE_GB = 1.5


def plan(selection: pd.DataFrame, files_root: Path, out: Path) -> list[dict]:
    """One job per source photo."""
    def local(path: str) -> Path:
        return files_root / path.replace("\\", "/").split("/", 1)[1]

    first = selection.sort_values("img_path").drop_duplicates("src_path")
    jobs = []
    for row in first.itertuples():
        ref = local(row.src_path)
        jobs.append({"ref": ref, "mask": local(row.mask_path),
                     "full": out / "full" / f"{ref.stem}.png",
                     "spliced": out / "spliced" / f"{ref.stem}.png"})
    if len({j["full"] for j in jobs}) != len(jobs):
        raise ValueError("two source photos have the same file name")
    return jobs


def is_done(job: dict) -> bool:
    return job["full"].is_file() and job["spliced"].is_file()


def is_ready(job: dict) -> bool:
    return job["ref"].is_file() and job["mask"].is_file()


def save_png(img: Image.Image, path: Path) -> None:
    """Write through a temporary file, so a crash cannot leave half an image under the final name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    img.save(tmp, "PNG")
    os.replace(tmp, path)


def make(job: dict, roundtrip) -> None:
    with Image.open(job["ref"]) as im:
        ref = canonical(im)
    mask = load_mask(job["mask"], "white")
    regen = roundtrip(ref)
    save_png(regen, job["full"])
    save_png(splice(ref, regen, mask), job["spliced"])


def run_pass(jobs: list[dict], roundtrip, log_every: int = 25) -> tuple[int, list[str]]:
    """Make everything that can be made now. Unreadable files are reported and tried again next pass."""
    todo = [j for j in jobs if not is_done(j) and is_ready(j)]
    made, problems, start = 0, [], time.perf_counter()
    for job in todo:
        if psutil.virtual_memory().available / 1e9 < MIN_FREE_GB:
            raise SystemExit(f"stopped: less than {MIN_FREE_GB}GB RAM is free. Rerun to resume.")
        try:
            make(job, roundtrip)
            made += 1
        except OSError as exc:
            problems.append(f"{job['ref'].name}: {exc}")
            continue
        if made % log_every == 0:
            finished = sum(map(is_done, jobs))
            print(f"photos done {finished}/{len(jobs)}, "
                  f"{(time.perf_counter() - start) / made:.1f}s per photo in this pass", flush=True)
    return made, problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--follow", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    data = ROOT / cfg["paths"]["data"]
    jobs = plan(pd.read_csv(data / "sagi_d" / "selection.csv"),
                data / "sagi_d" / "raw" / "datasets" / cfg["sagid"]["handle"], data / "harmless")
    print(f"photos={len(jobs)} already done={sum(map(is_done, jobs))} "
          f"ready now={sum(is_ready(j) and not is_done(j) for j in jobs)}", flush=True)
    vae = VaeRoundTrip(cfg["harmless"]["vae"])

    last_progress = time.monotonic()
    while True:
        made, problems = run_pass(jobs, vae)
        finished = sum(map(is_done, jobs))
        if made:
            last_progress = time.monotonic()
            print(f"pass finished: made {made}, photos done {finished}/{len(jobs)}, "
                  f"problems {len(problems)}", flush=True)
        if finished == len(jobs) or not args.follow:
            break
        if time.monotonic() - last_progress > MAX_IDLE_SECONDS:
            print(f"stopped: nothing new for {MAX_IDLE_SECONDS // 60} min")
            break
        time.sleep(WAIT_SECONDS)

    size = sum(f.stat().st_size for f in (data / "harmless").rglob("*.png")) / 1e9
    print(f"DONE photos {finished}/{len(jobs)}, {size:.2f}GB, problems {len(problems)}")
    for problem in problems[:10]:
        print("  problem:", problem)
    sys.exit(0 if finished == len(jobs) else 1)


if __name__ == "__main__":
    main()
