"""Practice run of every evaluation script, using SAGI-D VALIDATION photos only.

python scripts/practice_run.py            # needs the partial labels and the 'smoke' training run

Half of the validation photos stay 'val' and the other half stand in for 'test'. No real test or
external pair is read. Outputs go to outputs/eval/smoke and cache/practice_scores. They are not results
and must not be used to choose any setting. The aim is to find code errors before the long run.
"""
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from is_mlph.utils.config import load_config  # noqa: E402

SOURCE = "data/labeled_partial.parquet"
TARGET = "data/labeled_practice.parquet"
SCORES = "practice_scores"


def practice_labels(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Validation rows only. Whole photos move to the stand-in test half."""
    val = df[(df["dataset"] == "sagi_d") & (df["split"] == "val")].copy()
    photos = np.sort(val["source_id"].unique())
    if len(photos) < 4:
        raise ValueError("too few validation photos for a practice run")
    moved = set(np.random.default_rng(seed).permutation(photos)[:len(photos) // 2])
    val.loc[val["source_id"].isin(moved), "split"] = "test"
    return val


def main() -> None:
    out = practice_labels(pd.read_parquet(ROOT / SOURCE), load_config()["seed"])
    source, target = ROOT / SOURCE, ROOT / TARGET
    out.to_parquet(target, index=False)
    for suffix in (".json", ".grids.npz"):
        shutil.copyfile(source.with_suffix(suffix), target.with_suffix(suffix))
    print("PRACTICE DATA, validation photos only:")
    print(out.groupby(["split", "label"]).size().to_string(), flush=True)

    # old practice scores may belong to another version of the practice labels
    shutil.rmtree(ROOT / "cache" / SCORES, ignore_errors=True)
    common = ["--labels", TARGET]
    steps = [
        ["score_baselines.py", *common, "--scores", SCORES],
        ["evaluate.py", "--run", "smoke", *common, "--scores", SCORES, "--bootstrap", "50"],
        ["evaluate_extra.py", "--run", "smoke", "robustness", "--limit", "3", *common],
        ["evaluate_extra.py", "--run", "smoke", "distractors", "--limit", "20", *common],
        ["whitebox.py", "--run", "smoke", "--edits", "2", *common],
    ]
    failed = []
    for step in steps:
        name = " ".join(step[:1] + [s for s in step if s in ("robustness", "distractors")])
        print(f"\n===== practice: {name}", flush=True)
        start = time.perf_counter()
        done = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "scripts" / step[0]), *step[1:]],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        print("\n".join(done.stdout.splitlines()[-6:]))
        print(f"exit {done.returncode}, {time.perf_counter() - start:.0f}s", flush=True)
        if done.returncode:
            failed.append(name)
            print("\n".join(done.stderr.splitlines()[-15:]), flush=True)
            if step[0] in ("score_baselines.py", "evaluate.py"):
                break   # the later steps need their output
    print(f"\nPRACTICE {'FAILED: ' + ', '.join(failed) if failed else 'PASSED'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
