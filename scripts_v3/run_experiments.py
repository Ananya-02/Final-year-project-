"""Train the fixed experiments one after another. Rerun the same command to resume.

python scripts_v3/run_experiments.py            # the 17 runs, with all seeds for the base model
python scripts_v3/run_experiments.py --list

A run counts as finished only if its result.json has the current settings. The script stops at the first
run that fails. Each run has its own log, logs/v3/train_<run>_s<seed>.log (a resumed run adds to it).
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v3.train import GROUPS, settings  # noqa: E402

BASE = "g16_1152"


def plan(path: Path | None = None) -> list[tuple[str, int]]:
    """(run, seed): the base model with every seed first, then every other run with the first seed."""
    cfg = yaml.safe_load((path or ROOT / "configs_v3" / "experiments.yaml").read_text(encoding="utf-8"))
    names = [run for group in GROUPS for run in cfg.get(group, {})]
    if BASE not in names or len(set(names)) != len(names):
        raise SystemExit("the experiment list must have the base run and no repeated names")
    return [(BASE, s) for s in cfg["seeds"]] + [(n, cfg["seeds"][0]) for n in names if n != BASE]


def finished(run: str, seed: int, root: Path = ROOT) -> bool:
    path = root / "outputs" / "v3" / "checkpoints" / f"{run}_s{seed}" / "result.json"
    if not path.is_file():
        return False
    if json.loads(path.read_text(encoding="utf-8"))["config"] != settings(run, seed):
        raise SystemExit(f"{path} was made with other settings. Nothing is overwritten.")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    jobs = plan()
    if args.list:
        for run, seed in jobs:
            print(run, seed, "finished" if finished(run, seed) else "to do")
        return
    for n, (run, seed) in enumerate(jobs, 1):
        stamp = time.strftime("%d-%m %H:%M:%S")
        if finished(run, seed):
            print(f"{stamp} [{n}/{len(jobs)}] {run} seed {seed}: already finished", flush=True)
            continue
        print(f"{stamp} [{n}/{len(jobs)}] {run} seed {seed}: start", flush=True)
        log = ROOT / "logs" / "v3" / f"train_{run}_s{seed}.log"
        with open(log, "a", encoding="utf-8") as out:
            code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts_v3" / "train.py"), "--run", run,
                                   "--seed", str(seed), "--threads", str(args.threads)],
                                  cwd=ROOT, stdout=out, stderr=subprocess.STDOUT).returncode
        if code != 0 or not finished(run, seed):
            print(f"STOPPED: {run} seed {seed} exit code {code}. See {log}", flush=True)
            sys.exit(code or 1)
        print(f"{time.strftime('%d-%m %H:%M:%S')} [{n}/{len(jobs)}] {run} seed {seed}: exit 0", flush=True)
    print("DONE all runs", flush=True)


if __name__ == "__main__":
    main()
