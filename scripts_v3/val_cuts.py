"""Thresholds for the validation attack tests: at most 1% false alarms on all benign validation images.

python scripts_v3/val_cuts.py --runs g16_1152_s2522 ...      # outputs/v3/thresholds.json

Uses the saved validation scores (score_others.py and predict.py --name val). Only for choosing the design.
The final attacks use the thresholds from frozen.json.
"""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import thresholds  # noqa: E402
from is_mlph_v3.results import KINDS, column, join, read_scores  # noqa: E402
from is_mlph_v3.store import Store  # noqa: E402


def cuts_for(frame: pd.DataFrame, runs: list[str]) -> dict[str, dict[str, float]]:
    """The layout that whitebox.py needs: {model: {"hash": cut, "head": cut}}."""
    names = {"v2": {k: f"v2_{k}" for k in KINDS}, **{r: {k: column(r, k) for k in KINDS} for r in runs}}
    fitted = thresholds(frame, [c for cols in names.values() for c in cols.values()])
    return {model: {k: fitted[c] for k, c in cols.items()} for model, cols in names.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    cache = ROOT / "cache" / "v3"
    items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    frame = join(items[items["split"] == "val"], read_scores(cache / "scores_val"),
                 {r: pd.read_parquet(cache / "pred_val" / f"{r}.parquet") for r in args.runs},
                 Store(cache / "train_448"))
    cuts = cuts_for(frame, args.runs)
    out = ROOT / "outputs" / "v3" / "thresholds.json"
    out.write_text(json.dumps(cuts, indent=2), encoding="utf-8")
    print(json.dumps(cuts, indent=2))
    print("DONE", out)


if __name__ == "__main__":
    main()
