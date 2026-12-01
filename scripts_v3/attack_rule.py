"""Rule 3 of the design (docs_v3/PLAN.md): does training with the feature attack really help against pixels?

python scripts_v3/attack_rule.py --base val_base --other val_feature_attack

Reads the worst-case files of two whitebox.py runs on the same validation edits.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import Resampler  # noqa: E402

BASE, OTHER = "g16_1152_s2522", "feature_attack_s2522"
MIN_EDITS = 10


def compare_attacks(base: pd.DataFrame, other: pd.DataFrame, score: str, eps: int) -> dict:
    """Paired difference of the attack success (other - base) on the edits that both models catch before it."""
    def part(frame):
        return frame[(frame["score"] == score) & (frame["eps"] == eps)].set_index("image_id")

    a, b = part(base), part(other)
    if not len(a) or set(a.index) != set(b.index):
        raise ValueError("both models must be attacked on the same edits")
    b = b.loc[a.index]
    both = (a["before"] > a["cut"]) & (b["before"] > b["cut"])
    out = {"score": score, "eps": eps, "edits": len(a), "caught_by_both": int(both.sum())}
    if not both.any():
        return {**out, "clear": False}
    missed = [(x["after"] <= x["cut"])[both].to_numpy(float) for x in (a, b)]
    draws = Resampler(a["source_id"][both].to_numpy())
    low, high = draws.interval(draws.values(lambda i: float(missed[1][i].mean() - missed[0][i].mean())))
    return {**out, "success_base": float(np.mean(missed[0])), "success_other": float(np.mean(missed[1])),
            "difference": float(np.mean(missed[1]) - np.mean(missed[0])), "low": low, "high": high,
            "clear": bool(high < 0 and both.sum() >= MIN_EDITS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--other", required=True)
    args = ap.parse_args()
    folder = ROOT / "outputs" / "v3" / "whitebox"
    base = pd.read_csv(folder / f"{args.base}_worst.csv")
    other = pd.read_csv(folder / f"{args.other}_worst.csv")
    base, other = base[base["model"] == BASE], other[other["model"] == OTHER]
    table = [compare_attacks(base, other, s, e) for s in ("head", "hash") for e in (2, 8)]
    out = {"helps": table[0]["clear"], "comparisons": table}       # the first row is the fixed test
    (folder / "rule3.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
