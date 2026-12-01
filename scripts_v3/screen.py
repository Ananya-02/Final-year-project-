"""Apply the fixed design rule (docs_v3/PLAN.md, 2026-12-02) to the validation reports of the trained runs.

python scripts_v3/screen.py          # outputs/v3/screening.csv and design.json

It reads only each run's val_report.json, at its best epoch. These numbers choose settings. They are not
results, because their thresholds are fitted on the same images. It stops if a run is missing.
"""
from pathlib import Path
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v3.run_experiments import BASE, finished, plan  # noqa: E402

MAIN, HARMLESS, IOU = "head_selection", "head_fpr_harmless", "iou"
SMALL_HASH = ("g8_640", "g16_640")
LARGE_HASH = "g16_2048"
ADOPTABLE = ("no_mixer", "attention", "simple_head", "v2_score_weights", "no_rank", "no_made_up",
             "no_processed_edits", "no_taesd")       # feature_attack has its own rule (pixel attack)


def base_range(base: pd.DataFrame) -> dict:
    return {"main_low": base[MAIN].min(), "main_high": base[MAIN].max(),
            "harmless_high": base[HARMLESS].max(), "iou_low": base[IOU].min()}


def adopted(row, limits: dict) -> bool:
    """Rule 2: above every base seed, no more harmless false alarms and no worse edit maps than any of them."""
    return bool(row[MAIN] > limits["main_high"] and row[HARMLESS] <= limits["harmless_high"]
                and row[IOU] >= limits["iou_low"])


def within_base(row, limits: dict) -> bool:
    """Part of rule 3: all three numbers are within the base range or better than it."""
    return bool(row[MAIN] >= limits["main_low"] and row[HARMLESS] <= limits["harmless_high"]
                and row[IOU] >= limits["iou_low"])


def decide(table: pd.DataFrame) -> dict:
    """table: one row per run and seed, with the validation numbers."""
    base = table[table["run"] == BASE]
    if len(base) != 3:
        raise ValueError("the base model needs its three seeds")
    limits = base_range(base)
    first = table[table["seed"] == base["seed"].iloc[0]].set_index("run")
    small = max(SMALL_HASH, key=lambda run: first.at[run, MAIN])
    return {"base_range": {k: float(v) for k, v in limits.items()},
            "adopted": [run for run in ADOPTABLE if adopted(first.loc[run], limits)],
            "feature_attack_within_base": within_base(first.loc["feature_attack"], limits),
            "small_hash": small, "large_hash": LARGE_HASH,
            "small_hash_numbers": {run: float(first.at[run, MAIN]) for run in SMALL_HASH}}


def collect(root: Path = ROOT) -> pd.DataFrame:
    rows = []
    for run, seed in plan():
        if not finished(run, seed, root):
            raise SystemExit(f"{run} seed {seed} is not finished")
        folder = root / "outputs" / "v3" / "checkpoints" / f"{run}_s{seed}"
        rows.append({"run": run, "seed": seed, **json.loads((folder / "val_report.json").read_text("utf-8"))})
    return pd.DataFrame(rows)


def main() -> None:
    table = collect()
    design = decide(table)
    out = ROOT / "outputs" / "v3"
    table.to_csv(out / "screening.csv", index=False)
    (out / "design.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    shown = ["run", "seed", "epoch", MAIN, "hash_selection", *[c for c in table if c.startswith("head_tpr_")],
             HARMLESS, IOU]
    print(table[shown].round(3).to_string(index=False))
    print(json.dumps(design, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
