"""Final evaluation of the frozen v3 models, v2 and every baseline on exactly the same images.

python scripts_v3/evaluate.py --set new      # the final tests
python scripts_v3/evaluate.py --set old      # the v2 tests: POST-HOC, their v2 results were already known

Every threshold and cut-off comes from the committed frozen.json. None is chosen here. Three thresholds:
- all_benign: 1% false alarms on every benign validation image, including the strong changes (the main one)
- standard: the same for only the kinds of benign image that v2 used, and tested on only those kinds
- v2_original: v2 and the baselines keep their own v2 thresholds, next to v3's standard thresholds
The results go to outputs/v3/final_<set>/, one CSV per table. Existing results are never replaced.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import compare, rates, seed_table  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v3.results import (join, localization, methods, read_scores, real_edits, standard,  # noqa: E402
                                three_classes)
from is_mlph_v3.store import Store  # noqa: E402
from scripts_v3.predict import check_models  # noqa: E402

OTHERS = ["v2_hash", "v2_head", "madphash_lite", "photodna_approx", "sharpness"]
ITEMS = {"new": "data/v3/test_new.parquet", "old": "data/v3/test_old.parquet"}


def points(models: dict, cuts: dict) -> dict:
    """name -> (methods with their cut-offs, the function that picks the images)."""
    return {"all_benign": (methods(models, cuts["all_benign"]), lambda f: f),
            "standard": (methods(models, cuts["standard"]), standard),
            "v2_original": (methods(models, cuts["standard"], cuts["v2_original"]), standard)}


def evaluate(frame: pd.DataFrame, frozen: dict, n: int = 1000) -> dict[str, pd.DataFrame]:
    """All tables of one set of images, for example one data set. Nothing is fitted here."""
    models = frozen["models"]
    ours = [f"{m}_{k}" for m in models for k in ("head", "hash")]
    out: dict[str, list[pd.DataFrame]] = {}

    def add(name: str, table: pd.DataFrame, **extra) -> None:
        if len(table):
            out.setdefault(name, []).append(table.assign(**extra))

    for point, (chosen, pick_images) in points(models, frozen["cuts"]).items():
        data = pick_images(frame)
        for negative in ("benign", "harmless_regen"):
            if (data["label"] == negative).any() and (data["label"] == "semantic_edit").any():
                table, diffs = compare(data, chosen, ours, OTHERS, negative, n)
                add("detection", table, point=point)
                add("differences", diffs, point=point)
        add("seeds", seed_table(data, chosen), point=point)
        edits = data[data["label"] == "semantic_edit"]
        add("tpr_by_size", rates(edits, chosen, "size"), point=point)
        add("tpr_by_tool", rates(edits, chosen, "generator"), point=point)
        for label, name in (("benign", "fpr_by_change"), ("harmless_regen", "fpr_by_harmless")):
            rows = data[data["label"] == label]
            if len(rows):
                add(name, rates(rows, chosen, "kind"), point=point)
    for name, (table, diffs) in (("localization", localization(frame, models, frozen["map_cuts"], n)),
                                 ("classes", three_classes(standard(frame), models, n))):
        add(name, table)
        add(f"{name}_differences", diffs)
    return {name: pd.concat(tables, ignore_index=True) for name, tables in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(ITEMS), required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()
    frozen = require_frozen()
    runs = [r for names in frozen["models"].values() for r in names]
    check_models(runs, frozen)
    out = ROOT / "outputs" / "v3" / f"final_{args.set}"
    if out.exists():
        raise SystemExit(f"{out} exists already. Results are never replaced.")
    cache = ROOT / "cache" / "v3"
    predictions = {r: pd.read_parquet(cache / f"pred_{args.set}" / f"{r}.parquet") for r in runs}
    frame = join(pd.read_parquet(ROOT / ITEMS[args.set]), read_scores(cache / f"scores_{args.set}"), predictions,
                 Store(cache / f"test_{args.set}_448"))
    start, tables = time.perf_counter(), {}
    views = {"labelled": frame}
    if (frame["label"] == "ambiguous").any():
        views["all_real_edits"] = real_edits(frame)        # the ambiguous edits count as edits too
    for view, rows in views.items():
        groups = {**{name: g for name, g in rows.groupby("set", sort=True)}, "all_sets": rows}
        for name, g in groups.items():
            for table, values in evaluate(g.reset_index(drop=True), frozen, args.resamples).items():
                tables.setdefault(table, []).append(values.assign(data=name, edits_counted=view))
            print(f"{view} {name}: {time.perf_counter() - start:.0f}s", flush=True)
    tmp = out.with_name(out.name + "_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(tmp / f"{name}.csv", index=False)
    frame.drop(columns=["grid"]).to_parquet(tmp / "scores.parquet", index=False)
    (tmp / "about.json").write_text(json.dumps({
        "set": args.set, "post_hoc": args.set == "old", "images": len(frame), "resamples": args.resamples,
        "photos": int(frame["source_id"].nunique()), "models": frozen["models"]}, indent=2), encoding="utf-8")
    tmp.rename(out)
    print(f"DONE {len(frame)} images, results in {out}")


if __name__ == "__main__":
    main()
