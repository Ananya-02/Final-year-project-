"""The final v4 test on the fresh photos, once, after the v4 freeze (docs_v4/PLAN_v4.md, section 5).

python scripts_v4/final_fresh.py others [--limit 20]    # v2 and the baselines (v3's own scoring code)
python scripts_v4/final_fresh.py predict                # v3 and v4 models, from cache/v4/fresh_448
python scripts_v4/final_fresh.py evaluate               # tables, exactly as v3's final evaluation

Every threshold and cut-off comes from the committed configs_v4/frozen_v4.json; none is chosen here. Each model
file must be the one recorded there. Results: outputs/v4/final_fresh/ (never replaced). A worse result is reported
as it is.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.recipes import Job, TinyRoundTrip, sdxl_round_trip  # noqa: E402
from is_mlph_v3.results import join, read_scores, real_edits  # noqa: E402
from is_mlph_v4.final import load_checkpoint, score, v4_models  # noqa: E402
from is_mlph_v4.guard import require_frozen_v4  # noqa: E402
from is_mlph_v4.recipes import V4Maker  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402
from scripts_v3 import evaluate as v3_eval  # noqa: E402
from scripts_v3.extract import FIELDS, TAESD_REVISION  # noqa: E402
from scripts_v3.score_others import Others  # noqa: E402

ITEMS = ROOT / "data" / "v4" / "test_fresh.parquet"
CACHE = ROOT / "cache" / "v4"
STORE = CACHE / "fresh_448"


def frozen() -> dict:
    require_frozen_v4()
    out = json.loads((ROOT / "configs_v4" / "frozen_v4.json").read_text(encoding="utf-8"))
    return out


def photo_images(group: pd.DataFrame, models: dict):
    maker = V4Maker(group["ref_path"].iloc[0], models)
    ids, images = [], [maker.ref]
    for r in group.itertuples():
        made = maker.make(Job(**{f: getattr(r, f) for f in FIELDS}))
        if made is not None:
            ids.append(r.image_id)
            images.append(made.image)
    return ids, images


def others(limit: int) -> None:
    frozen()
    items = pd.read_parquet(ITEMS)
    items = items[items["label"] != "ref"]
    if limit:
        items = items[items["ref_id"].isin(set(items["ref_id"].drop_duplicates().sample(limit, random_state=1)))]
    out = CACHE / ("scores_fresh_smoke" if limit else "scores_fresh")
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(out.glob("part_*.parquet"))
    seen = set(pd.concat([pd.read_parquet(p, columns=["ref_id"]) for p in parts])["ref_id"]) if parts else set()
    groups = [g for _, g in items[~items["ref_id"].isin(seen)].groupby("ref_id", sort=True)]
    print(f"photos done={len(seen)} to do={len(groups)}", flush=True)
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}
    if items["recipe"].str.startswith("ai:sdxl").any():
        models["sdxl"] = sdxl_round_trip()
    scorer, number, start = Others(), len(parts), time.perf_counter()
    with ThreadPoolExecutor(2) as pool:
        for s in range(0, len(groups), 20):
            chunk, rows = groups[s:s + 20], []
            for a in range(0, len(chunk), 4):
                part = chunk[a:a + 4]
                for g, (ids, images) in zip(part, pool.map(lambda g: photo_images(g, models), part)):
                    rows.append(scorer.score(images).assign(image_id=ids, ref_id=g["ref_id"].iloc[0]))
            pd.concat(rows).to_parquet(out / "tmp", index=False)
            os.replace(out / "tmp", out / f"part_{number:05d}.parquet")
            number += 1
            print(f"photos {s + len(chunk)}/{len(groups)} {time.perf_counter() - start:.0f}s", flush=True)
    print("DONE others")


def check_files(fz: dict, names: list[str], files: dict[str, Path]) -> None:
    for n in names:
        if hashlib.sha256(files[n].read_bytes()).hexdigest() != fz["checkpoints"][n]:
            raise SystemExit(f"{n} is not the model file that was frozen")


def predict() -> None:
    fz = frozen()
    store = ColourStore(STORE)
    items = pd.read_parquet(ITEMS)
    queries = items[items["label"] != "ref"]
    absent = [i for i in {*queries["image_id"], *queries["ref_id"]} if i not in store]
    if absent:
        raise SystemExit(f"{len(absent)} images have no stored features, for example {absent[:2]}")
    queries = queries[~queries["image_id"].isin(store.missing)].reset_index(drop=True)
    out = CACHE / "pred_fresh"
    out.mkdir(parents=True, exist_ok=True)
    v4 = v4_models(fz)
    files = {**{r: ROOT / "outputs" / "v3" / "checkpoints" / r / "best.pt"
                for m, runs in fz["models"].items() if not m.startswith("v4") for r in runs},
             **{r: path for r, (path, _) in v4.items()}}
    check_files(fz, list(files), files)
    for name, path in files.items():
        target = out / f"{name}.parquet"
        if target.is_file():
            continue
        shares = v4[name][1] if name in v4 else None
        start = time.perf_counter()
        pred = score(*load_checkpoint(path), queries, store, shares)
        pred.to_parquet(out / "tmp", index=False)
        os.replace(out / "tmp", target)
        print(f"{name}: {len(pred)} images in {time.perf_counter() - start:.0f}s", flush=True)
    print("DONE predict")


def evaluate(resamples: int) -> None:
    fz = frozen()
    out = ROOT / "outputs" / "v4" / "final_fresh"
    if out.exists():
        raise SystemExit(f"{out} exists already. Results are never replaced.")
    runs = [r for names in fz["models"].values() for r in names]
    predictions = {r: pd.read_parquet(CACHE / "pred_fresh" / f"{r}.parquet") for r in runs}
    frame = join(pd.read_parquet(ITEMS), read_scores(CACHE / "scores_fresh"), predictions, ColourStore(STORE))
    v4_methods = [f"{m}_{k}" for m in fz["models"] if m.startswith("v4") for k in ("head", "hash")]
    v3_methods = [f"{m}_{k}" for m in fz["models"] if not m.startswith("v4") for k in ("head", "hash")]
    v3_eval.OTHERS[:] = [*v3_eval.OTHERS, "v3_small_head", "v3_large_head"]
    original = v3_eval.compare

    def compare(data, chosen, ours, others, negative, n):       # v3 and v4 against v2 and the baselines,
        table, diffs = original(data, chosen, [*v4_methods, *v3_methods], others, negative, n)   # v4 against v3
        keep = (diffs["method"] != diffs["against"]) & ~(diffs["method"].isin(v3_methods)
                                                         & diffs["against"].str.startswith("v3_"))
        return table, diffs[keep].reset_index(drop=True)

    v3_eval.compare = compare
    start, tables = time.perf_counter(), {}
    views = {"labelled": frame}
    if (frame["label"] == "ambiguous").any():
        views["all_real_edits"] = real_edits(frame)
    for view, rows in views.items():
        groups = {**{name: g for name, g in rows.groupby("set", sort=True)}, "all_sets": rows}
        for name, g in groups.items():
            for table, values in v3_eval.evaluate(g.reset_index(drop=True), fz, resamples).items():
                tables.setdefault(table, []).append(values.assign(data=name, edits_counted=view))
            print(f"{view} {name}: {time.perf_counter() - start:.0f}s", flush=True)
    tmp = out.with_name(out.name + "_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    for name, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(tmp / f"{name}.csv", index=False)
    frame.drop(columns=["grid"]).to_parquet(tmp / "scores.parquet", index=False)
    (tmp / "about.json").write_text(json.dumps({
        "set": "fresh", "post_hoc_note": "v4 is a post-hoc improvement of v3; the fresh photos were never used before",
        "images": len(frame), "resamples": resamples, "photos": int(frame["source_id"].nunique()),
        "models": fz["models"], "changes_kept": fz["changes_kept"]}, indent=2), encoding="utf-8")
    tmp.rename(out)
    print(f"DONE {len(frame)} images, results in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["others", "predict", "evaluate"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.step == "others":
        others(args.limit)
    elif args.step == "predict":
        predict()
    else:
        evaluate(args.resamples)


if __name__ == "__main__":
    main()
