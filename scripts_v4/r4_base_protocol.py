"""R4 (POST-HOC): the base paper's benign settings on the frozen v3, v2 and the baselines.

The base paper (Steinebach and Yannikos, ARES 2025) compares the hash distance of AI edits with JPEG at qualities
100 to 50 and crops of 1 to 50 lines. Here every photo of v3's new tests gets all 14 settings, and each method is
scored with its frozen threshold. Post-hoc: v3's test results were read on 2026-12-03. Nothing is chosen here.

python scripts_v4/r4_base_protocol.py items                       # data/v4/posthoc_v3/r4_items.parquet
python scripts_v4/extract.py --items data/v4/posthoc_v3/r4_items.parquet --store posthoc_v3_r4 --posthoc-v3
python scripts_v4/r4_base_protocol.py v3 [--store posthoc_v3_r4]      # the 6 frozen v3 models
python scripts_v4/r4_base_protocol.py others [--store posthoc_v3_r4]  # v2 and the baselines (resumes)
python scripts_v4/r4_base_protocol.py report [--store posthoc_v3_r4]  # outputs/v4/posthoc_v3/r4_base_protocol/

A store name ending in _smoke takes 20 photos (--limit in extract.py) and reports to a _smoke folder.
The AI edits are not made again: their scores come from v3's final evaluation (outputs/v3/final_new).
Check: base:jpeg50, jpeg90, crop10, crop25 and crop50 are images that v3's test already had
(v2:jpeg50, ..., hard:crop50). Their scores are compared with the published v3 scores (control.csv).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import Resampler  # noqa: E402
from is_mlph_v3.results import column, methods  # noqa: E402
from is_mlph_v3.recipes import Job, TinyRoundTrip  # noqa: E402
from is_mlph_v4 import manifest  # noqa: E402
from is_mlph_v4.guard import guard_posthoc_v3  # noqa: E402
from is_mlph_v4.recipes import BASE_OPS, V4Maker  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402

ITEMS = ROOT / "data" / "v4" / "posthoc_v3" / "r4_items.parquet"
FINAL = ROOT / "outputs" / "v3" / "final_new"
# settings that v3's new test already had, with the same image (is_mlph_v4/recipes.py)
SAME_AS = {"jpeg50": "v2:jpeg50", "jpeg90": "v2:jpeg90", "crop10": "v2:crop10",
           "crop25": "hard:crop25", "crop50": "hard:crop50"}
FIELDS = ("image_id", "recipe", "query_path", "mask_path", "mask_kind", "donor_path", "donor_mask",
          "donor_mask_kind")
TAESD_REVISION = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"


def make_items() -> pd.DataFrame:
    test = pd.read_parquet(ROOT / "data" / "v3" / "test_new.parquet")
    refs = test[test["label"] == "ref"].reset_index(drop=True)
    rows = [refs]
    for op in BASE_OPS:
        rows.append(refs.assign(image_id=refs["ref_id"] + f"~base_{op}", recipe=f"base:{op}", label="benign"))
    return pd.concat(rows, ignore_index=True)


def store_of(name: str) -> tuple[ColourStore, pd.DataFrame, bool]:
    """(store, the items it holds, smoke or not). Stops if an item of a started photo is missing."""
    guard_posthoc_v3({"new_test"}, name)
    store = ColourStore(ROOT / "cache" / "v4" / name)
    items = pd.read_parquet(ITEMS)
    items = items[items["ref_id"].isin({i for i in items["ref_id"] if i in store})]
    absent = [i for i in items["image_id"] if i not in store and i not in store.missing]
    if absent:
        raise SystemExit(f"{len(absent)} images have no features yet, for example {absent[:2]}. Run extract.py.")
    return store, items, name.endswith("_smoke")


def score_v3(name: str) -> None:
    from scripts_v3.predict import check_models, load, score
    store, items, _ = store_of(name)
    frozen = guard_posthoc_v3({"new_test"}, name)
    runs = [r for names in frozen["models"].values() for r in names]
    check_models(runs, frozen)
    queries = items[items["label"] != "ref"]
    out = ROOT / "cache" / "v4" / f"{name}_pred"
    out.mkdir(parents=True, exist_ok=True)
    for run in runs:
        start = time.perf_counter()
        res = score(*load(run), queries, store)
        res.to_parquet(out / "tmp", index=False)
        os.replace(out / "tmp", out / f"{run}.parquet")
        print(f"{run}: {len(res)} images in {time.perf_counter() - start:.0f}s", flush=True)
    manifest.write(out, ROOT, f"r4_v3_{name}", {"store": name, "runs": runs}, {"queries": len(queries)})
    print("DONE v3")


def score_others(name: str, threads: int) -> None:
    from scripts_v3.score_others import Others
    torch.set_num_threads(threads)
    _, items, _ = store_of(name)
    out = ROOT / "cache" / "v4" / f"{name}_others"
    out.mkdir(parents=True, exist_ok=True)
    parts = sorted(out.glob("part_*.parquet"))
    seen = set(pd.concat([pd.read_parquet(p, columns=["ref_id"]) for p in parts])["ref_id"]) if parts else set()
    groups = [g for ref, g in items.groupby("ref_id", sort=True) if ref not in seen]
    print(f"photos done={len(seen)} to do={len(groups)}", flush=True)
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}

    def photo(g: pd.DataFrame) -> tuple[list[str], list]:
        maker = V4Maker(g["ref_path"].iloc[0], models)
        queries = g[g["label"] != "ref"]
        return list(queries["image_id"]), [maker.ref] + [maker.make(Job(**{f: getattr(r, f) for f in FIELDS})).image
                                                         for r in queries.itertuples()]

    others, number, start, count = Others(), len(parts), time.perf_counter(), 0
    with ThreadPoolExecutor(2) as pool:
        for s in range(0, len(groups), 20):
            chunk, rows = groups[s:s + 20], []
            for g, (ids, images) in zip(chunk, pool.map(photo, chunk)):
                rows.append(others.score(images).assign(image_id=ids, ref_id=g["ref_id"].iloc[0]))
                count += len(ids)
            pd.concat(rows).to_parquet(out / "tmp", index=False)
            os.replace(out / "tmp", out / f"part_{number:05d}.parquet")
            number += 1
            took = time.perf_counter() - start
            print(f"photos {s + len(chunk)}/{len(groups)} {count / took:.2f} images/s, about "
                  f"{(len(groups) - s - len(chunk)) / (s + len(chunk)) * took / 60:.0f} min left", flush=True)
    print("DONE others")


def joined(name: str, frozen: dict) -> pd.DataFrame:
    """One row per base-paper image with every method's score."""
    _, items, _ = store_of(name)
    frame = items[items["label"] != "ref"].copy()
    frame["setting"] = frame["recipe"].str.removeprefix("base:")
    runs = [r for names in frozen["models"].values() for r in names]
    folder = ROOT / "cache" / "v4" / f"{name}_pred"
    for run in runs:
        p = pd.read_parquet(folder / f"{run}.parquet").drop(columns=["map", "cls"])
        frame = frame.merge(p.rename(columns={c: column(run, c) for c in ("hash", "head")}), on="image_id",
                            how="left", validate="one_to_one")
    parts = sorted((ROOT / "cache" / "v4" / f"{name}_others").glob("part_*.parquet"))
    others = pd.concat([pd.read_parquet(p) for p in parts]).drop(columns=["v2_class", "v2_map", "ref_id"])
    frame = frame.merge(others, on="image_id", how="left", validate="one_to_one")
    scores = [c for c in frame.columns if c.endswith(("__hash", "__head")) or c in others.columns]
    missing = [c for c in scores if frame[c].isna().any()]
    if missing:
        raise SystemExit(f"some scores are missing (columns {missing}). Run the v3 and others steps first.")
    return frame


def report(name: str, resamples: int) -> None:
    frozen = guard_posthoc_v3({"new_test"}, name)
    frame = joined(name, frozen)
    smoke = name.endswith("_smoke")
    out = ROOT / "outputs" / "v4" / "posthoc_v3" / ("r4_base_protocol" + ("_smoke" if smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    final = pd.read_parquet(FINAL / "scores.parquet")
    final = final[final["ref_id"].isin(set(frame["ref_id"]))]
    rows, sep_rows = [], []
    for point in ("all_benign", "standard"):
        chosen = methods(frozen["models"], frozen["cuts"][point])
        for setting, g in frame.groupby("setting", sort=False):
            g = g.sort_values("ref_id").reset_index(drop=True)          # one row per photo
            draws = Resampler(g["ref_id"].to_numpy(), resamples)
            for method, (cols, cuts) in chosen.items():
                per_photo = np.mean([(g[c].to_numpy(float) > cut) for c, cut in zip(cols, cuts)], axis=0)
                low, high = draws.interval(draws.values(lambda r, v=per_photo: float(v[r].mean())))
                rows.append({"point": point, "setting": setting, "method": method, "images": len(g),
                             "photos": g["ref_id"].nunique(), "flagged": float(per_photo.mean()), "low": low,
                             "high": high, "mean_score": float(np.mean([g[c].mean() for c in cols]))})
    flags = pd.DataFrame(rows)
    flags.to_csv(out / "false_alarms.csv", index=False)

    # base-paper style: is the photo's closest real edit further away than each benign setting?
    edits = final[final["label"] == "semantic_edit"]
    chosen = methods(frozen["models"], frozen["cuts"]["all_benign"])
    for method, (cols, _) in chosen.items():
        for setting in [*BASE_OPS, "every setting"]:
            shares = []
            for c in cols:
                closest = edits.groupby("ref_id")[c].min()
                if setting == "every setting":
                    benign = frame.groupby("ref_id")[c].max()
                else:
                    benign = frame[frame["setting"] == setting].set_index("ref_id")[c]
                both = pd.concat([closest, benign], axis=1, keys=["edit", "benign"]).dropna()
                shares.append(((both["edit"] > both["benign"]).mean(), len(both)))
            sep_rows.append({"method": method, "setting": setting, "photos": shares[0][1],
                             "closest_edit_above": float(np.mean([s for s, _ in shares])),
                             "seed_min": min(s for s, _ in shares), "seed_max": max(s for s, _ in shares)})
    pd.DataFrame(sep_rows).to_csv(out / "closest_edit_above_benign.csv", index=False)

    # check: the settings that v3's test already had must give the published scores
    checks = []
    score_cols = [c for cols, _ in chosen.values() for c in cols]
    cut_of = {c: cut for cols, cuts in chosen.values() for c, cut in zip(cols, cuts)}
    for setting, recipe in SAME_AS.items():
        a = frame[frame["setting"] == setting].set_index("ref_id")[score_cols]
        b = final[final["recipe"] == recipe].set_index("ref_id")[score_cols]
        common = a.index.intersection(b.index)
        for c in score_cols:
            diff = (a.loc[common, c] - b.loc[common, c]).abs()
            flips = int(((a.loc[common, c] > cut_of[c]) != (b.loc[common, c] > cut_of[c])).sum())
            checks.append({"setting": setting, "published_recipe": recipe, "score": c, "photos": len(common),
                           "max_abs_difference": float(diff.max()), "mean_abs_difference": float(diff.mean()),
                           "flag_changes": flips})
    control = pd.DataFrame(checks)
    control.to_csv(out / "control.csv", index=False)
    (out / "about.json").write_text(json.dumps({
        "post_hoc": True, "what": "R4: base-paper JPEG and crop settings on v3's new-test photos",
        "store": name, "photos": int(frame["ref_id"].nunique()), "images": len(frame),
        "edits_from": "outputs/v3/final_new/scores.parquet (semantic_edit rows)", "edits": len(edits),
        "thresholds": "configs_v3/frozen.json (cuts all_benign and standard), not chosen here",
        "resamples": resamples, "note": "crop1 and crop2 remove the same single line at 512 pixels"},
        indent=2), encoding="utf-8")
    show = flags[flags["point"] == "all_benign"].pivot_table(index="method", columns="setting", values="flagged")
    print(show[list(BASE_OPS)].round(3).to_string())
    print("\ncontrol against the published scores (largest difference, flags changed at the threshold):")
    print(control.groupby("setting").agg({"max_abs_difference": "max", "flag_changes": "sum"}).to_string())
    print(f"DONE report in {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["items", "v3", "others", "report"])
    ap.add_argument("--store", default="posthoc_v3_r4")
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()
    if args.step == "items":
        guard_posthoc_v3({"new_test"}, args.store)
        items = make_items()
        ITEMS.parent.mkdir(parents=True, exist_ok=True)
        items.to_parquet(ITEMS, index=False)
        print(f"DONE {len(items)} items, {items['ref_id'].nunique()} photos, in {ITEMS}")
    elif args.step == "v3":
        score_v3(args.store)
    elif args.step == "others":
        score_others(args.store, args.threads)
    else:
        report(args.store, args.resamples)


if __name__ == "__main__":
    main()
