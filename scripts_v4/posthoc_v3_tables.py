"""R1, R2, R3 (POST-HOC): more views of the frozen v3 on its new tests, from the saved scores only.

python scripts_v4/posthoc_v3_tables.py r1    # detection at 0.5%, 1% and 2% false alarms
python scripts_v4/posthoc_v3_tables.py r2    # pointing: does the strongest map cell touch the edit?
python scripts_v4/posthoc_v3_tables.py r3    # detection, IoU and pointing by edit type

Post-hoc: v3's test results were read on 2026-12-03. Nothing here changes v3 or is used to choose v4.
- R1: the thresholds for 0.5% and 2% are fitted exactly as v3's 1% ones (validation benign images only,
  is_mlph_v3.compare.thresholds). As a check, the refitted 1% thresholds must equal configs_v3/frozen.json.
- R2: v3 reports IoU on the 8x8 and 16x16 grids. Pointing adds: the strongest cell of the edit map touches the
  edit ("hit"), or lies within one cell of a touched cell ("near"). A map without any value above 0 points
  nowhere and counts as a miss. v2's map is 8x8; on the 16x16 grid each of its cells covers 4 cells.
- R3: groups by the edit_type column of each test set (HumanEdit instruction types, SAGI-D fr/sp, FragFake).
Intervals resample whole photos (1000 draws, as in v3). Differences are paired, on the same draws.
Results: outputs/v4/posthoc_v3/<r1_operating_points | r2_pointing | r3_edit_types>/.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import Resampler, thresholds, to_grid  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v3.results import (BASELINES, KINDS, column, image_iou, join, located, map_columns, maps,  # noqa: E402
                                methods, read_scores, standard, targets)
from is_mlph_v3.store import Store  # noqa: E402

OUT = ROOT / "outputs" / "v4" / "posthoc_v3"
FPRS = (0.005, 0.01, 0.02)
AGAINST = ("v2_head", "v2_hash", "sharpness")


def test_frame(with_grids: bool = False) -> pd.DataFrame:
    frame = pd.read_parquet(ROOT / "outputs" / "v3" / "final_new" / "scores.parquet")
    if with_grids:
        store = Store(ROOT / "cache" / "v3" / "test_new_448")
        frame["grid"] = [store.grid(i) if label == "semantic_edit" else None
                         for i, label in zip(frame["image_id"], frame["label"])]
    return frame


def val_frame(models: dict) -> pd.DataFrame:
    items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    runs = [r for names in models.values() for r in names]
    preds = {r: pd.read_parquet(ROOT / "cache" / "v3" / "pred_val" / f"{r}.parquet") for r in runs}
    return join(items[items["split"] == "val"], read_scores(ROOT / "cache" / "v3" / "scores_val"), preds,
                Store(ROOT / "cache" / "v3" / "train_448"))


def interval(draws: Resampler, stat) -> tuple[float, float]:
    return draws.interval(draws.values(stat))


def write(folder: Path, tables: dict[str, pd.DataFrame], about: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    (folder / "about.json").write_text(json.dumps({"post_hoc": True, **about}, indent=2), encoding="utf-8")
    print(f"DONE {folder}")


def groups_of(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {**{name: g for name, g in frame.groupby("set", sort=True)}, "all_sets": frame}


# ---------------------------------------------------------------- R1
def detection_rows(data: pd.DataFrame, chosen: dict, negative: str, n: int) -> tuple[list, list]:
    """TPR and FPR of every method with intervals, and paired differences of v3 from AGAINST."""
    data = data[data["label"].isin([negative, "semantic_edit"])].reset_index(drop=True)
    edit = (data["label"] == "semantic_edit").to_numpy()
    draws = Resampler(data["source_id"].to_numpy(), n)
    flags = {m: np.mean([data[c].to_numpy(float) > cut for c, cut in zip(cols, cuts)], axis=0)
             for m, (cols, cuts) in chosen.items()}

    def rate(v, which):
        def stat(rows):
            pick = rows[which[rows]]
            if not len(pick):
                raise ValueError("empty")
            return float(v[pick].mean())
        return stat

    rows, boot = [], {}
    for m, v in flags.items():
        row = {"method": m, "negatives": negative, "edits": int(edit.sum()), "n_negatives": int((~edit).sum()),
               "photos": data["source_id"].nunique(), "seeds": len(chosen[m][0])}
        for key, which in (("tpr", edit), ("fpr", ~edit)):
            boot[m, key] = draws.values(rate(v, which))
            low, high = draws.interval(boot[m, key])
            row.update({key: float(v[which].mean()), f"{key}_low": low, f"{key}_high": high})
        rows.append(row)
    diffs = []
    for m in [m for m in flags if m.startswith("v3_")]:
        for other in AGAINST:
            for key, better in (("tpr", 1), ("fpr", -1)):
                low, high = draws.interval(boot[m, key] - boot[other, key])
                gap = float(flags[m][edit if key == "tpr" else ~edit].mean()
                            - flags[other][edit if key == "tpr" else ~edit].mean())
                verdict = "unclear" if not (low > 0 or high < 0) else ("better" if gap * better > 0 else "worse")
                diffs.append({"method": m, "against": other, "negatives": negative, "metric": key,
                              "difference": gap, "low": low, "high": high, "verdict": verdict})
    return rows, diffs


def r1(n: int) -> None:
    frozen = require_frozen()
    models = frozen["models"]
    names = [column(r, k) for runs in models.values() for r in runs for k in KINDS] + BASELINES
    val = val_frame(models)
    cuts, check = {}, []
    for fpr in FPRS:
        cuts[fpr] = {"all_benign": thresholds(val, names, fpr), "standard": thresholds(standard(val), names, fpr)}
    for point in ("all_benign", "standard"):
        for name in names:
            check.append({"point": point, "score": name, "frozen_1pct": frozen["cuts"][point][name],
                          **{f"cut_{fpr}": cuts[fpr][point][name] for fpr in FPRS}})
    check = pd.DataFrame(check)
    if not np.allclose(check["frozen_1pct"], check["cut_0.01"], rtol=0, atol=1e-6):
        bad = check[~np.isclose(check["frozen_1pct"], check["cut_0.01"], rtol=0, atol=1e-6)]
        raise SystemExit(f"the refitted 1% thresholds differ from frozen.json:\n{bad.head()}")
    test = test_frame()
    rows, diffs = [], []
    for fpr in FPRS:
        for point, pick in (("all_benign", lambda f: f), ("standard", standard)):
            chosen = methods(models, cuts[fpr][point])
            for set_name, g in groups_of(pick(test)).items():
                for negative in ("benign", "harmless_regen"):
                    if not (g["label"] == negative).any():
                        continue
                    r, d = detection_rows(g, chosen, negative, n)
                    extra = {"target_fpr": fpr, "point": point, "data": set_name}
                    rows += [{**x, **extra} for x in r]
                    diffs += [{**x, **extra} for x in d]
            print(f"R1 {fpr} {point} done", flush=True)
    write(OUT / "r1_operating_points", {"thresholds": check, "detection": pd.DataFrame(rows),
                                         "differences": pd.DataFrame(diffs)},
          {"what": "R1: detection on v3's new tests at 0.5%, 1% and 2% benign false alarms on validation",
           "thresholds": "fitted on validation benign images only; the 1% ones equal configs_v3/frozen.json",
           "resamples": n})


# ---------------------------------------------------------------- R2
def pointing(prob: np.ndarray, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hit, near) per image. prob and share: [N, G, G] maps on the same grid."""
    n, g, _ = prob.shape
    flat = prob.reshape(n, -1)
    best = flat.argmax(1)
    pointed = flat.max(1) > 0
    touched = share > 0
    near_mask = touched.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.zeros_like(touched)
            ys, yd = (slice(max(dy, 0), g + min(dy, 0)), slice(max(-dy, 0), g + min(-dy, 0)))
            xs, xd = (slice(max(dx, 0), g + min(dx, 0)), slice(max(-dx, 0), g + min(-dx, 0)))
            shifted[:, yd, xd] = touched[:, ys, xs]
            near_mask |= shifted
    rows = np.arange(n)
    hit = touched.reshape(n, -1)[rows, best] & pointed
    near = near_mask.reshape(n, -1)[rows, best] & pointed
    return hit, near


def localization_values(edits: pd.DataFrame, models: dict, map_cuts: dict) -> dict:
    """(metric, grid, method) -> value per edit, the mean over seeds."""
    out = {}
    for grid in (8, 16):
        share = to_grid(np.stack([np.asarray(s, np.float32) for s in edits["grid"]]), grid)
        target = targets(edits, grid)
        for name, cols in map_columns(models).items():
            hits, nears, ious = [], [], []
            for c in cols:
                prob = maps(edits, c, grid)
                h, nr = pointing(prob, share)
                hits.append(h)
                nears.append(nr)
                ious.append(image_iou(prob >= map_cuts[str(grid)][c], target))
            out["hit", grid, name] = np.mean(hits, axis=0)
            out["near", grid, name] = np.mean(nears, axis=0)
            out["iou", grid, name] = np.mean(ious, axis=0)
    return out


def localization_tables(edits: pd.DataFrame, models: dict, map_cuts: dict, by: str, n: int):
    edits = edits.reset_index(drop=True)
    values = localization_values(edits, models, map_cuts)
    draws = Resampler(edits["source_id"].to_numpy(), n)
    rows, diffs = [], []
    groups = [("all", np.ones(len(edits), bool)), *[(v, (edits[by] == v).to_numpy())
                                                    for v in sorted(edits[by].unique())]]
    for value, use in groups:
        def mean(v, use=use):
            def stat(r):
                pick = r[use[r]]
                if not len(pick):
                    raise ValueError("empty")
                return float(v[pick].mean())
            return stat
        boot = {}
        for (metric, grid, name), v in values.items():
            boot[metric, grid, name] = draws.values(mean(v))
            low, high = draws.interval(boot[metric, grid, name])
            rows.append({"metric": metric, "grid": grid, "method": name, by: value, "edits": int(use.sum()),
                         "photos": edits.loc[use, "source_id"].nunique(), "value": float(v[use].mean()),
                         "low": low, "high": high})
        for (metric, grid, name) in values:
            if name == "v2":
                continue
            low, high = draws.interval(boot[metric, grid, name] - boot[metric, grid, "v2"])
            gap = float(values[metric, grid, name][use].mean() - values[metric, grid, "v2"][use].mean())
            diffs.append({"metric": metric, "grid": grid, "method": name, "against": "v2", by: value,
                          "difference": gap, "low": low, "high": high,
                          "verdict": "better" if low > 0 else "worse" if high < 0 else "unclear"})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def r2(n: int) -> None:
    frozen = require_frozen()
    edits = located(test_frame(with_grids=True))
    table, diffs = [], []
    for set_name, g in groups_of(edits).items():
        t, d = localization_tables(g, frozen["models"], frozen["map_cuts"], "size", n)
        table.append(t.assign(data=set_name))
        diffs.append(d.assign(data=set_name))
        print(f"R2 {set_name} done", flush=True)
    write(OUT / "r2_pointing", {"pointing": pd.concat(table), "differences": pd.concat(diffs)},
          {"what": "R2: IoU (frozen map cut-offs), hit and near pointing, on 8x8 and 16x16 grids",
           "hit": "the strongest map cell touches the edit", "near": "within one cell of a touched cell",
           "edits": len(edits), "resamples": n, "note": "FragFake has no masks and is not included"})


# ---------------------------------------------------------------- R3
def r3(n: int) -> None:
    frozen = require_frozen()
    models = frozen["models"]
    test = test_frame(with_grids=True)
    rows = []
    for point, pick in (("all_benign", lambda f: f), ("standard", standard)):
        chosen = methods(models, frozen["cuts"][point])
        for set_name, g in groups_of(pick(test)).items():
            edits = g[g["label"] == "semantic_edit"].reset_index(drop=True)
            for value, e in edits.groupby("edit_type", sort=True):
                idx = e.index.to_numpy()
                draws = Resampler(e["source_id"].to_numpy(), n)
                for m, (cols, cuts) in chosen.items():
                    v = np.mean([e[c].to_numpy(float) > cut for c, cut in zip(cols, cuts)], axis=0)
                    low, high = draws.interval(draws.values(lambda r, v=v: float(v[r].mean())))
                    rows.append({"point": point, "data": set_name, "edit_type": value, "method": m,
                                 "edits": len(idx), "photos": e["source_id"].nunique(), "tpr": float(v.mean()),
                                 "low": low, "high": high})
    loc, diffs = [], []
    edits = located(test)
    for set_name, g in groups_of(edits).items():
        t, d = localization_tables(g, models, frozen["map_cuts"], "edit_type", n)
        loc.append(t.assign(data=set_name))
        diffs.append(d.assign(data=set_name))
    write(OUT / "r3_edit_types", {"detection": pd.DataFrame(rows), "localization": pd.concat(loc),
                                   "localization_differences": pd.concat(diffs)},
          {"what": "R3: detection (frozen thresholds), IoU and pointing by edit type", "resamples": n,
           "note": "edit types are the labels of each data set; FragFake has detection only (no masks)"})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["r1", "r2", "r3"])
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()
    {"r1": r1, "r2": r2, "r3": r3}[args.step](args.resamples)


if __name__ == "__main__":
    main()
