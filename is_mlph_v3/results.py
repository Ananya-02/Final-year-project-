"""Join the saved scores of every method, and the tables of the final evaluation.

Nothing here chooses a threshold. `fit_*` functions refuse anything except validation images, and the
evaluation gets its thresholds and map cut-offs from frozen.json.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from is_mlph.baselines.scoring import BITS
from is_mlph_v3.compare import Resampler, area_name, fit_map_cut, thresholds, to_grid
from is_mlph_v3.store import Store

BASELINES = ["v2_hash", "v2_head", "madphash_lite", *BITS]
KINDS = ("hash", "head")
GRIDS = (8, 16)
# the names that v2 used for its thresholds
V2_NAMES = {"v2_hash": "hash_score", "v2_head": "head_score"}
CLASSES = {"benign": 0, "harmless_regen": 1, "semantic_edit": 2}


def column(run: str, kind: str) -> str:
    return f"{run}__{kind}"


def methods(models: dict[str, list[str]], cuts: dict[str, float], baselines: dict[str, float] | None = None) -> dict:
    """name -> (score columns, cut-offs). A v3 model has one column per seed, every other method has one.

    `baselines` can give v2 and the baselines other cut-offs, for example the ones that v2 used.
    """
    out = {f"{model}_{kind}": ([column(r, kind) for r in runs], [cuts[column(r, kind)] for r in runs])
           for model, runs in models.items() for kind in KINDS}
    others = cuts if baselines is None else baselines
    return {**out, **{m: ([m], [others[m]]) for m in BASELINES}}


def join(items: pd.DataFrame, scores: pd.DataFrame, predictions: dict[str, pd.DataFrame], store: Store) -> pd.DataFrame:
    """One row per query with every method's scores. Stops if a method has not scored exactly the same images."""
    queries = items[items["label"] != "ref"]
    queries = queries[~queries["image_id"].isin(store.missing)].reset_index(drop=True)
    wanted = set(queries["image_id"])
    out = queries
    frames = {"others": scores.drop(columns="ref_id"),
              **{run: p.rename(columns={c: column(run, c) for c in p.columns if c != "image_id"})
                 for run, p in predictions.items()}}
    for name, f in frames.items():
        if f["image_id"].duplicated().any():
            raise ValueError(f"{name} scored an image twice")
        absent = wanted - set(f["image_id"])
        if absent:
            raise ValueError(f"{name} did not score {len(absent)} images, for example {sorted(absent)[:2]}")
        out = out.merge(f, on="image_id", how="left", validate="one_to_one")
    grids = [store.grid(i) if label == "semantic_edit" or label == "ambiguous" else None
             for i, label in zip(out["image_id"], out["label"])]
    out["grid"] = grids
    out["area"] = [np.nan if g is None else float(g.mean()) for g in grids]
    out["size"] = [area_name(a) for a in out["area"]]
    out["kind"] = out["recipe"].str.replace(r"^(v2:size_match).*", r"\1", regex=True)
    return out


def real_edits(frame: pd.DataFrame) -> pd.DataFrame:
    """Also counts ambiguous edits as edits. They are real edits that are only too weak for the label rule."""
    out = frame.copy()
    out.loc[out["label"] == "ambiguous", "label"] = "semantic_edit"
    return out


def standard(frame: pd.DataFrame) -> pd.DataFrame:
    """Benign images only from the kinds that v2 used. Every other row is kept."""
    return frame[(frame["label"] != "benign") | frame["recipe"].str.startswith("v2:")]


def edited_cells(share: np.ndarray, grid: int) -> np.ndarray:
    """Cells that are at least half edited. If there are none, the cell with the largest share.

    So a small edit that fills less than half of every cell still counts.
    """
    cells = to_grid(share[None], grid)[0]
    if cells.max() <= 0:
        raise ValueError("the edited area is empty")
    target = cells >= 0.5
    return target if target.any() else cells == cells.max()


def located(frame: pd.DataFrame) -> pd.DataFrame:
    """Real edits with a known area."""
    return frame[(frame["label"] == "semantic_edit") & ~frame["recipe"].str.startswith("made")
                 & frame["grid"].notna() & (frame["area"] > 0)]


def targets(frame: pd.DataFrame, grid: int) -> np.ndarray:
    return np.stack([edited_cells(g, grid) for g in frame["grid"]])


def maps(frame: pd.DataFrame, name: str, grid: int) -> np.ndarray:
    """The saved edit maps of one method, on the wanted grid. Values from 0 to 1."""
    raw = [np.frombuffer(b, np.uint8) for b in frame[name]]
    side = int(round(len(raw[0]) ** 0.5))
    return to_grid(np.stack(raw).reshape(-1, side, side).astype(np.float32) / 255, grid)


def map_columns(models: dict[str, list[str]]) -> dict[str, list[str]]:
    return {**{m: [column(r, "map") for r in runs] for m, runs in models.items()}, "v2": ["v2_map"]}


def fit_all(frame: pd.DataFrame, models: dict[str, list[str]]) -> dict:
    """Every threshold and map cut-off, from validation images only."""
    if set(frame["split"]) != {"val"}:
        raise ValueError("thresholds and cut-offs may only use validation images")
    names = [column(r, k) for runs in models.values() for r in runs for k in KINDS] + BASELINES
    edits = located(frame)
    return {"cuts": {"all_benign": thresholds(frame, names), "standard": thresholds(standard(frame), names)},
            "map_cuts": {str(g): {c: fit_map_cut(maps(edits, c, g), targets(edits, g))[0]
                                  for cols in map_columns(models).values() for c in cols} for g in GRIDS},
            "counts": {"benign": int((frame["label"] == "benign").sum()),
                       "benign_standard": int((standard(frame)["label"] == "benign").sum()),
                       "edits_for_maps": len(edits)}}


def image_iou(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    union = (pred | target).sum((1, 2))
    return (pred & target).sum((1, 2)) / np.maximum(union, 1)


def localization(frame: pd.DataFrame, models: dict[str, list[str]], map_cuts: dict, n: int = 1000
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(mean IoU per method and grid with 95% intervals, paired differences of each v3 model from v2)."""
    edits = located(frame).reset_index(drop=True)
    if not len(edits):
        return pd.DataFrame(), pd.DataFrame()
    draws, rows, diffs = Resampler(edits["source_id"].to_numpy(), n), [], []
    for grid in GRIDS:
        target, values = targets(edits, grid), {}
        for name, cols in map_columns(models).items():
            values[name] = np.mean([image_iou(maps(edits, c, grid) >= map_cuts[str(grid)][c], target)
                                    for c in cols], axis=0)
        for size, use in [("all", np.ones(len(edits), bool)),
                          *[(s, (edits["size"] == s).to_numpy()) for s in sorted(edits["size"].unique())]]:
            boot = {}
            for name, v in values.items():
                def mean(rows_, v=v):
                    chosen = rows_[use[rows_]]
                    if not len(chosen):
                        raise ValueError("no edits of this size")
                    return float(v[chosen].mean())

                boot[name] = draws.values(mean)
                low, high = draws.interval(boot[name])
                rows.append({"method": name, "grid": grid, "size": size, "edits": int(use.sum()),
                             "iou": float(v[use].mean()), "iou_low": low, "iou_high": high})
            for name in models:
                low, high = draws.interval(boot[name] - boot["v2"])
                gap = float(values[name][use].mean() - values["v2"][use].mean())
                diffs.append({"method": name, "against": "v2", "grid": grid, "size": size, "difference": gap,
                              "low": low, "high": high,
                              "verdict": "better" if low > 0 else "worse" if high < 0 else "unclear"})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def macro_f1(label: np.ndarray, pred: np.ndarray) -> float:
    out = []
    for c in range(3):
        hit = ((label == c) & (pred == c)).sum()
        total = (label == c).sum() + (pred == c).sum()
        out.append(2 * hit / total if total else 0.0)
    return float(np.mean(out))


def three_classes(frame: pd.DataFrame, models: dict[str, list[str]], n: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Macro-F1 of the three classes, the share of each class named correctly, and differences from v2."""
    data = frame[frame["label"].isin(list(CLASSES))].reset_index(drop=True)
    label = data["label"].map(CLASSES).to_numpy()
    if set(label) != {0, 1, 2}:
        return pd.DataFrame(), pd.DataFrame()
    draws = Resampler(data["source_id"].to_numpy(), n)
    cols = {**{m: [column(r, "cls") for r in runs] for m, runs in models.items()}, "v2": ["v2_class"]}
    rows, boot, values = [], {}, {}
    for name, names in cols.items():
        preds = [data[c].to_numpy() for c in names]

        def f1(i, preds=preds):
            if set(label[i]) != {0, 1, 2}:
                raise ValueError("a class is missing")
            return float(np.mean([macro_f1(label[i], p[i]) for p in preds]))

        boot[name], values[name] = draws.values(f1), f1(draws.everything)
        low, high = draws.interval(boot[name])
        rows.append({"method": name, "images": len(data), "macro_f1": values[name], "low": low, "high": high,
                     **{f"correct_{k}": float(np.mean([(p[label == c] == c).mean() for p in preds]))
                        for k, c in CLASSES.items()},
                     "benign_called_harmless": float(np.mean([(p[label == 0] == 1).mean() for p in preds])),
                     "harmless_called_benign": float(np.mean([(p[label == 1] == 0).mean() for p in preds]))})
    diffs = []
    for name in models:
        low, high = draws.interval(boot[name] - boot["v2"])
        diffs.append({"method": name, "against": "v2", "metric": "macro_f1",
                      "difference": values[name] - values["v2"], "low": low, "high": high,
                      "verdict": "better" if low > 0 else "worse" if high < 0 else "unclear"})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def read_scores(folder: Path) -> pd.DataFrame:
    parts = sorted(Path(folder).glob("part_*.parquet"))
    if not parts:
        raise SystemExit(f"no scores in {folder}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
