"""Tables and paired comparisons for the final evaluation. Thresholds are given and never chosen here."""
from collections.abc import Callable

import numpy as np
import pandas as pd

from is_mlph.eval.metrics import auc, fit_threshold, flag_rate, localization_scores

AREAS = [(0.0, 0.03, "small (under 3%)"), (0.03, 0.15, "medium (3-15%)"), (0.15, 1.01, "large (over 15%)")]


def to_grid(maps: np.ndarray, grid: int) -> np.ndarray:
    """Maps [N, H, H] on another square grid: repeat the cells of a coarser map, average a finer one."""
    h = maps.shape[1]
    if h == grid:
        return maps
    if grid % h == 0:
        f = grid // h
        return maps.repeat(f, axis=1).repeat(f, axis=2)
    if h % grid:
        raise ValueError(f"cannot change a {h}x{h} grid to {grid}x{grid}")
    f = h // grid
    return maps.reshape(len(maps), grid, f, grid, f).mean((2, 4))


def fit_map_cut(prob: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """(cut-off with the best mean IoU, that IoU). Only for VALIDATION maps. Every target needs an edited cell."""
    cuts = np.round(np.arange(0.1, 0.91, 0.05), 2)
    ious = [localization_scores(prob >= c, target >= 0.5)["iou"] for c in cuts]
    best = int(np.argmax(ious))
    return float(cuts[best]), float(ious[best])


def thresholds(frame: pd.DataFrame, methods: list[str], max_fpr: float = 0.01) -> dict[str, float]:
    if set(frame["split"]) != {"val"}:
        raise ValueError("thresholds may only use validation images")
    benign = frame[frame["label"] == "benign"]
    return {m: fit_threshold(benign[m], max_fpr) for m in methods}


class Resampler:
    """Draws whole source photos. The same draws are used for every method, so differences are paired."""

    def __init__(self, groups: np.ndarray, n: int = 1000, seed: int = 2522) -> None:
        names, inverse = np.unique(np.asarray(groups), return_inverse=True)
        members = [np.flatnonzero(inverse == g) for g in range(len(names))]
        rng = np.random.default_rng(seed)
        self.draws = [np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])
                      for _ in range(n)]
        self.everything = np.arange(len(inverse))

    def values(self, stat: Callable[[np.ndarray], float]) -> np.ndarray:
        out = []
        for rows in self.draws:
            try:
                out.append(stat(rows))
            except ValueError:        # a draw without edits or without negatives
                out.append(np.nan)
        return np.array(out)

    @staticmethod
    def interval(values: np.ndarray) -> tuple[float, float]:
        ok = values[np.isfinite(values)]
        return (float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))) if len(ok) else (np.nan, np.nan)


def statistics(frame: pd.DataFrame, columns: list[str], cuts: list[float], negative: str = "benign") -> dict:
    """Functions of row numbers. With several columns (one per seed), each value is the mean over the seeds."""
    edit = (frame["label"] == "semantic_edit").to_numpy()
    neg = (frame["label"] == negative).to_numpy()
    scores = [frame[c].to_numpy(float) for c in columns]

    def mean(fn):
        return lambda i: float(np.mean([fn(s[i], cut, edit[i], neg[i]) for s, cut in zip(scores, cuts)]))

    return {"tpr": mean(lambda s, c, e, b: flag_rate(s[e], c)), "fpr": mean(lambda s, c, e, b: flag_rate(s[b], c)),
            "auc": mean(lambda s, c, e, b: auc(s[b], s[e]))}


def compare(frame: pd.DataFrame, methods: dict[str, tuple[list[str], list[float]]], ours: list[str],
            others: list[str], negative: str = "benign", n: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per method, paired differences of each of `ours` against each of `others`).

    methods: name -> (score columns, one cut-off per column). 'clear' means that the 95% interval of the
    difference does not include 0. The intervals are not corrected for the number of comparisons. They cover
    differences between photos, not between training runs. The spread between seeds is in seed_table().
    """
    data = frame[frame["label"].isin([negative, "semantic_edit"])].reset_index(drop=True)
    draws, rows, boot = Resampler(data["source_id"].to_numpy(), n), [], {}
    for name, (columns, cuts) in methods.items():
        stats = statistics(data, columns, cuts, negative)
        row = {"method": name, "negatives": negative, "edits": int((data["label"] == "semantic_edit").sum()),
               "n_negatives": int((data["label"] == negative).sum()), "photos": data["source_id"].nunique(),
               "seeds": len(columns)}
        for key, stat in stats.items():
            boot[name, key] = draws.values(stat)
            low, high = draws.interval(boot[name, key])
            row.update({key: stat(draws.everything), f"{key}_low": low, f"{key}_high": high})
        rows.append(row)
    table = pd.DataFrame(rows)
    by, diffs = table.set_index("method"), []
    for a in ours:
        for b in others:
            for key, better in (("tpr", 1), ("fpr", -1), ("auc", 1)):
                low, high = draws.interval(boot[a, key] - boot[b, key])
                gap = by.at[a, key] - by.at[b, key]
                verdict = "unclear" if not (low > 0 or high < 0) else (
                    "better" if gap * better > 0 else "worse")
                diffs.append({"method": a, "against": b, "negatives": negative, "metric": key,
                              "difference": gap, "low": low, "high": high, "verdict": verdict})
    return table, pd.DataFrame(diffs)


def seed_table(frame: pd.DataFrame, methods: dict[str, tuple[list[str], list[float]]]) -> pd.DataFrame:
    """TPR and AUC of each seed on its own, to show how much training runs differ."""
    edits, benign = frame[frame["label"] == "semantic_edit"], frame[frame["label"] == "benign"]
    rows = []
    for name, (columns, cuts) in methods.items():
        if len(columns) < 2:
            continue
        tprs = [flag_rate(edits[c], cut) for c, cut in zip(columns, cuts)]
        aucs = [auc(benign[c], edits[c]) for c in columns]
        rows.append({"method": name, "seeds": len(columns), "tpr_min": min(tprs), "tpr_max": max(tprs),
                     "auc_min": min(aucs), "auc_max": max(aucs)})
    return pd.DataFrame(rows)


def rates(frame: pd.DataFrame, methods: dict[str, tuple[list[str], list[float]]], group: str) -> pd.DataFrame:
    """Share flagged per value of one column, for example the kind of change or the edit tool."""
    rows = []
    for value, g in frame.groupby(group, sort=True):
        rows.append({group: value, "images": len(g), "photos": g["source_id"].nunique(),
                     **{name: float(np.mean([flag_rate(g[c], cut) for c, cut in zip(columns, cuts)]))
                        for name, (columns, cuts) in methods.items()}})
    return pd.DataFrame(rows)


def area_name(share: float) -> str:
    """Size group of an edit. Edits without a known area (FragFake) get 'unknown'."""
    for low, high, name in AREAS:
        if low <= share < high:
            return name
    return "unknown"
