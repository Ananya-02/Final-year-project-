"""M1: a second, map-based rule. Flag a pair if the head score is above its threshold OR the strongest cell of
the edit map is above a map threshold. Developed on v3's saved VALIDATION predictions only.

python scripts_v4/m1_map_rule.py            # outputs/v4/m1_map_rule/

Both rules together keep 1% false alarms on the validation benign images (all_benign, as v3's main point).
The only free choice is the share s of that 1% given to the map rule (s = 0 is v3 unchanged). s is chosen on
one half of the validation photos and measured on the other half, then the halves swap, so the reported gain
is never measured on the photos that chose s. Thresholds are fitted on the half being measured, exactly as
v3 fits its thresholds on validation.
The verdict follows the fixed rule of docs_v4/PLAN_v4.md, section 4 (target: TPR on edits under 3%). This is
the v3 check. M1 is tested once more on the v4 baseline (gate G2) before it can be combined.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval.metrics import fit_threshold  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v3.results import column  # noqa: E402
from scripts_v4.posthoc_v3_tables import val_frame  # noqa: E402

OUT = ROOT / "outputs" / "v4" / "m1_map_rule"
SHARES = tuple(np.round(np.arange(0.0, 1.01, 0.1), 2))
BUDGET = 0.01
LIMITS = {"tpr_all": 0.01, "fpr_harmless": 0.01}      # PLAN_v4 section 4, rules 2 and 3


def strongest_cell(maps: pd.Series) -> np.ndarray:
    return np.array([np.frombuffer(b, np.uint8).max() / 255 for b in maps], np.float32)


def cuts_for(head: np.ndarray, cell: np.ndarray, share: float) -> tuple[float, float]:
    """(head cut, map cut) on benign scores: the map rule uses `share` of the budget, the head the rest."""
    map_cut = fit_threshold(cell, BUDGET * share) if share > 0 else np.inf
    by_map = cell > map_cut
    allowed = int(np.floor(BUDGET * len(head) + 1e-9)) - int(by_map.sum())
    rest = np.sort(head[~by_map])
    head_cut = float(rest[len(rest) - 1 - allowed]) if 0 <= allowed < len(rest) else -np.inf
    return head_cut, float(map_cut)


def metrics(frame: pd.DataFrame, head: str, cell: np.ndarray, cuts: tuple[float, float]) -> dict:
    flag = (frame[head].to_numpy(float) > cuts[0]) | (cell > cuts[1])
    label, size = frame["label"].to_numpy(), frame["size"].to_numpy()
    edit = label == "semantic_edit"
    small = edit & (size == "small (under 3%)")
    real_small = small & ~frame["recipe"].str.startswith("made").to_numpy()
    return {"tpr_small": flag[small].mean(), "tpr_small_real": flag[real_small].mean(), "tpr_all": flag[edit].mean(),
            "fpr_benign": flag[label == "benign"].mean(), "fpr_harmless": flag[label == "harmless_regen"].mean(),
            "n_small": int(small.sum()), "n_small_real": int(real_small.sum()), "n_edits": int(edit.sum())}


def evaluate(frame: pd.DataFrame, runs: list[str], share: float) -> list[dict]:
    """Fit both cuts on the benign images of `frame`, then measure on `frame`. One row per seed."""
    rows = []
    benign = (frame["label"] == "benign").to_numpy()
    for run in runs:
        head, cell = column(run, "head"), strongest_cell(frame[column(run, "map")])
        cuts = cuts_for(frame.loc[benign, head].to_numpy(float), cell[benign], share)
        rows.append({"run": run, "share": share, "head_cut": cuts[0], "map_cut": cuts[1],
                     **metrics(frame, head, cell, cuts)})
    return rows


def choose(frame: pd.DataFrame, runs: list[str]) -> float:
    """The share with the best mean small-edit TPR whose other metrics stay within the rule's limits."""
    table = pd.DataFrame([r for s in SHARES for r in evaluate(frame, runs, s)]).groupby("share").mean(
        numeric_only=True)
    base = table.loc[0.0]
    ok = table[(base["tpr_all"] - table["tpr_all"] <= LIMITS["tpr_all"])
               & (table["fpr_harmless"] - base["fpr_harmless"] <= LIMITS["fpr_harmless"])]
    return float(ok["tpr_small"].idxmax())


def pooled(rows: list[dict]) -> dict:
    """Two held-out halves together, weighted by their counts."""
    out = {}
    for key, n in (("tpr_small", "n_small"), ("tpr_small_real", "n_small_real"), ("tpr_all", "n_edits")):
        out[key] = sum(r[key] * r[n] for r in rows) / sum(r[n] for r in rows)
    for key in ("fpr_benign", "fpr_harmless"):
        out[key] = float(np.mean([r[key] for r in rows]))
    return out


def main() -> None:
    frozen = require_frozen()
    frame = val_frame(frozen["models"]).drop(columns=["grid"])
    frame = frame[frame["label"].isin(["benign", "harmless_regen", "semantic_edit"])].reset_index(drop=True)
    sources = np.array(sorted(frame["source_id"].unique()))
    half = set(np.random.default_rng(2522).permutation(sources)[: len(sources) // 2])
    folds = [frame[frame["source_id"].isin(half)], frame[~frame["source_id"].isin(half)]]
    OUT.mkdir(parents=True, exist_ok=True)
    curve, held, verdicts = [], [], {}
    for model, runs in frozen["models"].items():
        curve += [{**r, "model": model} for s in SHARES for r in evaluate(frame, runs, s)]
        chosen = [choose(folds[k], runs) for k in (0, 1)]
        per_seed = {}
        for k in (0, 1):
            other = folds[1 - k]
            for which, share in (("v3", 0.0), ("m1", chosen[k])):
                for r in evaluate(other, runs, share):
                    per_seed.setdefault((which, r["run"]), []).append(r)
                    held.append({**r, "model": model, "measured_on_half": 1 - k, "chosen_on_half": k,
                                 "which": which})
        result = {key: pooled(rows) for key, rows in per_seed.items()}
        gains = [result["m1", r]["tpr_small"] - result["v3", r]["tpr_small"] for r in runs]
        base_small = [result["v3", r]["tpr_small"] for r in runs]
        mean = {w: {k: float(np.mean([result[w, r][k] for r in runs])) for k in result["v3", runs[0]]}
                for w in ("v3", "m1")}
        checks = {
            "1_target_up_in_every_seed": all(g > 0 for g in gains),
            "1_mean_gain_above_seed_range": float(np.mean(gains)) > float(np.ptp(base_small)),
            "2_tpr_all_drop_at_most_0.01": mean["v3"]["tpr_all"] - mean["m1"]["tpr_all"] <= LIMITS["tpr_all"],
            "3_harmless_fpr_rise_at_most_0.01":
                mean["m1"]["fpr_harmless"] - mean["v3"]["fpr_harmless"] <= LIMITS["fpr_harmless"],
            "4_iou_unchanged": True,          # M1 does not change the map
        }
        verdicts[model] = {"shares_chosen_on_each_half": chosen, "small_tpr_gain_per_seed": gains,
                           "baseline_seed_range": float(np.ptp(base_small)), "held_out_mean": mean,
                           "checks": checks, "keep": all(checks.values()),
                           "share_on_all_validation": choose(frame, runs)}
        print(f"{model}: shares {chosen}, small TPR {mean['v3']['tpr_small']:.3f} -> {mean['m1']['tpr_small']:.3f} "
              f"(gains {np.round(gains, 3).tolist()}, seed range {np.ptp(base_small):.3f}), all edits "
              f"{mean['v3']['tpr_all']:.3f} -> {mean['m1']['tpr_all']:.3f}, harmless FPR "
              f"{mean['v3']['fpr_harmless']:.3f} -> {mean['m1']['fpr_harmless']:.3f}: "
              f"{'KEEP' if verdicts[model]['keep'] else 'DROP'}", flush=True)
    pd.DataFrame(curve).to_csv(OUT / "curve_all_validation.csv", index=False)
    pd.DataFrame(held).to_csv(OUT / "held_out_halves.csv", index=False)
    (OUT / "verdict.json").write_text(json.dumps({
        "what": "M1 map-based second rule on v3's validation predictions (v4 change, rule of PLAN_v4 section 4)",
        "data": "validation only; s chosen on one half of the photos, measured on the other half",
        "photos": len(sources), "models": verdicts}, indent=2, default=float), encoding="utf-8")
    print(f"DONE {OUT}")


if __name__ == "__main__":
    main()
