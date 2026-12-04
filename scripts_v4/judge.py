"""Keep or drop a v4 change by the fixed rule of docs_v4/PLAN_v4.md, section 4. Validation only.

python scripts_v4/judge.py --change M6_small_edit_iou_loss
python scripts_v4/judge.py --change M2_alignment_search                 # check time only, on the G2 baseline
python scripts_v4/judge.py --change M4_distil_hash M6_small_edit_iou_loss --runs g8_640+v2_score_weights

For each size and seed, the changed model and the G2 baseline score every validation pair of the GPU feature store
(thresholds at 1% false alarms on the validation benign images, as in v3). A change is kept for a size only if:
1. each target (configs_v4/changes.yaml) improves in all 3 seeds and the mean gain is larger than the baseline's
   seed range of that target,
2. head TPR on all edits falls by at most 0.01, 3. harmless false alarms rise by at most 0.01,
4. mean IoU falls by at most 0.01 (seed means).
Results: outputs/v4/changes/<changes>.json and .csv (with __<sizes> when not both sizes). Measures per model are kept in outputs/v4/changes/measures/.
"""
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval.metrics import fit_threshold, flag_rate, localization_scores  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.training import BENIGN, HARMLESS, SEMANTIC, Pairs, predict  # noqa: E402
from is_mlph_v4.changes import predict_search  # noqa: E402
from is_mlph_v4.guard import refuse_posthoc  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402
from scripts_v4.gate_g2 import load  # noqa: E402

PLAN = ROOT / "configs_v4" / "changes.yaml"
CHECK_TIME = {"M2_alignment_search"}
LOWER_IS_BETTER = {"fpr_crop_resize"}


def measures(pairs: Pairs, pred: dict) -> dict:
    f = pairs.frame
    benign, harmless, edit = pairs.label == BENIGN, pairs.label == HARMLESS, pairs.label == SEMANTIC
    small = edit & (pairs.area < 0.03)
    out = {}
    for kind in ("head", "hash"):
        s = pred[f"{kind}_score"]
        cut = fit_threshold(s[benign], 0.01)
        out[f"{kind}_tpr"] = flag_rate(s[edit], cut)
        if kind == "head":
            out["head_tpr_small"] = flag_rate(s[small], cut)
            out["harmless_fpr"] = flag_rate(s[harmless], cut)
            out["fpr_crop_resize"] = float(np.mean([flag_rate(s[(f["recipe"] == r).to_numpy()], cut)
                                                    for r in ("hard:crop25", "hard:crop50", "hard:resize25")]))
    real = edit & ~f["recipe"].str.startswith("made").to_numpy()
    located = real & pairs.known & (pairs.target >= 0.5).any((1, 2))
    for name, rows in (("iou", located), ("iou_small", located & (pairs.area < 0.03))):
        out[name] = localization_scores(pred["loc_prob"][rows] >= 0.5, pairs.target[rows] >= 0.5)["iou"]
    return out


def model_measures(path: Path, pairs: Pairs, shares, cache: Path) -> dict:
    """Measures of one checkpoint, kept until the checkpoint changes."""
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["checkpoint_mtime"] == path.stat().st_mtime:
            return saved["measures"]
    net, head = load(path)
    pred = predict_search(net, head, pairs, shares) if shares else predict(net, head, pairs)
    out = measures(pairs, pred)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps({"checkpoint": str(path), "checkpoint_mtime": path.stat().st_mtime,
                               "measures": out}, indent=2), encoding="utf-8")
    os.replace(tmp, cache)
    return out


def verdict(base: pd.DataFrame, new: pd.DataFrame, targets: list[str], rule: dict) -> dict:
    """base and new: one row per seed, in the same seed order."""
    out = {"targets": {}}
    ok = True
    for t in targets:
        sign = -1.0 if t in LOWER_IS_BETTER else 1.0
        gains = sign * (new[t].to_numpy() - base[t].to_numpy())
        seed_range = float(base[t].max() - base[t].min())
        passed = bool((gains > 0).all() and gains.mean() > seed_range)
        out["targets"][t] = {"gains": gains.tolist(), "mean_gain": float(gains.mean()), "baseline_seed_range":
                             seed_range, "pass": passed}
        ok &= passed
    checks = {"head_tpr_drop": float(base["head_tpr"].mean() - new["head_tpr"].mean()),
              "harmless_fpr_rise": float(new["harmless_fpr"].mean() - base["harmless_fpr"].mean()),
              "iou_drop": float(base["iou"].mean() - new["iou"].mean())}
    limits = {"head_tpr_drop": rule["overall_tpr_drop"], "harmless_fpr_rise": rule["harmless_fpr_rise"],
              "iou_drop": rule["iou_drop"]}
    out["checks"] = {k: {"value": v, "limit": limits[k], "pass": v <= limits[k]} for k, v in checks.items()}
    out["keep"] = bool(ok and all(c["pass"] for c in out["checks"].values()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--change", nargs="+", required=True)
    ap.add_argument("--runs", nargs="*", default=None, help="default: both sizes")
    ap.add_argument("--threads", type=int, default=15)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    changes = sorted(args.change)
    for c in changes:
        if c not in plan:
            raise SystemExit(f"{c} is not in configs_v4/changes.yaml")
    trained = [c for c in changes if c not in CHECK_TIME]
    shares = plan["M2_alignment_search"]["shares"] if "M2_alignment_search" in changes else None
    targets = [plan[c]["target"] for c in changes]
    store_dir = ROOT / "cache" / "v4" / plan["baseline"]
    refuse_posthoc(store_dir)
    store = ColourStore(store_dir)
    base_dir = ROOT / "outputs" / "v4" / "checkpoints" / plan["baseline"]
    new_dir = base_dir / "+".join(trained) if trained else base_dir
    tag = "+".join(changes)
    runs = args.runs or plan["runs"]
    file_tag = tag if sorted(runs) == sorted(plan["runs"]) else tag + "__" + "+".join(r.split("+")[0] for r in runs)
    items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    val_items = items[items["split"] == "val"]
    out_dir = ROOT / "outputs" / "v4" / "changes"
    rows, result = [], {"changes": changes, "targets": targets, "data": "validation only",
                        "baseline": str(base_dir.relative_to(ROOT)), "sizes": {}}
    for run in runs:
        grid = json.loads(torch.load(base_dir / f"{run}_s{plan['seeds'][0]}" / "best.pt",
                                     weights_only=True)["config"])["model"]["grid"]
        pairs = Pairs(val_items, store, grid)
        table = {"baseline": [], "changed": []}
        for seed in plan["seeds"]:
            name = f"{run}_s{seed}"
            for which, folder, sh in (("baseline", base_dir, None), ("changed", new_dir, shares)):
                path = folder / name / "best.pt"
                if not path.is_file():
                    raise SystemExit(f"not trained yet: {path}")
                cache = out_dir / "measures" / (("baseline" if which == "baseline" else tag) + f"__{name}.json")
                m = model_measures(path, pairs, sh, cache)
                table[which].append(m)
                rows.append({"run": run, "seed": seed, "which": which, **m})
                print(f"{tag} {name} {which}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()), flush=True)
        result["sizes"][run] = verdict(pd.DataFrame(table["baseline"]), pd.DataFrame(table["changed"]), targets,
                                       plan["rule"])
        print(run, "KEEP" if result["sizes"][run]["keep"] else "DROP", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / f"{file_tag}.csv", index=False)
    (out_dir / f"{file_tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("DONE", tag, {r: v["keep"] for r, v in result["sizes"].items()})


if __name__ == "__main__":
    main()
