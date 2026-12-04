"""Gate G2: the v4 baseline (every switch off) against v3, on validation only (docs_v4/PLAN_v4.md, section 2).

python scripts_v4/gate_g2.py --store train_448_gpu            # after the 6 baseline runs are trained
python scripts_v4/gate_g2.py --store cache/v3/train_448 --checkpoints outputs/v3/checkpoints --seeds 2522
                                                               # self-check: v3 against itself, must differ by 0

For each size and seed, the v4 model scores every validation pair of its own feature store, and v3's saved
validation predictions (cache/v3/pred_val) are scored the same way: thresholds at 1% false alarms on the
validation benign images, then TPR on all edits, on edits under 3%, the hash TPR and harmless false alarms.
G2 passes if, for each size, the mean head TPR over the seeds is within 0.02 of v3's. The v4 predictions are kept
in cache/v4/<store>_pred_val/ for the later comparisons. Results: outputs/v4/gates/G2_<store>.json and .csv.
"""
from pathlib import Path
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval.metrics import fit_threshold, flag_rate  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import area_name  # noqa: E402
from is_mlph_v3.training import build  # noqa: E402
from is_mlph_v4.guard import refuse_posthoc  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402
from scripts_v3.predict import score  # noqa: E402

RUNS = {"v3_small": "g8_640+v2_score_weights", "v3_large": "g16_2048+v2_score_weights"}
SEEDS = (2522, 11, 77)
LIMIT = 0.02


def load(path: Path):
    state = torch.load(path, weights_only=True)
    net, head = build(json.loads(state["config"])["model"])
    net.load_state_dict(state["net"])
    head.load_state_dict(state["head"])
    return net.eval(), head.eval()


def measures(frame: pd.DataFrame, pred: pd.DataFrame) -> dict:
    d = frame.merge(pred[["image_id", "head", "hash"]], on="image_id", validate="one_to_one")
    benign, edit = d[d["label"] == "benign"], d[d["label"] == "semantic_edit"]
    out = {}
    for kind in ("head", "hash"):
        cut = fit_threshold(benign[kind], 0.01)
        out[f"{kind}_tpr"] = flag_rate(edit[kind], cut)
        if kind == "head":
            out["head_tpr_small"] = flag_rate(edit.loc[edit["size"] == "small (under 3%)", kind], cut)
            out["head_fpr_harmless"] = flag_rate(d.loc[d["label"] == "harmless_regen", kind], cut)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--checkpoints", default="", help="default outputs/v4/checkpoints/<store>")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--threads", type=int, default=15)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    folder = Path(args.store) if ("/" in args.store or "\\" in args.store) else ROOT / "cache" / "v4" / args.store
    refuse_posthoc(folder)
    store = ColourStore(folder)
    checkpoints = Path(args.checkpoints) if args.checkpoints else ROOT / "outputs" / "v4" / "checkpoints" / folder.name
    items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    val = items[(items["split"] == "val") & items["label"].isin(["benign", "harmless_regen", "semantic_edit"])]
    val = val[~val["image_id"].isin(store.missing)].reset_index(drop=True)
    edits = val["label"] == "semantic_edit"
    val["size"] = "unknown"
    val.loc[edits, "size"] = [area_name(float(np.mean(g))) if g is not None else "unknown"
                              for g in (store.grid(i) for i in val.loc[edits, "image_id"])]
    pred_dir = ROOT / "cache" / "v4" / f"{folder.name}_pred_val"
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for size, run in RUNS.items():
        for seed in args.seeds:
            name = f"{run}_s{seed}"
            path = checkpoints / name / "best.pt"
            if not path.is_file():
                raise SystemExit(f"not trained yet: {path}")
            target = pred_dir / f"{name}.parquet"
            if target.is_file() and target.stat().st_mtime > path.stat().st_mtime:
                pred = pd.read_parquet(target)
            else:
                pred = score(*load(path), val, store)
                pred.to_parquet(pred_dir / "tmp", index=False)
                os.replace(pred_dir / "tmp", target)
            v3 = pd.read_parquet(ROOT / "cache" / "v3" / "pred_val" / f"{name}.parquet")
            rows.append({"size": size, "seed": seed, "which": "v4", **measures(val, pred)})
            rows.append({"size": size, "seed": seed, "which": "v3", **measures(val, v3)})
            print(f"{name}: v4 {rows[-2]['head_tpr']:.4f} v3 {rows[-1]['head_tpr']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    means = table.groupby(["size", "which"]).mean(numeric_only=True).drop(columns="seed")
    verdict = {}
    for size in RUNS:
        gap = float(means.loc[(size, "v4"), "head_tpr"] - means.loc[(size, "v3"), "head_tpr"])
        verdict[size] = {"v4_head_tpr": float(means.loc[(size, "v4"), "head_tpr"]),
                         "v3_head_tpr": float(means.loc[(size, "v3"), "head_tpr"]),
                         "difference": gap, "pass": abs(gap) <= LIMIT}
    out = ROOT / "outputs" / "v4" / "gates"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"G2_{folder.name}.csv", index=False)
    (out / f"G2_{folder.name}.json").write_text(json.dumps({
        "gate": "G2", "store": folder.name, "seeds": args.seeds, "limit": LIMIT, "data": "validation only",
        "verdict": verdict, "pass": all(v["pass"] for v in verdict.values())}, indent=2), encoding="utf-8")
    print(means.round(4).to_string())
    print(("PASS" if all(v["pass"] for v in verdict.values()) else "FAIL"), json.dumps(verdict))


if __name__ == "__main__":
    main()
