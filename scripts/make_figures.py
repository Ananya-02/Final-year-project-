"""Phase 7: figures from the saved evaluation tables. Nothing is computed again except the example maps.

python scripts/make_figures.py --run main

A figure whose table is missing is skipped and named in the output. DISC21 images are never shown.
"""
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval import figures as fg  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

BIT_RUNS = ("bits_256", "bits_384", "main", "bits_1280")
SET_NAMES = {"sagi_d_test": "SAGI-D test", "tgif2_external_test": "TGIF2"}


def small(path: str) -> np.ndarray:
    with Image.open(ROOT / path) as im:
        im = im.convert("RGB")
        im.thumbnail((320, 320))
        return np.asarray(im)


def localization_examples(run: str, seed: int, count: int = 5) -> list[dict]:
    """RANDOM SAGI-D test edits, not hand-picked, so failures can appear too."""
    import torch

    from is_mlph.data.compact import load_compact
    from is_mlph.data.feature_cache import FeatureCache
    from is_mlph.training import PairTable, predict
    from scripts.evaluate_extra import Scorer

    scorer = Scorer(run)
    torch.set_num_threads(4)
    cfg = scorer.cfg
    feat = cfg["features"]
    cache = FeatureCache(ROOT / cfg["paths"]["cache"] / f"{feat['model'].split('/')[-1]}_{feat['size']}")
    stored = np.load(ROOT / "data" / "labeled.grids.npz")
    grids = dict(zip(stored["ids"].tolist(), stored["grids"]))
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "test") & (df["label"] == "semantic_edit")]
    df = df.sample(count, random_state=seed)
    table = PairTable.build(df, lambda ids: load_compact(ids, cache, scorer.net, cfg["objects"]["k"]), grids)
    pred = predict(scorer.net, scorer.head, table, scorer.lc)
    return [{"ref": small(r.ref_path), "query": small(r.query_path), "target": table.target[i],
             "predicted": pred["loc_prob"][i], "label": f"area {r.edit_area_fraction:.0%}"}
            for i, r in enumerate(table.frame.itertuples())]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    args = ap.parse_args()
    seed = load_config()["seed"]
    base = ROOT / "outputs" / "eval"
    src, out = base / args.run, ROOT / "outputs" / "figures"
    made, skipped = [], []

    def attempt(name, build) -> None:
        try:
            made.append(build().name)
        except FileNotFoundError as exc:
            skipped.append(f"{name}: missing {Path(exc.filename or str(exc)).name}")

    def detection():
        d = pd.read_csv(src / "detection.csv")
        d = d[(d["set"] == "sagi_d_test") & (d["view"] == "all benign")]
        return fg.rates_with_intervals(d, "tpr", "tpr_low", "tpr_high",
                                       "Semantic edits caught, SAGI-D test (95% interval)",
                                       "TPR at the validation 1% FPR threshold", out, "detection_sagid")

    def area():
        d = pd.read_csv(src / "area.csv")
        return fg.area_panels(d[d["set"] == "sagi_d_test"], "auc",
                              "AUC by edited area, SAGI-D test", "AUC", out, "area_sagid")

    def robustness():
        return fg.robustness_panels(pd.read_csv(src / "robustness.csv"),
                                    "False alarms under benign changes, SAGI-D test photos", out, "robustness")

    def evasion(name):
        d = pd.read_csv(src / "attacker.csv")
        d = d[d["set"] == name]
        if d.empty:
            raise FileNotFoundError(f"attacker rows for {name}")
        n = d["mean_n"].iloc[0]
        return fg.evasion_chart(d, f"Evasion, {SET_NAMES[name]} (mean N = {n:.2f}, max N = {int(d['max_n'].iloc[0])})",
                                out, f"evasion_{name}")

    def bits():
        frames = []
        for run in BIT_RUNS:
            d = pd.read_csv(base / run / "detection.csv")
            frames.append(d[(d["set"] == "sagi_d_test") & (d["view"] == "all benign")
                            & d["method"].isin(["hash_score", "head_score"])].assign(run=run))
        return fg.bits_chart(pd.concat(frames), "Hash size, SAGI-D test (95% interval)", out, "bits")

    def confusion():
        info = json.loads((src / "extra.json").read_text(encoding="utf-8"))["sagi_d_test"]
        return fg.confusion_chart(info["confusion_rows_true_columns_predicted"],
                                  ["benign", "harmless", "semantic"], "Decision head, SAGI-D test",
                                  out, "confusion_sagid")

    attempt("detection", detection)
    attempt("area", area)
    attempt("robustness", robustness)
    for name in ("sagi_d_test", "tgif2_external_test"):
        attempt(f"evasion {name}", lambda name=name: evasion(name))
    attempt("bits", bits)
    attempt("confusion", confusion)
    attempt("localization", lambda: fg.localization_grid(
        localization_examples(args.run, seed), "Random SAGI-D test edits", out, "localization_examples"))
    print("made:", made)
    print("skipped:", skipped or "none")
    sys.exit(1 if skipped else 0)


if __name__ == "__main__":
    main()
