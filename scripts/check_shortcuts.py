"""Can image size or sharpness ALONE separate edits from benign variants?

python scripts/check_shortcuts.py --manifest data/manifest_partial.parquet

Grouped 5-fold cross-validation: one photo is never in both the fitting and the scoring part. The
classifiers here are only controls. They are fitted separately inside each dataset, they are never
reused, and nothing in the model is tuned with them. AUC near 0.5 means the clue does not help much.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import SIZE_MATCH, canonical, make_variant, model_input  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

FEATURES = {
    "original file size": ["raw_w_ratio", "raw_h_ratio", "ref_w", "ref_h", "query_w", "query_h"],
    "size after canonical()": ["can_w_ratio", "can_h_ratio", "can_ref_w", "can_ref_h", "can_query_w", "can_query_h"],
    "sharpness at 224x224": ["sharp_log_ratio"],
}


def sharpness(img: Image.Image) -> float:
    gray = np.asarray(model_input(img).convert("L"), dtype=np.float32)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var()) + 1e-3


def measure_ref(group: pd.DataFrame) -> list[dict]:
    """All pairs of one reference. The reference file is opened only once."""
    out = []
    first = group.iloc[0]
    with Image.open(ROOT / first["ref_path"]) as raw:
        raw.load()
        ref = canonical(raw)
        ref_sharp = sharpness(ref)
        for r in group.itertuples():
            if r.op == "none":
                with Image.open(ROOT / r.query_path) as im:
                    query = canonical(im)
            else:
                query = make_variant(raw, r.op, ref)
            out.append({
                "image_id": r.image_id,
                "raw_w_ratio": r.query_w / r.ref_w, "raw_h_ratio": r.query_h / r.ref_h,
                "can_ref_w": ref.width, "can_ref_h": ref.height,
                "can_query_w": query.width, "can_query_h": query.height,
                "can_w_ratio": query.width / ref.width, "can_h_ratio": query.height / ref.height,
                "sharp_log_ratio": float(np.log(sharpness(query) / ref_sharp))})
    return out


def grouped_auc(df: pd.DataFrame, cols: list[str], seed: int) -> float:
    x, y, groups = df[cols].to_numpy(), (df["label"] != "benign").to_numpy(), df["source_id"].to_numpy()
    scores = np.full(len(df), np.nan)
    for fit, held_out in GroupKFold(5).split(x, y, groups):
        model = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, min_samples_leaf=10,
                                               class_weight="balanced", random_state=seed)
        scores[held_out] = model.fit(x[fit], y[fit]).predict_proba(x[held_out])[:, 1]
    return float(roc_auc_score(y, scores))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/manifest.parquet")
    ap.add_argument("--max-refs", type=int, default=200, help="references per dataset and turn group")
    args = ap.parse_args()
    seed = load_config()["seed"]

    df = pd.read_parquet(ROOT / args.manifest)
    df = df[df["kind"] != "harmless"].copy()  # this control compares real edits with benign variants
    df["set"] = df["dataset"].where(df["dataset"] != "magicbrush",
                                    np.where(df["turn"] == 1, "magicbrush turn 1", "magicbrush later turns"))
    rng = np.random.default_rng(seed)
    keep = []
    for _, g in df.groupby("set"):
        refs = np.sort(g["ref_id"].unique())
        keep.append(g[g["ref_id"].isin(rng.permutation(refs)[:args.max_refs])])
    df = pd.concat(keep)
    print(f"{args.manifest}: measuring {len(df)} pairs of {df['ref_id'].nunique()} references", flush=True)

    with ThreadPoolExecutor(4) as pool:
        groups = [g for _, g in df.groupby("ref_id")]
        measured = pd.DataFrame([row for rows in pool.map(measure_ref, groups) for row in rows])
    df = df.merge(measured, on="image_id", validate="one_to_one")

    is_match = df["op"].str.startswith(SIZE_MATCH)
    edits = df["label"] != "benign"
    comparisons = {"the 6 earlier benign variants": ~is_match, "size_match only": is_match | edits,
                   "all 7 benign variants": pd.Series(True, index=df.index)}
    rows = []
    for name, use in comparisons.items():
        for set_name, g in df[use].groupby("set"):
            rows.append({"edits compared with": name, "set": set_name,
                         "edits": int((g["label"] != "benign").sum()),
                         "benign": int((g["label"] == "benign").sum()), "photos": g["source_id"].nunique(),
                         **{k: round(grouped_auc(g, cols, seed), 3) for k, cols in FEATURES.items()}})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    out = ROOT / "outputs" / "checks" / f"shortcuts_{Path(args.manifest).stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    print("\nmedian log sharpness ratio (query / reference; below 0 means the query is less sharp):")
    kind = df["op"].str.split(":").str[0].where(~edits, "edit")
    print(df.assign(kind=kind).pivot_table(index="kind", columns="set", values="sharp_log_ratio",
                                           aggfunc="median").round(3).to_string())
    print(f"saved {out}")


if __name__ == "__main__":
    main()
