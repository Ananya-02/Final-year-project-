"""Phase 1: join the raw CLIP deltas, fit the label rule on SAGI-D train, and save labelled pairs.

python scripts/label_data.py                                   # final data
python scripts/label_data.py --partial                         # files downloaded so far

Run compute_semantic_delta.py on the same manifest first. Writes labeled*.parquet, .json (the rule)
and .grids.npz (8x8 masks of the semantic edits).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.labels import apply_rule, fit_rule  # noqa: E402
from is_mlph.data.masks import load_mask, mask_grid  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    data = ROOT / cfg["paths"]["data"]
    suffix = "_partial" if args.partial else ""

    df = pd.read_parquet(data / f"manifest{suffix}.parquet")
    raw = pd.read_csv(ROOT / cfg["paths"]["cache"] / "semantic_delta_raw.csv", dtype={"image_id": str})
    benign = df[df["kind"] == "benign"].assign(semantic_delta=0.0, label="benign", label_median="benign")
    other = df[df["kind"] != "benign"].drop(columns="label")
    missing = ~other["image_id"].isin(raw["image_id"])
    if missing.any():
        raise SystemExit(f"{int(missing.sum())} images have no CLIP result. Run compute_semantic_delta.py.")
    other = other.merge(raw[["image_id", "delta_raw"]], on="image_id", how="left", validate="one_to_one")
    rule = fit_rule(other, cfg["labels"]["harmless_percentile"])
    other = apply_rule(other, rule)
    out = pd.concat([benign, other], ignore_index=True)

    semantic = out[out["label"] == "semantic_edit"]
    with ThreadPoolExecutor(4) as pool:
        grids = list(pool.map(lambda r: mask_grid(load_mask(ROOT / r.mask_path, r.mask_kind)),
                              semantic.itertuples()))
    target = data / f"labeled{suffix}.parquet"
    out.to_parquet(target, index=False)
    np.savez_compressed(target.with_suffix(".grids.npz"),
                        ids=np.array(semantic["image_id"].tolist()), grids=np.stack(grids))
    target.with_suffix(".json").write_text(json.dumps(rule.to_dict(), indent=2), encoding="utf-8")

    print("rule (SAGI-D train only):", json.dumps(rule.to_dict()))
    print("\nlabels:")
    print(out.groupby(["dataset", "split", "kind", "label"]).size().to_string())
    train = other[(other["dataset"] == "sagi_d") & (other["split"] == "train")]
    print("\nraw CLIP delta, SAGI-D train:")
    print(train.groupby(["kind", "edit_type"])["delta_raw"].describe(percentiles=[.05, .5, .95])
          .round(4).to_string())
    edits = train[train["kind"] == "edit"]
    print(f"\ntraining edits that the median rule would call harmless: "
          f"{int((edits['label_median'] == 'harmless_regen').sum())} of {len(edits)}")


if __name__ == "__main__":
    main()
