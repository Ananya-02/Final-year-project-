"""Sensitivity check: a second labelled set that uses the spec's original median rule.

Reads data/labeled.parquet and writes data/labeled_median.parquet, .json and .grids.npz. A separate
model is trained and evaluated on it. The groups differ from the main labels (there is no ambiguous
group for scored edits, and low-delta real edits count as harmless_regen), so the two sets of scores
must not be compared as if they measured the same task. See "Labels" in DECISIONS.md.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.labels import LabelRule  # noqa: E402
from is_mlph.data.masks import load_mask, mask_grid  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402


def median_labels(df: pd.DataFrame, rule: dict) -> tuple[pd.DataFrame, dict]:
    """label becomes label_median, and tau becomes the training median. The scaling does not change."""
    out = df.assign(label=df["label_median"])
    new = {k: rule[k] for k in ("low", "high", "median_raw", "n_harmless", "n_edits")}
    new_rule = LabelRule(tau_raw=rule["median_raw"], **new)
    edits = out[(out["kind"] == "edit") & out["delta_raw"].notna()]
    expected = np.where(edits["delta_raw"] >= new_rule.tau_raw, "semantic_edit", "harmless_regen")
    if not (edits["label"].to_numpy() == expected).all():
        raise ValueError("label_median does not match the median in the rule file")
    return out, new_rule.to_dict()


def main() -> None:
    source = ROOT / "data" / "labeled.parquet"
    rule = json.loads(source.with_suffix(".json").read_text(encoding="utf-8"))
    out, new_rule = median_labels(pd.read_parquet(source), rule)
    semantic = out[out["label"] == "semantic_edit"]
    with ThreadPoolExecutor(4) as pool:
        grids = list(pool.map(lambda r: mask_grid(load_mask(ROOT / r.mask_path, r.mask_kind)),
                              semantic.itertuples()))
    target = ROOT / "data" / "labeled_median.parquet"
    out.to_parquet(target, index=False)
    np.savez_compressed(target.with_suffix(".grids.npz"),
                        ids=np.array(semantic["image_id"].tolist()), grids=np.stack(grids))
    target.with_suffix(".json").write_text(json.dumps(new_rule, indent=2), encoding="utf-8")
    print("rule:", json.dumps(new_rule))
    print(out.groupby(["dataset", "split", "kind", "label"]).size().to_string())


if __name__ == "__main__":
    main()
