"""Remove new-test photos that are not really new. It compares reference photos only, with no model of ours.

python scripts_v3/clean_tests.py

A photo leaves a new test if, by id or by image (the same wide limits as clean_items.py), it matches:
- a photo of any old test (its v2 results have been seen),
- a photo that v2 used for training or validation (v2 would have an unfair advantage), or
- a photo of another new test (kept only in the first one).
The downloaded files and pairs.csv stay as they are. The photos to leave out go to
outputs/v3/checks/new_tests_removed.csv, which build_test_items.py reads.
"""
from pathlib import Path
import sys

import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v3.clean_items import NEW_TESTS, close_pairs, describe  # noqa: E402
from scripts_v3.get_data import humanedit_source  # noqa: E402


def new_photos() -> pd.DataFrame:
    parts = []
    for name in NEW_TESTS:
        df = pd.read_csv(ROOT / "data" / "v3" / name / "pairs.csv", keep_default_na=False)
        if name == "humanedit":
            df["source_id"] = df["image_id"].str.split("/").str[1].map(humanedit_source)
        parts.append(df.drop_duplicates("ref_id")[["ref_id", "ref_path", "source_id"]].assign(set=name))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    new = new_photos()
    v2 = pd.read_parquet(ROOT / "data" / "manifest.parquet",
                         columns=["dataset", "split", "source_id", "ref_id", "ref_path"])
    v2 = v2.drop_duplicates("ref_id").reset_index(drop=True)
    v2["role"] = v2["split"].map(lambda s: "v2 " + s if s in ("train", "val") else "old test")
    print(f"new-test photos: {len(new)}, v2 photos: {len(v2)}", flush=True)
    by_id = v2.drop_duplicates("source_id").set_index("source_id")["role"]
    rows = [{"ref_id": r.ref_id, "set": r.set, "reason": f"same id as a photo in {by_id[r.source_id]}",
             "other": r.source_id, "pdq": -1, "cosine": float("nan")}
            for r in new.itertuples() if r.source_id in by_id.index]
    net = DinoBackbone("facebook/dinov2-small", 224)
    n_bits, n_cls = describe(new["ref_path"].tolist(), net)
    o_bits, o_cls = describe(v2["ref_path"].tolist(), net)
    for i, j, p, c in close_pairs(n_bits, n_cls, o_bits, o_cls):
        rows.append({"ref_id": new.at[i, "ref_id"], "set": new.at[i, "set"], "pdq": p, "cosine": c,
                     "reason": f"looks like a photo in {v2.at[j, 'role']}", "other": v2.at[j, "ref_id"]})
    for i, j, p, c in close_pairs(n_bits, n_cls, n_bits, n_cls):
        if i > j:      # keep the first one only
            rows.append({"ref_id": new.at[i, "ref_id"], "set": new.at[i, "set"], "pdq": p, "cosine": c,
                         "reason": f"looks like a photo in the new test {new.at[j, 'set']}",
                         "other": new.at[j, "ref_id"]})
    found = pd.DataFrame(rows, columns=["ref_id", "set", "reason", "other", "pdq", "cosine"])
    found.to_csv(ROOT / "outputs" / "v3" / "checks" / "new_tests_removed.csv", index=False)
    if len(found):
        print(found.groupby(["set", "reason"])["ref_id"].nunique().to_string())
    left = new[~new["ref_id"].isin(set(found["ref_id"]))]
    print(f"DONE photos removed={found['ref_id'].nunique()}, photos left: {left.groupby('set').size().to_dict()}")


if __name__ == "__main__":
    main()
