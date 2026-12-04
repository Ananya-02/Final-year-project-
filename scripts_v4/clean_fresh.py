"""Remove fresh-test photos that are not really new (D1 in docs_v4/PLAN_v4.md). No model of ours is used.

python scripts_v4/clean_fresh.py

Each fresh reference photo is compared by id, PDQ hash and DINOv2 CLS (v3's wide limits) with:
- every photo v2 used (training, validation and tests),
- every photo of v3's new tests,
- every training and validation photo of v3 (v4 trains on the same photos),
- the other fresh photos (the first one is kept).
Writes outputs/v4/checks/fresh_removed.csv, which build_fresh_items.py reads.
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
from scripts_v4.get_fresh import BASE, SETS  # noqa: E402


def fresh_photos() -> pd.DataFrame:
    parts = [pd.read_csv(BASE / n / "pairs.csv", keep_default_na=False).drop_duplicates("ref_id")[
        ["ref_id", "ref_path", "source_id"]].assign(set=n) for n in SETS]
    return pd.concat(parts, ignore_index=True)


def known_photos() -> pd.DataFrame:
    v2 = pd.read_parquet(ROOT / "data" / "manifest.parquet", columns=["split", "source_id", "ref_id", "ref_path"])
    v2 = v2.drop_duplicates("ref_id").assign(role=lambda d: "v2 " + d["split"].astype(str))
    tests = pd.concat([pd.read_csv(ROOT / "data" / "v3" / n / "pairs.csv", keep_default_na=False,
                                   usecols=["ref_id", "ref_path", "source_id"]).assign(role=f"v3 test {n}")
                       for n in NEW_TESTS]).drop_duplicates("ref_id")
    train = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    train = train[train["label"] == "ref"][["ref_id", "ref_path", "source_id", "split"]]
    train = train.assign(role=lambda d: "v3 " + d["split"])
    cols = ["ref_id", "ref_path", "source_id", "role"]
    return pd.concat([v2[cols], tests[cols], train[cols]], ignore_index=True).drop_duplicates("ref_id")


def main() -> None:
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    fresh, known = fresh_photos(), known_photos().reset_index(drop=True)
    print(f"fresh photos: {len(fresh)}, photos used before: {len(known)}", flush=True)
    train = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet", columns=["source_id", "donor_source"])
    by_id = known.drop_duplicates("source_id").set_index("source_id")["role"]
    donors = set(train["donor_source"]) - {""}
    rows = []
    for r in fresh.itertuples():
        if r.source_id in by_id.index or r.source_id in donors:
            role = by_id.get(r.source_id, "v3 donor")
            rows.append({"ref_id": r.ref_id, "set": r.set, "reason": f"same id as a photo in {role}",
                         "other": r.source_id, "pdq": -1, "cosine": float("nan")})
    net = DinoBackbone("facebook/dinov2-small", 224)
    f_bits, f_cls = describe(fresh["ref_path"].tolist(), net)
    k_bits, k_cls = describe(known["ref_path"].tolist(), net)
    for i, j, p, c in close_pairs(f_bits, f_cls, k_bits, k_cls):
        rows.append({"ref_id": fresh.at[i, "ref_id"], "set": fresh.at[i, "set"], "pdq": p, "cosine": c,
                     "reason": f"looks like a photo in {known.at[j, 'role']}", "other": known.at[j, "ref_id"]})
    for i, j, p, c in close_pairs(f_bits, f_cls, f_bits, f_cls):
        if i > j:
            rows.append({"ref_id": fresh.at[i, "ref_id"], "set": fresh.at[i, "set"], "pdq": p, "cosine": c,
                         "reason": f"looks like a fresh photo in {fresh.at[j, 'set']}",
                         "other": fresh.at[j, "ref_id"]})
    found = pd.DataFrame(rows, columns=["ref_id", "set", "reason", "other", "pdq", "cosine"])
    out = ROOT / "outputs" / "v4" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    found.to_csv(out / "fresh_removed.csv", index=False)
    if len(found):
        print(found.groupby(["set", "reason"])["ref_id"].nunique().to_string())
    left = fresh[~fresh["ref_id"].isin(set(found["ref_id"]))]
    print(f"DONE photos removed={found['ref_id'].nunique()}, photos left: {left.groupby('set').size().to_dict()}")


if __name__ == "__main__":
    main()
