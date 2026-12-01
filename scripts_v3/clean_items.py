"""Remove training and validation photos that look like any test photo, old or new.

python scripts_v3/clean_items.py

Ids cannot find every copy, because UltraEdit has its own ids. Each reference photo is compared by PDQ hash
(near-identical images) and by DINOv2 CLS features (the same scene after other processing). A photo is removed
if either is close, together with every made-up edit that uses it. This check uses no edit and no model score
of this project. Photos in validation that look like a training photo are removed from training too.
Writes data/v3/items_clean.parquet and outputs/v3/checks/near_duplicates.csv.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

PDQ_LIMIT = 60        # out of 256 bits. PDQ calls 31 or less a match, so this is deliberately wider.
CLS_LIMIT = 0.90      # cosine similarity. Also deliberately wide: removing a few extra photos does no harm.
NEW_TESTS = ("fragfake", "sagid_fresh", "humanedit")


def test_references() -> pd.DataFrame:
    """One row per reference photo of every test set. Only reference photos are opened."""
    old = pd.read_parquet(ROOT / "data" / "manifest.parquet", columns=["split", "ref_id", "ref_path"])
    parts = [old[~old["split"].isin(["train", "val"])]]
    parts += [pd.read_csv(ROOT / "data" / "v3" / n / "pairs.csv", usecols=["ref_id", "ref_path"])
              for n in NEW_TESTS]
    return pd.concat(parts).drop_duplicates("ref_id")[["ref_id", "ref_path"]].reset_index(drop=True)


def pdq_bits(img: Image.Image) -> np.ndarray:
    import pdqhash

    return pdqhash.compute(np.asarray(img))[0].astype(np.uint8)


def describe(paths: list[str], net: DinoBackbone, batch: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """(PDQ bits, unit CLS features). Every photo must be readable."""
    def load(p: str):
        with Image.open(ROOT / p) as im:
            img = canonical(im)
        return pdq_bits(img), img

    bits, feats = [], []
    with ThreadPoolExecutor(4) as pool:
        for s in range(0, len(paths), batch):
            loaded = list(pool.map(load, paths[s:s + batch]))
            bits += [b for b, _ in loaded]
            feats.append(net.extract([im for _, im in loaded])[:, 0].astype(np.float32))
            if s // batch % 20 == 0:
                print(f"  {s + len(loaded)}/{len(paths)}", flush=True)
    f = np.concatenate(feats)
    return np.stack(bits), f / np.linalg.norm(f, axis=1, keepdims=True)


def close_pairs(a_bits, a_cls, b_bits, b_cls, block: int = 512) -> list[tuple[int, int, int, float]]:
    """(index in a, index in b, PDQ distance, cosine) for every pair that is close by either measure."""
    out = []
    b_sign = b_bits.astype(np.float32) * 2 - 1
    for s in range(0, len(a_bits), block):
        sign = a_bits[s:s + block].astype(np.float32) * 2 - 1
        pdq = np.round((a_bits.shape[1] - sign @ b_sign.T) / 2)
        cos = a_cls[s:s + block] @ b_cls.T
        for i, j in zip(*np.nonzero((pdq <= PDQ_LIMIT) | (cos >= CLS_LIMIT))):
            out.append((int(i) + s, int(j), int(pdq[i, j]), float(cos[i, j])))
    return out


def remove_photos(items: pd.DataFrame, sources: set[str]) -> pd.DataFrame:
    """Drops the photos and every made-up edit that uses one of them as its donor."""
    return items[~items["source_id"].isin(sources) & ~items["donor_source"].isin(sources)]


def main() -> None:
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    items = pd.read_parquet(ROOT / "data" / "v3" / "items.parquet")
    refs = items[items["label"] == "ref"].reset_index(drop=True)
    tests = test_references()
    print(f"train and validation photos: {len(refs)}, test photos: {len(tests)}", flush=True)
    net = DinoBackbone("facebook/dinov2-small", 224)
    r_bits, r_cls = describe(refs["ref_path"].tolist(), net)
    t_bits, t_cls = describe(tests["ref_path"].tolist(), net)

    rows = [{"check": "test", "photo": refs.at[i, "ref_id"], "source_id": refs.at[i, "source_id"],
             "dataset": refs.at[i, "dataset"], "split": refs.at[i, "split"], "other": tests.at[j, "ref_id"],
             "path": refs.at[i, "ref_path"], "other_path": tests.at[j, "ref_path"], "pdq": p, "cosine": c}
            for i, j, p, c in close_pairs(r_bits, r_cls, t_bits, t_cls)]
    train, val = (np.flatnonzero(refs["split"] == s) for s in ("train", "val"))
    rows += [{"check": "val", "photo": refs.at[train[i], "ref_id"], "source_id": refs.at[train[i], "source_id"],
              "dataset": refs.at[train[i], "dataset"], "split": "train", "other": refs.at[val[j], "ref_id"],
              "path": refs.at[train[i], "ref_path"], "other_path": refs.at[val[j], "ref_path"], "pdq": p,
              "cosine": c}
             for i, j, p, c in close_pairs(r_bits[train], r_cls[train], r_bits[val], r_cls[val])]
    found = pd.DataFrame(rows, columns=["check", "photo", "source_id", "dataset", "split", "other", "path",
                                        "other_path", "pdq", "cosine"])
    out = ROOT / "outputs" / "v3" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    found.sort_values("cosine", ascending=False).to_csv(out / "near_duplicates.csv", index=False)
    print(found.groupby(["check", "dataset", "split"]).agg(
        photos=("source_id", "nunique"), pdq_close=("pdq", lambda s: int((s <= PDQ_LIMIT).sum())),
        cls_close=("cosine", lambda s: int((s >= CLS_LIMIT).sum()))).to_string() if len(found) else "none found")
    clean = remove_photos(items, set(found["source_id"]))
    clean.to_parquet(ROOT / "data" / "v3" / "items_clean.parquet", index=False)
    print(f"DONE photos removed={found['source_id'].nunique()} images {len(items)} -> {len(clean)}")
    print(clean.groupby(["split", "dataset", "label"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
