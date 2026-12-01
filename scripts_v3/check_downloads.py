"""Check every downloaded v3 pair: files open, sizes, masks and ids. It never uses a model or a score."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

SETS = ("fragfake", "sagid_fresh", "humanedit", "ultraedit", "pipe")


def look(row) -> dict:
    out = {"image_id": row.image_id, "error": "", "area": np.nan, "aspect": np.nan, "same": False}
    try:
        with Image.open(ROOT / row.ref_path) as a, Image.open(ROOT / row.query_path) as b:
            a.load()
            b.load()
            out["aspect"] = abs(np.log((a.width / a.height) / (b.width / b.height)))
            small = [np.asarray(im.convert("RGB").resize((64, 64)), dtype=np.float32) for im in (a, b)]
        out["same"] = float(np.abs(small[0] - small[1]).max()) == 0
        if row.mask_path:
            out["area"] = float(load_mask(ROOT / row.mask_path, row.mask_kind).mean())
    except Exception as exc:  # listed below, never hidden
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def main() -> None:
    bad, seen = 0, {}
    for name in SETS:
        df = pd.read_csv(ROOT / "data" / "v3" / name / "pairs.csv", keep_default_na=False)
        with ThreadPoolExecutor(2) as pool:
            res = pd.DataFrame(pool.map(look, df.itertuples()))
        errors = res[res["error"] != ""]
        masked = res["area"].notna()
        print(f"{name}: pairs={len(df)} photos={df['source_id'].nunique()} unreadable={len(errors)} "
              f"identical_at_64px={int(res['same'].sum())} aspect_diff_over_2pct={int((res['aspect'] > 0.02).sum())} "
              f"masks={int(masked.sum())} empty_masks={int((res['area'] == 0).sum())} "
              f"area_median={res['area'].median():.3f} under_3pct={int((res['area'] < 0.03).sum())}")
        print("   generators:", df["generator"].value_counts().head(5).to_dict())
        print("   edit types:", df["edit_type"].value_counts().head(8).to_dict())
        for e in errors.head(3).itertuples():
            print("   ", e.image_id, e.error)
        bad += len(errors)
        seen[name] = set(df["source_id"])
        res.to_csv(ROOT / "outputs" / "v3" / "checks" / f"download_{name}.csv", index=False)
    for i, a in enumerate(SETS):
        for b in SETS[i + 1:]:
            if seen[a] & seen[b]:
                print(f"shared photo ids: {a} and {b}: {len(seen[a] & seen[b])}")
    print("DONE unreadable in total:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
