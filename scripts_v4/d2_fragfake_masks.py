"""D2 (POST-HOC): approximate edit masks for FragFake, which has none, and v3's localization against them.

python scripts_v4/d2_fragfake_masks.py diff      # cell differences of every pair (cache/v4/posthoc_v3_d2/)
python scripts_v4/d2_fragfake_masks.py report    # fit on validation, check on HumanEdit, apply to FragFake

Approximate mask: reference and edit are made exactly as in v3 (canonical, then 448x448), blurred, and compared
in CIE Lab. D = mean colour difference of each cell of a 16x16 grid. A cell counts as edited if
    D > median(D) + k * max(MAD(D), floor)
so a whole-image editor that changes the background a little is measured against its own background level.
k and floor are fitted on VALIDATION edits with true masks (PIPE and SAGI-D, inpainting), by the mean IoU with
v3's target cells. The quality of the approximation is then measured on HumanEdit's true masks (another editor,
not used for fitting). Pairs whose approximate mask is empty or covers more than half the image are left out.
FragFake results are reported separately and labelled approximate; they are never mixed with the true-mask ones.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np
import pandas as pd
from PIL import ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import model_input  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v3.recipes import Job, Maker  # noqa: E402
from is_mlph_v3.results import image_iou, targets  # noqa: E402
from is_mlph_v3.store import Store  # noqa: E402
from scripts_v4.posthoc_v3_tables import localization_tables  # noqa: E402

CACHE = ROOT / "cache" / "v4" / "posthoc_v3_d2"
OUT = ROOT / "outputs" / "v4" / "posthoc_v3" / "d2_fragfake_approx"
GRID, SIZE = 16, 448
KS = (1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15)
FLOORS = (0.25, 0.5, 1.0, 2.0, 4.0)
MAX_COVER = 0.5


def lab(img) -> np.ndarray:
    """CIE Lab (L 0-100). OpenCV converts float RGB in 0-1 with the standard D65 formulas."""
    import cv2
    return cv2.cvtColor(np.asarray(img.filter(ImageFilter.GaussianBlur(2)), np.float32) / 255, cv2.COLOR_RGB2LAB)


def cell_difference(ref_path: str, query_path: str) -> np.ndarray:
    maker = Maker(ref_path)
    ref = model_input(maker.ref, SIZE)
    query = model_input(maker.make(Job("q", "file", query_path=query_path)).image, SIZE)
    delta = np.linalg.norm(lab(ref) - lab(query), axis=2)
    f = SIZE // GRID
    return delta.reshape(GRID, f, GRID, f).mean((1, 3)).astype(np.float32)


def pairs() -> pd.DataFrame:
    val = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    val = val[(val["split"] == "val") & (val["label"] == "semantic_edit") & (val["recipe"] == "file")
              & (val["mask_path"] != "")].assign(role="fit")
    test = pd.read_parquet(ROOT / "data" / "v3" / "test_new.parquet")
    test = test[(test["label"] == "semantic_edit") & test["set"].isin(["humanedit", "fragfake"])]
    test = test.assign(role=np.where(test["set"] == "humanedit", "check", "apply"))
    return pd.concat([val, test], ignore_index=True)


def diff_step(workers: int) -> None:
    require_frozen()
    todo = pairs()
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "differences.parquet"
    done = pd.read_parquet(out) if out.is_file() else pd.DataFrame(columns=["image_id", "diff"])
    todo = todo[~todo["image_id"].isin(set(done["image_id"]))]
    print(f"pairs to do {len(todo)}, done {len(done)}", flush=True)
    rows = list(todo[["image_id", "ref_path", "query_path"]].itertuples(index=False))
    for s in range(0, len(rows), 200):
        chunk = rows[s:s + 200]
        with ThreadPoolExecutor(workers) as pool:
            diffs = list(pool.map(lambda r: cell_difference(r.ref_path, r.query_path).tobytes(), chunk))
        done = pd.concat([done, pd.DataFrame({"image_id": [r.image_id for r in chunk], "diff": diffs})])
        done.to_parquet(CACHE / "tmp", index=False)
        (CACHE / "tmp").replace(out)
        print(f"{s + len(chunk)}/{len(rows)}", flush=True)
    print("DONE diff")


def approx(diff: np.ndarray, k: float, floor: float) -> np.ndarray:
    """[N, G, G] differences -> [N, G, G] edited cells (bool)."""
    flat = diff.reshape(len(diff), -1)
    med = np.median(flat, 1)
    mad = np.median(np.abs(flat - med[:, None]), 1)
    return diff > (med + k * np.maximum(mad, floor))[:, None, None]


def with_grids(frame: pd.DataFrame) -> pd.DataFrame:
    stores = {"fit": Store(ROOT / "cache" / "v3" / "train_448"), "check": Store(ROOT / "cache" / "v3" / "test_new_448")}
    frame = frame.copy()
    frame["grid"] = [stores[r].grid(i) if r in stores else None for i, r in zip(frame["image_id"], frame["role"])]
    return frame


def report(n: int) -> None:
    frozen = require_frozen()
    frame = pairs().merge(pd.read_parquet(CACHE / "differences.parquet"), on="image_id", validate="one_to_one")
    frame = with_grids(frame)
    diff = np.stack([np.frombuffer(b, np.float32).reshape(GRID, GRID) for b in frame["diff"]])
    fit, check = (frame["role"] == "fit").to_numpy(), (frame["role"] == "check").to_numpy()
    grid_rows = []
    for role, use in (("fit", fit), ("check", check)):
        target = targets(frame[use], GRID)
        for k in KS:
            for floor in FLOORS:
                ious = image_iou(approx(diff[use], k, floor), target)
                grid_rows.append({"role": role, "k": k, "floor": floor, "mean_iou": float(ious.mean()),
                                  "edits": int(use.sum())})
    search = pd.DataFrame(grid_rows)
    best = search[search["role"] == "fit"].sort_values("mean_iou", ascending=False).iloc[0]
    k, floor = float(best["k"]), float(best["floor"])
    quality = search[(search["k"] == k) & (search["floor"] == floor)]
    print(f"chosen on validation: k={k}, floor={floor}\n{quality.to_string(index=False)}", flush=True)

    # FragFake: approximate masks, then v3 and v2 against them (scores from v3's final evaluation)
    apply = frame[frame["role"] == "apply"].reset_index(drop=True)
    cells = approx(diff[(frame["role"] == "apply").to_numpy()], k, floor)
    apply["cover"] = cells.mean((1, 2))
    apply["grid"] = list(cells.astype(np.float32))
    scores = pd.read_parquet(ROOT / "outputs" / "v3" / "final_new" / "scores.parquet")
    keep = [c for c in scores.columns if c.endswith("__map") or c in ("image_id", "v2_map", "source_id")]
    usable = apply[(apply["cover"] > 0) & (apply["cover"] <= MAX_COVER)].drop(columns=["source_id"])
    usable = usable.merge(scores[keep], on="image_id", validate="one_to_one")
    usable["size"] = pd.cut(usable["cover"], [0, 0.03, 0.15, 1.01], right=False,
                            labels=["small (under 3%)", "medium (3-15%)", "large (over 15%)"]).astype(str)
    cover = apply.groupby("generator")["cover"].describe()[["count", "mean", "50%"]].join(
        apply.assign(empty=apply["cover"] == 0, too_large=apply["cover"] > MAX_COVER)
        .groupby("generator")[["empty", "too_large"]].mean())
    print(f"\nFragFake approximate masks per editor:\n{cover.round(3).to_string()}", flush=True)
    tables, diffs = [], []
    for by in ("size", "generator"):
        t, d = localization_tables(usable, frozen["models"], frozen["map_cuts"], by, n)
        tables.append(t.assign(grouped_by=by))
        diffs.append(d.assign(grouped_by=by))
    loc = pd.concat(tables)
    OUT.mkdir(parents=True, exist_ok=True)
    search.to_csv(OUT / "mask_rule_search.csv", index=False)
    cover.to_csv(OUT / "fragfake_mask_cover.csv")
    loc.to_csv(OUT / "localization_approx.csv", index=False)
    pd.concat(diffs).to_csv(OUT / "localization_approx_differences.csv", index=False)
    (OUT / "about.json").write_text(json.dumps({
        "post_hoc": True, "approximate": True,
        "what": "D2: v3 and v2 localization on FragFake against approximate masks from image differences",
        "rule": f"cell edited if D > median(D) + k * max(MAD(D), floor), k={k}, floor={floor}, chosen on validation",
        "fit_edits": int(fit.sum()), "check_edits": int(check.sum()),
        "check_iou_against_true_masks": float(quality[quality["role"] == "check"]["mean_iou"].iloc[0]),
        "fragfake_edits": len(apply), "fragfake_usable": len(usable), "max_cover": MAX_COVER, "resamples": n},
        indent=2), encoding="utf-8")
    print(loc[(loc["grouped_by"] == "size")].pivot_table(index=["metric", "grid", "method"], columns="size",
                                                          values="value").round(3).to_string())
    print(f"DONE {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["diff", "report"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resamples", type=int, default=1000)
    args = ap.parse_args()
    diff_step(args.workers) if args.step == "diff" else report(args.resamples)


if __name__ == "__main__":
    main()
