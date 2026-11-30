"""Build the manifest (parquet) and run the leakage checks.

python scripts/build_manifest.py --partial   # files downloaded so far -> data/manifest_partial.parquet
python scripts/build_manifest.py             # needs the finished SAGI-D subset -> data/manifest.parquet

Edits get the label 'pending' here. Phase 1 replaces it with harmless_regen or semantic_edit.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import math
import sys

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import BENIGN, SIZE_MATCH, size_match_op  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.quality import black_shares, is_black_fill  # noqa: E402
from is_mlph.data.sources import sagid_source_id  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

CFG = load_config()
DATA = ROOT / CFG["paths"]["data"]
TRAIN_SPLITS = ("train", "val")


def sagid_rows(external: set[str]) -> tuple[list[dict], int]:
    """Returns the rows and the number of edits whose files are not on disk yet."""
    root = DATA / "sagi_d" / "raw" / "datasets" / CFG["sagid"]["handle"]
    df = pd.read_csv(DATA / "sagi_d" / "selection.csv")
    df["source_id"] = df["src_path"].map(sagid_source_id)
    overlap = df["split"].isin(TRAIN_SPLITS) & df["source_id"].isin(external)
    print(f"SAGI-D: removed {int(overlap.sum())} train/val edits whose photo is in an external test set")
    rows, missing = [], 0
    for r in df[~overlap].itertuples():
        ref, query, mask = (root / p.replace("\\", "/").split("/", 1)[1]
                            for p in (r.src_path, r.img_path, r.mask_path))
        if not (ref.is_file() and query.is_file() and mask.is_file()):
            missing += 1
            continue
        rows.append({"dataset": "sagi_d", "split": r.split, "source_id": r.source_id,
                     "ref_id": f"sagid/{ref.stem}", "image_id": f"sagid/{query.stem}",
                     "ref_path": ref, "query_path": query, "mask_path": mask, "mask_kind": "white",
                     "generator": f"{r.inpainting_model}|{r.diffusion_model}", "edit_type": r.type, "turn": 1})
    return rows, missing


def magicbrush_rows() -> list[dict]:
    base = DATA / "magicbrush"
    rows = []
    for r in pd.read_csv(base / "pairs.csv").itertuples():
        # from turn 2 on, the reference is an earlier edit, so each row gets its own reference id
        rows.append({"dataset": "magicbrush", "split": "external_test", "source_id": r.source_id,
                     "ref_id": f"magicbrush/{r.name}_ref", "image_id": f"magicbrush/{r.name}",
                     "ref_path": base / "files" / r.source_img, "query_path": base / "files" / r.target_img,
                     "mask_path": base / "files" / r.mask_img, "mask_kind": "alpha",
                     "generator": "magicbrush", "edit_type": "instruction", "turn": r.turn_index})
    return rows


def opensdi_rows() -> list[dict]:
    base = DATA / "opensdi"
    return [{"dataset": "opensdi", "split": "external_test", "source_id": f"opensdi_{r.id}",
             "ref_id": f"opensdi/{r.id}_ref", "image_id": f"opensdi/{r.id}",
             "ref_path": base / r.real, "query_path": base / r.fake, "mask_path": base / r.mask,
             "mask_kind": "white", "generator": "flux", "edit_type": "partial", "turn": 1}
            for r in pd.read_csv(base / "pairs.csv", dtype={"id": str}).itertuples()]


def tgif2_rows() -> list[dict]:
    """Empty when the pairs are not ready. The final build refuses that (see main)."""
    base = DATA / "tgif2"
    if not (base / "pairs.csv").is_file():
        return []
    return [{"dataset": "tgif2", "split": "external_test", "source_id": r.source_id,
             "ref_id": f"tgif2/{r.photo}_ref", "image_id": f"tgif2/{r.name}",
             "ref_path": base / "files" / r.ref, "query_path": base / "files" / r.query,
             "mask_path": base / "files" / r.mask, "mask_kind": "white", "generator": "flux1filldev",
             "edit_type": f"sp_{r.mask_type}", "turn": 1}
            for r in pd.read_csv(base / "pairs.csv").itertuples(index=False)]


def harmless_rows(edits: list[dict]) -> tuple[list[dict], int]:
    """Two VAE copies per SAGI-D photo that is in the manifest. Returns (rows, photos without copies).

    The mask is the one make_harmless.py used. For the full copy it only sets the CLIP crop, so that
    its delta is measured on the same area as the spliced copy and one real edit.
    """
    from scripts.make_harmless import is_done, plan

    photos = {r["ref_path"]: r for r in edits}
    jobs = plan(pd.read_csv(DATA / "sagi_d" / "selection.csv"),
                DATA / "sagi_d" / "raw" / "datasets" / CFG["sagid"]["handle"], DATA / "harmless")
    rows, missing = [], 0
    for job in jobs:
        base = photos.get(job["ref"])
        if base is None:        # removed because of overlap, or not downloaded yet
            continue
        if not is_done(job):
            missing += 1
            continue
        for kind in ("full", "spliced"):
            rows.append({**base, "image_id": f"{base['ref_id']}!vae_{kind}", "query_path": job[kind],
                         "mask_path": job["mask"], "mask_kind": "white", "generator": "sd_vae_ft_mse",
                         "edit_type": f"vae_{kind}", "kind": "harmless"})
    return rows, missing


def measure(row: dict) -> dict | None:
    """Add sizes, the shape difference and the edited area. None if a file cannot be read."""
    try:
        mask = load_mask(row["mask_path"], row["mask_kind"])
        with Image.open(row["ref_path"]) as a, Image.open(row["query_path"]) as b:
            (rw, rh), (qw, qh) = a.size, b.size
            # only real edits can be failed generations; harmless copies are not edits
            black = is_black_fill(*black_shares(a, b, mask)) if row["kind"] == "edit" else False
        area = float(mask.mean())
    except OSError as exc:
        print(f"unreadable, left out: {row['image_id']} ({exc})")
        return None
    return {**row, "black_fill": black, "ref_w": rw, "ref_h": rh, "query_w": qw, "query_h": qh, "edit_area_fraction": area,
            "aspect_diff": abs(math.log((qw / qh) / (rw / rh)))}


def drop_black_fills(edits: pd.DataFrame) -> pd.DataFrame:
    """Remove edits filled with black (see quality.py), and print the counts for every dataset.

    Harmless copies of a photo that has no real edit left are removed too. Otherwise the photo would
    have harmless pairs but no benign pairs.
    """
    real = edits[edits["kind"] == "edit"]
    counts = real.groupby(["dataset", "split", "edit_type"])["black_fill"].agg(["sum", "size"])
    print("edits removed because the masked area is filled with black (sum) out of all (size):")
    print(counts[counts["sum"] > 0].to_string() if (counts["sum"] > 0).any() else "none")
    kept = edits[~edits["black_fill"].astype(bool)]
    with_edit = set(kept.loc[kept["kind"] == "edit", "ref_id"])
    kept = kept[kept["ref_id"].isin(with_edit)]
    print(f"black-filled edits removed: {int(real['black_fill'].sum())}; photos left without any edit: "
          f"{real['ref_id'].nunique() - len(with_edit)}")
    return kept.drop(columns="black_fill").reset_index(drop=True)


def add_benign(edits: pd.DataFrame) -> pd.DataFrame:
    """Every reference gets all benign variants. They are made from ref_path, so no files are stored.

    edits may also hold harmless copies. They keep kind 'harmless' and never set the size_match size.
    """
    refs = edits[edits["kind"] == "edit"].drop_duplicates("ref_id").assign(kind="benign")
    parts = [edits.assign(op="none", label="pending")]
    for op in BENIGN:
        parts.append(refs.assign(image_id=refs["ref_id"] + "#" + op, op=op, label="benign",
                                 query_path=refs["ref_path"], mask_path="", mask_kind="", generator="none",
                                 edit_type="none", edit_area_fraction=0.0,
                                 query_w=refs["ref_w"], query_h=refs["ref_h"], aspect_diff=0.0))
    # one more benign variant per reference, resized like one of its edits (see DECISIONS.md)
    ops = [size_match_op(r.ref_id, (r.ref_w, r.ref_h), (r.query_w, r.query_h)) for r in refs.itertuples()]
    sizes = [tuple(int(v) for v in op.split(":")[1].split("x")) for op in ops]
    parts.append(refs.assign(image_id=refs["ref_id"] + "#" + SIZE_MATCH, op=ops, label="benign",
                             query_path=refs["ref_path"], mask_path="", mask_kind="", generator="none",
                             edit_type="none", edit_area_fraction=0.0, query_w=[s[0] for s in sizes],
                             query_h=[s[1] for s in sizes], aspect_diff=0.0))
    return pd.concat(parts, ignore_index=True)


def check_leakage(df: pd.DataFrame) -> None:
    """Raises if a source photo used for training or tuning appears in any other split or dataset."""
    if df["image_id"].duplicated().any():
        raise ValueError("duplicate image_id values")
    ids = {split: set(g["source_id"]) for split, g in df.groupby("split")}
    for split in TRAIN_SPLITS:
        for other, values in ids.items():
            shared = ids.get(split, set()) & values if other != split else set()
            if shared:
                raise ValueError(f"{len(shared)} photos are in both {split} and {other}: {sorted(shared)[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()

    tgif2 = tgif2_rows()
    print(f"TGIF2 edits: {len(tgif2)}")
    if not tgif2 and not args.partial:
        # without this list, SAGI-D training photos could also be TGIF2 test photos
        raise SystemExit("The TGIF2 pairs are missing, so the overlap cannot be checked. "
                         "Finish download_tgif2.py, or use --partial.")
    external = magicbrush_rows() + opensdi_rows() + tgif2
    sagid, missing = sagid_rows({r["source_id"] for r in external})
    print(f"SAGI-D edits with all files: {len(sagid)}, still missing: {missing}")
    if missing and not args.partial:
        raise SystemExit("The SAGI-D subset is not complete. Finish the download, or use --partial.")

    real_edits = [{**r, "kind": "edit"} for r in sagid + external]
    harmless, no_copies = harmless_rows(real_edits[:len(sagid)])
    print(f"harmless copies: {len(harmless)}, SAGI-D photos without copies yet: {no_copies}")
    if no_copies and not args.partial:
        raise SystemExit("The harmless copies are not complete. Finish make_harmless.py, or use --partial.")

    with ThreadPoolExecutor(4) as pool:
        measured = [r for r in pool.map(measure, real_edits + harmless) if r is not None]
    edits = drop_black_fills(pd.DataFrame(measured))
    for col in ("ref_path", "query_path", "mask_path"):
        edits[col] = [Path(p).relative_to(ROOT).as_posix() for p in edits[col]]

    df = add_benign(edits)
    check_leakage(df)
    out = DATA / ("manifest_partial.parquet" if args.partial else "manifest.parquet")
    df.to_parquet(out, index=False)
    print(f"leakage check passed; wrote {out.name} with {len(df)} rows")
    print(df.groupby(["dataset", "split", "kind"]).agg(rows=("image_id", "size"),
                                                       photos=("source_id", "nunique")))

    edits = edits[edits["kind"] == "edit"].copy()
    print("\nedits: size and shape of reference and query, and edited area")
    edits["same_size"] = (edits["ref_w"] == edits["query_w"]) & (edits["ref_h"] == edits["query_h"])
    edits["first_turn"] = edits["turn"] == 1
    print(edits.groupby(["dataset", "first_turn"]).agg(
        edits=("image_id", "size"), same_size=("same_size", "mean"),
        shape_diff_over_2pct=("aspect_diff", lambda s: (s > 0.02).mean()),
        max_shape_diff=("aspect_diff", "max"),
        median_area=("edit_area_fraction", "median"),
        area_over_half=("edit_area_fraction", lambda s: (s > 0.5).mean())).round(3).to_string())


if __name__ == "__main__":
    main()
