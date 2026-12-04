"""Download the fresh v4 test set (D1 in docs_v4/PLAN_v4.md). Nothing here is scored or looked at by a model.

python scripts_v4/get_fresh.py humanedit [--limit 20]
python scripts_v4/get_fresh.py sagid [--limit 20]
python scripts_v4/get_fresh.py fragfake [--limit 20]

The same three kinds of test as v3's new tests, with the same sizes and rules, but other photos and other
seeds. A photo is blocked if v2 used it, if any v3 test uses it, if v3 training or validation uses it (as a
photo or as a donor), or if another fresh set already took it. HumanEdit is taken only from parquet files
that v3 never sampled. Files go to data/v4/fresh/<name>/ and each step writes pairs.csv there. Rerun to resume.
"""
from pathlib import Path
import argparse
import io
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.sources import coco_id, sagid_source_id  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v3 import get_data as v3  # noqa: E402

BASE = ROOT / "data" / "v4" / "fresh"
SEED = 4040                     # v3 used 2522 and its neighbours
SETS = ("humanedit", "sagid", "fragfake")
COUNTS = {"fragfake": 250, "sagid": 450, "humanedit": 900}     # the same sizes as v3's new tests
MAX_GB = 6.0


def check_space() -> None:
    total = sum(f.stat().st_size for f in BASE.rglob("*") if f.is_file()) / 1e9 if BASE.exists() else 0
    if total > MAX_GB:
        raise SystemExit(f"stopped: data/v4/fresh uses {total:.1f} GB, the limit is {MAX_GB} GB")


v3.check_space = check_space        # run_jobs of v3 calls it; here it must watch the v4 folder


def write_pairs(name: str, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    if df.empty or df["image_id"].duplicated().any():
        raise SystemExit("no pairs, or duplicate image_id values")
    for col in ("ref_path", "query_path", "mask_path"):
        df[col] = [Path(p).relative_to(ROOT).as_posix() if p else "" for p in df[col]]
    tmp = BASE / name / "pairs.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, BASE / name / "pairs.csv")
    print(f"DONE {name}: pairs={len(df)} photos={df['source_id'].nunique()}")


def blocked(skip: str = "") -> set[str]:
    """Every photo id that v2 or v3 used in any role, and the photos of the other fresh sets."""
    train = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet", columns=["source_id", "donor_source"])
    out = v3.used_by_v2() | v3.used_by_new_tests() | set(train["source_id"]) | set(train["donor_source"])
    for name in SETS:
        path = BASE / name / "pairs.csv"
        if name != skip and path.is_file():
            out |= set(pd.read_csv(path)["source_id"])
    return out - {""}


def v3_humanedit_files(files: list[str]) -> list[str]:
    """The parquet files that v3 sampled for its HumanEdit test (the same rule as get_data.py)."""
    return [files[i] for i in np.unique(np.linspace(0, len(files) - 1, 12).round().astype(int))]


def humanedit(limit: int) -> None:
    repo, want = "BryanW/HumanEdit", limit or COUNTS["humanedit"]
    out, rows, seen = BASE / "humanedit" / "files", [], set()
    files = v3.repo_parquet(repo, "data/train-")
    unused = [f for f in files if f not in set(v3_humanedit_files(files))]
    picked = [unused[i] for i in np.unique(np.linspace(0, len(unused) - 1, 12).round().astype(int))]
    if limit:
        picked = picked[::6]
    print(f"HumanEdit files: {len(files)}, never sampled by v3: {len(unused)}, used here: {len(picked)}", flush=True)
    per_file = int(np.ceil(want / len(picked)))
    stop = blocked("humanedit")
    for f, _, table in v3.row_groups(repo, picked, SEED + 2):
        table = [table[i] for i in np.random.default_rng(SEED + 2).permutation(len(table))]
        taken = 0
        for r in table:
            source = v3.humanedit_source(r["IMAGE_ID"])
            if source in seen or source in stop or len(rows) >= want or taken >= per_file:
                continue
            ref, query, mask = (out / f"{r['IMAGE_ID']}_{k}.png" for k in ("ref", "edit", "mask"))
            with Image.open(io.BytesIO(r["MASK_IMG"]["bytes"])) as m:
                if m.mode != "RGBA":
                    continue
                alpha = m.getchannel("A")
            share = float((np.asarray(alpha) < 128).mean())
            if not 0.0005 < share < 0.98:
                continue
            if not (ref.is_file() and query.is_file()):
                original = canonical(Image.open(io.BytesIO(r["INPUT_IMG"]["bytes"])))
                edited = canonical(Image.open(io.BytesIO(r["OUTPUT_IMG"]["bytes"])))
                v3.save_png(original, ref)
                v3.save_png(v3.remove_watermark(edited, original), query)
            if not mask.is_file():
                v3.save_png(Image.merge("RGBA", (*Image.new("RGB", alpha.size).split(), alpha)), mask)
            seen.add(source)
            taken += 1
            rows.append({"dataset": "humanedit", "source_id": source, "ref_id": f"fresh_humanedit/{r['IMAGE_ID']}_ref",
                         "image_id": f"fresh_humanedit/{r['IMAGE_ID']}", "ref_path": ref, "query_path": query,
                         "mask_path": mask, "mask_kind": "alpha", "generator": "dalle2",
                         "edit_type": r["EDITING_TYPE"], "mask_flag": r["MASK"]})
        print(f"{Path(f).name}: {len(rows)}/{want}", flush=True)
        check_space()
        if len(rows) >= want:
            break
    write_pairs("humanedit", rows)


def sagid(limit: int) -> None:
    os.environ["KAGGLEHUB_CACHE"] = str(BASE / "sagid" / "raw")
    os.environ["KAGGLEHUB_VERBOSITY"] = "error"
    import kagglehub
    from is_mlph.utils.config import load_config

    handle = load_config()["sagid"]["handle"]
    df = pd.read_csv(ROOT / "data" / "sagi_d" / "sagid.csv")
    df = df[df["split"] == "test"].copy()
    df["source_id"] = df["src_path"].map(sagid_source_id)
    df = df[~df["source_id"].isin(blocked("sagid"))]
    print(f"unused SAGI-D test photos: {df['source_id'].nunique()}", flush=True)
    sources = np.random.default_rng(SEED + 1).permutation(np.sort(df["source_id"].unique()))
    chosen = df[df["source_id"].isin(sources[:limit or COUNTS["sagid"]])]
    files = BASE / "sagid" / "files"

    def rel(p: str) -> str:
        return p.replace("\\", "/").split("/", 1)[1]

    paths = list(dict.fromkeys(rel(p) for c in ("src_path", "img_path", "mask_path") for p in chosen[c]))
    masks = {rel(p) for p in chosen["mask_path"]}

    def local(path: str) -> Path:
        return files / (path.replace("/", "__").rsplit(".", 1)[0] + ".png")

    def fetch(path):
        target, note = local(path), local(path).with_suffix(".size")
        if target.is_file() and note.is_file():
            return
        raw = Path(v3.retry(lambda: kagglehub.dataset_download(handle, path=path)))
        with Image.open(raw) as im:
            size = im.size
            if path in masks:
                saved = im.convert("L").resize(canonical(im).size, Image.Resampling.NEAREST)
            else:
                saved = canonical(im)
        v3.atomic_write(note, f"{size[0]}x{size[1]}".encode())
        v3.save_png(saved, target)
        with Image.open(target) as check:
            same = check.size == saved.size and check.convert(saved.mode).tobytes() == saved.tobytes()
        if not same:
            raise ValueError("the saved copy is not identical")
        raw.unlink()

    v3.run_jobs(paths, fetch, workers=4)
    rows = []
    for r in chosen.itertuples():
        ref, query, mask = (local(rel(p)) for p in (r.src_path, r.img_path, r.mask_path))
        ref_w, ref_h = ref.with_suffix(".size").read_text().split("x")
        query_w, query_h = query.with_suffix(".size").read_text().split("x")
        rows.append({"dataset": "sagid", "source_id": r.source_id, "ref_id": f"fresh_sagid/{ref.stem}",
                     "image_id": f"fresh_sagid/{query.stem}", "ref_path": ref, "query_path": query,
                     "mask_path": mask, "mask_kind": "white", "edit_type": r.type,
                     "generator": f"{r.inpainting_model}|{r.diffusion_model}",
                     "ref_w": int(ref_w), "ref_h": int(ref_h), "query_w": int(query_w), "query_h": int(query_h)})
    write_pairs("sagid", rows)


def fragfake(limit: int) -> None:
    from huggingface_hub import HfApi, HfFileSystem

    repo, tools = "Vincent-HKUSTGZ/FragFake", v3.FRAGFAKE_TOOLS
    files = HfApi(token=False).list_repo_files(repo, repo_type="dataset")
    originals = {Path(f).stem: f for f in files if f.startswith("Image/original/")}
    edits: dict[tuple[str, str], list[str]] = {}
    for f in sorted(files):
        part = f.split("/")
        if len(part) == 5 and part[0] == "Image" and part[1] in tools:
            photo = Path(f).stem.rsplit("_", 1)[0]
            if photo in originals:
                edits.setdefault((photo, part[1]), []).append(f)
    stop, rng = blocked("fragfake"), np.random.default_rng(SEED)
    photos, seen = [], set()
    for photo in rng.permutation(sorted(originals)):
        source = coco_id(photo.rsplit("_", 1)[1])
        if source in stop or source in seen or not all((photo, t) in edits for t in tools):
            continue
        seen.add(source)
        photos.append((photo, source))
    print(f"unused photos with all {len(tools)} tools: {len(photos)}", flush=True)
    chosen = photos[:limit or COUNTS["fragfake"]]
    out, rows, jobs = BASE / "fragfake" / "files", [], {}
    for photo, source in chosen:
        ref = out / f"{photo}_ref.png"
        jobs[ref] = originals[photo]
        for tool in tools:
            options = edits[photo, tool]
            remote = options[int(rng.integers(len(options)))]
            query = out / tool / f"{Path(remote).stem}.png"
            jobs[query] = remote
            rows.append({"dataset": "fragfake", "source_id": source, "ref_id": f"fresh_fragfake/{photo}_ref",
                         "image_id": f"fresh_fragfake/{tool}/{Path(remote).stem}", "ref_path": ref,
                         "query_path": query, "mask_path": "", "mask_kind": "", "generator": tool,
                         "edit_type": f"{remote.split('/')[2]}_{remote.split('/')[3]}"})

    def fetch(item):
        path, remote = item
        if not path.is_file():
            data = v3.retry(lambda: HfFileSystem(token=False).cat_file(f"datasets/{repo}/{remote}"))
            v3.save_png(canonical(Image.open(io.BytesIO(data))), path)

    v3.run_jobs(list(jobs.items()), fetch, workers=6)
    write_pairs("fragfake", rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=SETS)
    ap.add_argument("--limit", type=int, default=0, help="smoke test with this many photos")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    if args.limit:      # a smoke test never mixes with the real set
        global BASE
        BASE = BASE.parent / "fresh_smoke"
    globals()[args.step](args.limit)


if __name__ == "__main__":
    main()
