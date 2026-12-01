"""Download the v3 data in small pieces. Every step uses fixed seeds and can resume.

python scripts_v3/get_data.py fragfake [--limit 20]     # new test: 4 unseen edit tools
python scripts_v3/get_data.py sagid_fresh [--limit 20]  # new test: SAGI-D photos that v2 never used
python scripts_v3/get_data.py humanedit [--limit 20]    # new test: human-made edits with masks
python scripts_v3/get_data.py ultraedit [--limit 20]    # training
python scripts_v3/get_data.py pipe [--limit 20]         # training (object removal)

Run the three test sets first: the training sets leave out every photo id that a test set uses. Each
step writes data/v3/<name>/pairs.csv. No model is used to choose the data.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.sources import coco_id, sagid_source_id  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402

BASE = ROOT / "data" / "v3"
SEED = 2522
MAX_GB = 8.0
TESTS = ("fragfake", "sagid_fresh", "humanedit")
FRAGFAKE_TOOLS = ("Gemini-IG", "GoT", "step1xedit", "Flux")
COUNTS = {"fragfake": 250, "sagid_fresh": 450, "humanedit": 900, "ultraedit": 2800, "pipe": 2400}


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_png(image: Image.Image, path: Path) -> None:
    buf = io.BytesIO()
    image.save(buf, "PNG")
    atomic_write(path, buf.getvalue())


def write_pairs(name: str, rows: list[dict]) -> None:
    df = pd.DataFrame(rows)
    if df["image_id"].duplicated().any():
        raise SystemExit("duplicate image_id values")
    for col in ("ref_path", "query_path", "mask_path"):
        df[col] = [Path(p).relative_to(ROOT).as_posix() if p else "" for p in df[col]]
    tmp = BASE / name / "pairs.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, BASE / name / "pairs.csv")
    print(f"DONE {name}: pairs={len(df)} photos={df['source_id'].nunique()}")


def used_by_v2() -> set[str]:
    """Every photo of the first version, including selected photos that were later removed."""
    ids = set(pd.read_parquet(ROOT / "data" / "manifest.parquet", columns=["source_id"])["source_id"])
    selected = pd.read_csv(ROOT / "data" / "sagi_d" / "selection.csv")["src_path"]
    return ids | set(selected.map(sagid_source_id))


def used_by_new_tests(skip: str = "") -> set[str]:
    out: set[str] = set()
    for name in TESTS:
        path = BASE / name / "pairs.csv"
        if name != skip and path.is_file():
            out |= set(pd.read_csv(path)["source_id"])
    return out


def check_space() -> None:
    total = sum(f.stat().st_size for f in BASE.rglob("*") if f.is_file()) / 1e9 if BASE.exists() else 0
    if total > MAX_GB:
        raise SystemExit(f"stopped: data/v3 uses {total:.1f} GB, the limit is {MAX_GB} GB")


def retry(fn, tries: int = 3):
    for attempt in range(tries):
        try:
            return fn()
        except Exception as exc:  # printed below and raised after the last try
            if attempt == tries - 1:
                raise
            print(f"retry after {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            time.sleep(5 * (attempt + 1))


# ---------- new tests ----------
def fragfake(limit: int) -> None:
    from huggingface_hub import HfApi, HfFileSystem

    repo = "Vincent-HKUSTGZ/FragFake"
    files = HfApi(token=False).list_repo_files(repo, repo_type="dataset")
    originals = {Path(f).stem: f for f in files if f.startswith("Image/original/")}
    edits: dict[tuple[str, str], list[str]] = {}
    for f in sorted(files):
        part = f.split("/")
        if len(part) == 5 and part[0] == "Image" and part[1] in FRAGFAKE_TOOLS:
            photo = Path(f).stem.rsplit("_", 1)[0]
            if photo in originals:
                edits.setdefault((photo, part[1]), []).append(f)
    blocked, rng = used_by_v2() | used_by_new_tests("fragfake"), np.random.default_rng(SEED)
    photos, seen = [], set()
    for photo in rng.permutation(sorted(originals)):
        source = coco_id(photo.rsplit("_", 1)[1])
        if source in blocked or source in seen or not all((photo, t) in edits for t in FRAGFAKE_TOOLS):
            continue
        seen.add(source)
        photos.append((photo, source))
    print(f"photos with all {len(FRAGFAKE_TOOLS)} tools that no other set uses: {len(photos)}", flush=True)
    chosen = photos[:limit or COUNTS["fragfake"]]
    out, rows, jobs = BASE / "fragfake" / "files", [], {}
    for photo, source in chosen:
        ref = out / f"{photo}_ref.png"
        jobs[ref] = originals[photo]
        for tool in FRAGFAKE_TOOLS:
            options = edits[photo, tool]
            remote = options[int(rng.integers(len(options)))]
            query = out / tool / f"{Path(remote).stem}.png"
            jobs[query] = remote
            rows.append({"dataset": "fragfake", "source_id": source, "ref_id": f"fragfake/{photo}_ref",
                         "image_id": f"fragfake/{tool}/{Path(remote).stem}", "ref_path": ref,
                         "query_path": query, "mask_path": "", "mask_kind": "", "generator": tool,
                         "edit_type": f"{remote.split('/')[2]}_{remote.split('/')[3]}"})

    def fetch(item):
        path, remote = item
        if not path.is_file():
            data = retry(lambda: HfFileSystem(token=False).cat_file(f"datasets/{repo}/{remote}"))
            save_png(canonical(Image.open(io.BytesIO(data))), path)

    run_jobs(list(jobs.items()), fetch, workers=6)
    write_pairs("fragfake", rows)


def sagid_fresh(limit: int) -> None:
    os.environ["KAGGLEHUB_CACHE"] = str(BASE / "sagid_fresh" / "raw")
    os.environ["KAGGLEHUB_VERBOSITY"] = "error"
    import kagglehub
    from is_mlph.utils.config import load_config

    handle = load_config()["sagid"]["handle"]
    df = pd.read_csv(ROOT / "data" / "sagi_d" / "sagid.csv")
    df = df[df["split"] == "test"].copy()
    df["source_id"] = df["src_path"].map(sagid_source_id)
    df = df[~df["source_id"].isin(used_by_v2() | used_by_new_tests("sagid_fresh"))]
    print(f"unused SAGI-D test photos: {df['source_id'].nunique()}", flush=True)
    sources = np.random.default_rng(SEED + 1).permutation(np.sort(df["source_id"].unique()))
    chosen = df[df["source_id"].isin(sources[:limit or COUNTS["sagid_fresh"]])]   # all edits of each photo
    root = BASE / "sagid_fresh" / "raw" / "datasets" / handle

    def rel(p: str) -> str:
        return p.replace("\\", "/").split("/", 1)[1]

    paths = list(dict.fromkeys(rel(p) for c in ("src_path", "img_path", "mask_path") for p in chosen[c]))

    files = BASE / "sagid_fresh" / "files"
    masks = {rel(p) for p in chosen["mask_path"]}

    def local(path: str) -> Path:
        return files / (path.replace("/", "__").rsplit(".", 1)[0] + ".png")

    def fetch(path):
        target, note = local(path), local(path).with_suffix(".size")
        if target.is_file() and note.is_file():
            return
        raw = Path(retry(lambda: kagglehub.dataset_download(handle, path=path)))
        with Image.open(raw) as im:
            size = im.size
            if path in masks:
                small = canonical(im).size
                saved = im.convert("L").resize(small, Image.Resampling.NEAREST)
            else:
                saved = canonical(im)
        atomic_write(note, f"{size[0]}x{size[1]}".encode())
        save_png(saved, target)
        with Image.open(target) as check:   # the raw file is removed only if the saved copy is identical
            same = check.size == saved.size and check.convert(saved.mode).tobytes() == saved.tobytes()
        if not same:
            raise ValueError("the saved copy is not identical")
        raw.unlink()

    run_jobs(paths, fetch, workers=4)
    rows = []
    for r in chosen.itertuples():
        ref, query, mask = (local(rel(p)) for p in (r.src_path, r.img_path, r.mask_path))
        ref_w, ref_h = ref.with_suffix(".size").read_text().split("x")
        query_w, query_h = query.with_suffix(".size").read_text().split("x")
        rows.append({"dataset": "sagid_fresh", "source_id": r.source_id, "ref_id": f"sagid_fresh/{ref.stem}",
                     "image_id": f"sagid_fresh/{query.stem}", "ref_path": ref, "query_path": query,
                     "mask_path": mask, "mask_kind": "white", "edit_type": r.type,
                     "generator": f"{r.inpainting_model}|{r.diffusion_model}",
                     "ref_w": int(ref_w), "ref_h": int(ref_h), "query_w": int(query_w), "query_h": int(query_h)})
    write_pairs("sagid_fresh", rows)


def row_groups(repo: str, files: list[str], seed: int):
    """Random (file, row group) pairs. Only the group that is needed is downloaded."""
    from huggingface_hub import HfFileSystem
    import pyarrow.parquet as pq

    rng = np.random.default_rng(seed)
    for f in rng.permutation(files):
        fs = HfFileSystem(token=False, block_size=2 ** 22)
        with fs.open(f"datasets/{repo}/{f}", "rb") as fh:
            pf = retry(lambda: pq.ParquetFile(fh))
            groups = rng.permutation(pf.num_row_groups)
            for g in groups[:4]:     # several files, so the sample is not one neighbourhood of the dataset
                yield f, int(g), retry(lambda: pf.read_row_group(int(g), use_threads=False)).to_pylist()


def repo_parquet(repo: str, prefix: str) -> list[str]:
    from huggingface_hub import HfApi

    return sorted(f for f in HfApi(token=False).list_repo_files(repo, repo_type="dataset")
                  if f.startswith(prefix) and f.endswith(".parquet"))


def humanedit_source(image_id: str) -> str:
    """Most HumanEdit photos are from Unsplash, but names made only of digits are COCO ids."""
    return coco_id(image_id) if image_id.isdigit() else f"unsplash_{image_id}"


# DALL-E 2 puts a coloured strip in the bottom-right corner (80x16 of 1024 pixels). It is in the edits only,
# so it would give them away. A slightly larger corner is replaced by the same corner of the reference.
MARK_W, MARK_H = 96 / 1024, 24 / 1024


def remove_watermark(edit: Image.Image, ref: Image.Image) -> Image.Image:
    """The corner of the edit becomes the corner of the reference. Everything else is unchanged."""
    out = edit.copy()
    w, h = edit.size
    box = (w - int(np.ceil(w * MARK_W)), h - int(np.ceil(h * MARK_H)), w, h)
    out.paste(ref.resize(edit.size, Image.Resampling.LANCZOS).crop(box), box[:2])
    return out


def humanedit(limit: int) -> None:
    """Human-made edits with DALL-E 2 and a mask. One edit per photo. Images are saved at canonical size.

    The files are sorted by edit type. The sample is spread over evenly spaced files, to cover more types.
    """
    repo, want = "BryanW/HumanEdit", limit or COUNTS["humanedit"]
    out, rows, seen = BASE / "humanedit" / "files", [], set()
    files = repo_parquet(repo, "data/train-")
    picked = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, 12).round().astype(int))]
    if limit:
        picked = picked[::6]
    per_file = int(np.ceil(want / len(picked)))
    blocked = used_by_v2() | used_by_new_tests("humanedit")
    for f, _, table in row_groups(repo, picked, SEED + 2):
        table = [table[i] for i in np.random.default_rng(SEED + 2).permutation(len(table))]
        taken = 0
        for r in table:
            source = humanedit_source(r["IMAGE_ID"])
            if source in seen or source in blocked or len(rows) >= want or taken >= per_file:
                continue
            ref, query, mask = (out / f"{r['IMAGE_ID']}_{k}.png" for k in ("ref", "edit", "mask"))
            with Image.open(io.BytesIO(r["MASK_IMG"]["bytes"])) as m:
                if m.mode != "RGBA":
                    continue
                alpha = m.getchannel("A")
            share = float((np.asarray(alpha) < 128).mean())
            if not 0.0005 < share < 0.98:       # an empty or complete mask cannot be used
                continue
            if not (ref.is_file() and query.is_file()):
                original = canonical(Image.open(io.BytesIO(r["INPUT_IMG"]["bytes"])))
                edited = canonical(Image.open(io.BytesIO(r["OUTPUT_IMG"]["bytes"])))
                save_png(original, ref)
                save_png(remove_watermark(edited, original), query)
            if not mask.is_file():
                save_png(Image.merge("RGBA", (*Image.new("RGB", alpha.size).split(), alpha)), mask)
            seen.add(source)
            taken += 1
            rows.append({"dataset": "humanedit", "source_id": source, "ref_id": f"humanedit/{r['IMAGE_ID']}_ref",
                         "image_id": f"humanedit/{r['IMAGE_ID']}", "ref_path": ref, "query_path": query,
                         "mask_path": mask, "mask_kind": "alpha", "generator": "dalle2",
                         "edit_type": r["EDITING_TYPE"], "mask_flag": r["MASK"]})
        print(f"{Path(f).name}: {len(rows)}/{want}", flush=True)
        check_space()
        if len(rows) >= want:
            break
    write_pairs("humanedit", rows)


# ---------- training ----------
def ultraedit(limit: int) -> None:
    """Region edits. The reference is the dataset's own source image. Source ids come from the file names."""
    repo, want = "BleachNick/UltraEdit_Region_Based_100k", limit or COUNTS["ultraedit"]
    out, rows, done = BASE / "ultraedit" / "files", [], set()
    for f, _, table in row_groups(repo, repo_parquet(repo, "data/RegionBase-"), SEED + 3):
        for r in table:
            stem = Path(r["source_image"]["path"] or "").stem
            if len(rows) >= want or not stem.endswith("_0") or stem in done:
                continue
            done.add(stem)
            name = f"{stem[:-2]}_{r['idx']}"
            paths = [out / f"{name}_{k}.jpg" for k in ("ref", "edit", "mask")]
            for cell, path in zip((r["source_image"], r["edited_image"], r["mask_image"]), paths):
                if not path.is_file():
                    atomic_write(path, cell["bytes"])
            rows.append({"dataset": "ultraedit", "source_id": f"ultraedit_{stem[:-2]}",
                         "ref_id": f"ultraedit/{name}_ref", "image_id": f"ultraedit/{name}",
                         "ref_path": paths[0], "query_path": paths[1], "mask_path": paths[2],
                         "mask_kind": "white", "generator": "sdxl_turbo_region", "edit_type": "region",
                         # the dataset's own similarity values, used only to find edits that may have failed
                         **{k: r.get(k) for k in ("clip_sim_image", "dinov2_sim", "ssim", "edit_prompt")}})
        print(f"{Path(f).name}: {len(rows)}/{want}", flush=True)
        check_space()
        if len(rows) >= want:
            break
    write_pairs("ultraedit", rows)


def pipe(limit: int) -> None:
    """Object removal. Reference: the real photo. Query: the photo with the object inpainted away."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    missing = [t for t in TESTS if not (BASE / t / "pairs.csv").is_file()]
    if missing and not limit:
        raise SystemExit(f"get these test sets first, so their photos can be left out: {missing}")
    repo, want = "paint-by-inpaint/PIPE", limit or COUNTS["pipe"]
    tmp = BASE / "pipe" / "masks_tmp"
    first = repo_parquet("paint-by-inpaint/PIPE_Masks", "data/train-")[0]
    local = retry(lambda: hf_hub_download("paint-by-inpaint/PIPE_Masks", first, repo_type="dataset",
                                          local_dir=tmp, token=False))
    masks = pq.ParquetFile(local)
    key_cols = ["target_img_dataset", "img_id", "ann_id"]
    keys = masks.read(columns=key_cols).to_pandas().astype(str).agg("|".join, axis=1)
    where = {k: i for i, k in enumerate(keys)}
    starts = np.cumsum([0] + [masks.metadata.row_group(g).num_rows for g in range(masks.num_row_groups)])
    print(f"mask rows: {len(where)}", flush=True)
    blocked = used_by_v2() | used_by_new_tests()
    out, rows, used, counts = BASE / "pipe" / "files", [], set(), {"no mask here": 0, "blocked": 0}
    # the first mask file covers the first part of the training rows, so only those files are read
    files = repo_parquet(repo, "data/train-")
    files = files[:max(1, len(files) // 7)]
    cache: dict[int, list] = {}
    for f, _, table in row_groups(repo, files, SEED + 4):
        for r in table:
            key = "|".join(str(r[c]) for c in key_cols)
            is_coco = str(r["target_img_dataset"]).upper() == "COCO"
            source = coco_id(r["img_id"]) if is_coco else f"{str(r['target_img_dataset']).lower()}_{r['img_id']}"
            if len(rows) >= want or source in used:
                continue
            if key not in where:
                counts["no mask here"] += 1
                continue
            if source in blocked:
                counts["blocked"] += 1
                continue
            g = int(np.searchsorted(starts, where[key], side="right") - 1)
            if g not in cache:
                cache = {g: masks.read_row_group(g, columns=["mask"]).to_pylist()}
            name = f"{r['target_img_dataset']}_{r['img_id']}_{r['ann_id']}".replace("/", "_")
            paths = [out / f"{name}_{k}.jpg" for k in ("ref", "removed", "mask")]
            mask_cell = cache[g][where[key] - starts[g]]["mask"]
            for cell, path in zip((r["target_img"], r["source_img"], mask_cell), paths):
                if not path.is_file():
                    atomic_write(path, cell["bytes"])
            used.add(source)
            rows.append({"dataset": "pipe", "source_id": source, "ref_id": f"pipe/{name}_ref",
                         "image_id": f"pipe/{name}", "ref_path": paths[0], "query_path": paths[1],
                         "mask_path": paths[2], "mask_kind": "white", "generator": "sd_inpaint_removal",
                         "edit_type": "removal"})
        print(f"{Path(f).name}: {len(rows)}/{want} {counts}", flush=True)
        check_space()
        if len(rows) >= want:
            break
    write_pairs("pipe", rows)


def run_jobs(jobs: list, fetch, workers: int) -> None:
    start, failed = time.perf_counter(), []

    def safe(job):
        try:
            fetch(job)
        except Exception as exc:  # counted and reported, never hidden
            return f"{job}: {type(exc).__name__}: {str(exc)[:150]}"
        return None

    with ThreadPoolExecutor(workers) as pool:
        for n, error in enumerate(pool.map(safe, jobs), 1):
            if error:
                failed.append(error)
                if len(failed) >= 20:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise SystemExit("stopped after 20 failures:\n" + "\n".join(failed[:5]))
            if n % 100 == 0 or n == len(jobs):
                print(f"files {n}/{len(jobs)} {time.perf_counter() - start:.0f}s failed={len(failed)}", flush=True)
                check_space()
    if failed:
        raise SystemExit("some files failed. Run the step again to resume:\n" + "\n".join(failed[:5]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(COUNTS))
    ap.add_argument("--limit", type=int, default=0, help="smoke test with this many photos or pairs")
    args = ap.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    globals()[args.step](args.limit)


if __name__ == "__main__":
    main()
