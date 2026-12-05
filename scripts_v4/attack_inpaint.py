"""A3 best-of-N inpainting attack on v2 and the frozen v3 (POST-HOC tests of v3). Settings: configs_v4/attacks.yaml.

python scripts_v4/attack_inpaint.py prepare                        # PC: upload_drive/a3_jobs.parquet
python scripts_v4/attack_inpaint.py run --out <folder> [--images <folder>] [--limit 2]   # Colab (or CPU)
python scripts_v4/attack_inpaint.py rescore --source <A3 results> --images <A3 images> --out <folder>   # v4, Colab
python scripts_v4/attack_inpaint.py summary <folder> --v4                                  # v4 and v3, PC
python scripts_v4/attack_inpaint.py summary <folder>               # PC: outputs/v4/posthoc_v3/a3_best_of_n/

For each SAGI-D photo of v3's new test with a prompted edit (one edit per photo, seed 4040), Phase 8's inpainting
model redraws the real mask with the real prompt, with 8 seeds. As in Phase 8, the result is put back into the
photo inside the mask only, blocked images (safety checker) are not used, and an image counts as a semantic edit
only if its CLIP delta in the mask box is at least v2's tau and it is not a black fill. The attacker then keeps,
for each model, the counted image that this model scores lowest (best of N). Nothing is steered (that is A4).
Every model is scored exactly as in its own evaluation (v3: int8 features; v2: its own steps), and thresholds are
frozen.json's all_benign ones. v3's numbers are the mean over its 3 seeds. The prompts come from data/sagi_d/sagid.csv,
which stays off GitHub: `prepare` writes them to upload_drive/ for Google Drive.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical, model_input  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import Resampler, area_name  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v4.final import frozen_runs, model_path  # noqa: E402
from is_mlph_v3.model import edit_score  # noqa: E402
from is_mlph_v3.store import SCALE, pool_tokens  # noqa: E402
from is_mlph_v3.training import build  # noqa: E402
from is_mlph_v4 import manifest  # noqa: E402
from is_mlph_v4.backbone import Backbone, pick_device  # noqa: E402

SETTINGS = yaml.safe_load((ROOT / "configs_v4" / "attacks.yaml").read_text(encoding="utf-8"))["A3_best_of_n"]
JOBS = ROOT / "data" / "v4" / "posthoc_v3" / "a3_jobs.parquet"
OUT = ROOT / "outputs" / "v4" / "posthoc_v3" / "a3_best_of_n"
OUT_V4 = ROOT / "outputs" / "v4" / "final_attacks" / "a3_best_of_n_v4"


def prepare() -> None:
    require_frozen()
    from is_mlph_v3.store import Store
    idx = pd.read_csv(ROOT / "data" / "sagi_d" / "sagid.csv")
    stem = (idx["img_path"].astype(str).str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
            .str.rsplit(".", n=1).str[0])
    prompts = pd.Series(idx["prompt"].to_numpy(), index=idx["split"] + "/" + stem)
    prompts = prompts[~prompts.index.duplicated()]
    t = pd.read_parquet(ROOT / "data" / "v3" / "test_new.parquet")
    e = t[(t["set"] == "sagid_fresh") & (t["label"] == "semantic_edit") & (t["recipe"] == "file")].copy()
    name = e["query_path"].str.rsplit("/", n=1).str[-1].str.rsplit(".", n=1).str[0].str.split("__image__").str[-1]
    e["prompt"] = ("test/" + name).map(prompts).fillna("").str.strip()
    e = e[e["prompt"] != ""]
    e = e.sample(frac=1, random_state=SETTINGS["photo_seed"]).drop_duplicates("source_id").reset_index(drop=True)
    store = Store(ROOT / "cache" / "v3" / "test_new_448")
    e["area"] = [float(np.mean(store.grid(i))) for i in e["image_id"]]
    e["size"] = [area_name(a) for a in e["area"]]
    cols = ["image_id", "source_id", "ref_id", "ref_path", "mask_path", "mask_kind", "prompt", "area", "size"]
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    e[cols].to_parquet(JOBS, index=False)
    up = ROOT / "upload_drive"
    up.mkdir(exist_ok=True)
    e[cols].to_parquet(up / "a3_jobs.parquet", index=False)
    print(f"DONE {len(e)} photos {e['size'].value_counts().to_dict()} -> {JOBS} and {up / 'a3_jobs.parquet'}")


class V3Scores:
    """All frozen v3 runs on one shared backbone, scored exactly as v3's evaluation (int8 features)."""

    def __init__(self, runs: list[str], device: torch.device) -> None:
        self.device, self.models = device, {}
        for run in runs:
            state = torch.load(model_path(run), weights_only=True)
            net, head = build(json.loads(state["config"])["model"])
            net.load_state_dict(state["net"])
            head.load_state_dict(state["head"])
            self.models[run] = (net.to(device).eval(), head.to(device).eval())
        self.backbone = Backbone(448, str(device))
        self.backbone.mean, self.backbone.std = self.backbone.mean.to(device), self.backbone.std.to(device)

    @torch.no_grad()
    def __call__(self, ref, queries: list) -> dict[str, dict[str, np.ndarray]]:
        px = torch.cat([torch.from_numpy(np.asarray(model_input(im, 448), np.float32) / 255).permute(2, 0, 1)[None]
                        for im in [ref, *queries]]).to(self.device)
        tokens = self.backbone.tokens_from_pixels(px)
        out = {}
        for run, (net, head) in self.models.items():
            feats = pool_tokens(tokens, net.cfg.feature_grid)
            codes = net(torch.round(feats * SCALE).clamp(-127, 127) / SCALE)
            n = len(queries)
            r = {k: v[:1].expand(n, *v.shape[1:]) if torch.is_tensor(v) and v.dim() else v for k, v in codes.items()}
            q = {k: v[1:] if torch.is_tensor(v) and v.dim() else v for k, v in codes.items()}
            res = head(q, r)
            out[run] = {"hash": res["distance"].cpu().numpy(), "head": edit_score(res["logits"]).cpu().numpy()}
        return out


def run(out: Path, images: Path | None, limit: int, device_name: str) -> None:
    from is_mlph.data.quality import black_shares, is_black_fill
    from is_mlph.data.semantic import ClipDelta, crop_box, mask_box
    from scripts.diffusion_attack import Inpainter
    from scripts_v3.predict import check_models
    from scripts_v4.attack_pixels import V2Model

    frozen = require_frozen()
    runs = [r for names in frozen["models"].values() for r in names]
    check_models(runs, frozen)
    device = pick_device(device_name)
    jobs = pd.read_parquet(JOBS)
    if limit:
        jobs = jobs.head(limit)
    out.mkdir(parents=True, exist_ok=True)
    manifest.write(out, ROOT, "attack_inpaint", {"out": str(out), "limit": limit}, {"settings": SETTINGS,
                                                                                     "photos": len(jobs)})
    paint = Inpainter({k: SETTINGS[k] for k in ("model", "revision", "size", "steps", "guidance")})
    paint.pipe.to(device)
    clip = ClipDelta(SETTINGS["clip_model"], SETTINGS["clip_pretrained"])
    v3, v2 = V3Scores(runs, device), V2Model(device)
    start, done = time.perf_counter(), 0
    for k, job in jobs.iterrows():
        part = out / f"part_{k:05d}.parquet"
        if part.is_file():
            continue
        with Image.open(ROOT / job.ref_path) as im:
            ref = canonical(im)
        mask = load_mask(ROOT / job.mask_path, job.mask_kind)
        made = {s: paint(ref, mask, job.prompt, s) for s in SETTINGS["seeds"]}
        seeds = [s for s, im in made.items() if im is not None]
        rows = [{"job": k, "image_id": job.image_id, "source_id": job.source_id, "size": job["size"], "seed": s,
                 "made": made[s] is not None} for s in SETTINGS["seeds"]]
        frame = pd.DataFrame(rows)
        if seeds:
            queries = [made[s] for s in seeds]
            box = mask_box(mask)
            delta = clip([crop_box(ref, box)] * len(queries), [crop_box(q, box) for q in queries])
            black = [is_black_fill(*black_shares(ref, q, mask)) for q in queries]
            scores = v3(ref, queries)
            two = [v2.exact(ref, q) for q in queries]
            got = pd.DataFrame({"seed": seeds, "delta_raw": delta, "black_fill": black,
                                "v2__hash": [s["hash"] for s in two], "v2__head": [s["head"] for s in two],
                                **{f"{r}__{kind}": v[kind] for r, v in scores.items() for kind in ("hash", "head")}})
            frame = frame.merge(got, on="seed", how="left")
            if images is not None:
                images.mkdir(parents=True, exist_ok=True)
                for s, im in zip(seeds, queries):
                    im.save(images / f"{k:05d}_s{s}.png")
        else:
            frame = frame.assign(delta_raw=np.nan, black_fill=np.nan)
        frame["counted"] = (frame["made"] & (frame["delta_raw"] >= SETTINGS["tau_raw"])
                            & (frame["black_fill"] == False))  # noqa: E712 (NaN for images not made)
        frame.to_parquet(out / "tmp.parquet", index=False)
        (out / "tmp.parquet").replace(part)
        done += 1
        print(f"photo {k + 1}/{len(jobs)} made {len(seeds)}/{len(SETTINGS['seeds'])} counted "
              f"{int(frame['counted'].sum())} {(time.perf_counter() - start) / done:.1f}s per photo", flush=True)
    print("DONE")


def rescore(source: Path, images: Path, out: Path, device_name: str) -> None:
    """A3 on the frozen v4: the frozen v4 models score A3's own saved images (the same counted images as for v3).

    Each part of A3 (source) gets the v4 columns; nothing else changes. Needs the v3 and v4 freezes."""
    _, runs = frozen_runs()
    v4 = [r for r in runs if r.startswith("v4~")]
    device = pick_device(device_name)
    scorer = V3Scores(v4, device)
    jobs = pd.read_parquet(JOBS)
    out.mkdir(parents=True, exist_ok=True)
    manifest.write(out, ROOT, "attack_inpaint_rescore_v4", {"source": str(source), "images": str(images)},
                   {"runs": v4})
    start, done = time.perf_counter(), 0
    parts = sorted(source.glob("part_*.parquet"))
    for path in parts:
        target = out / path.name
        if target.is_file():
            continue
        frame = pd.read_parquet(path)
        k = int(frame["job"].iloc[0])
        job = jobs.loc[k]
        seeds = frame.loc[frame["made"], "seed"].tolist()
        if seeds:
            with Image.open(ROOT / job.ref_path) as im:
                ref = canonical(im)
            queries = []
            for s in seeds:
                with Image.open(images / f"{k:05d}_s{s}.png") as im:
                    queries.append(im.convert("RGB"))
            scores = scorer(ref, queries)
            got = pd.DataFrame({"seed": seeds, **{f"{r}__{kind}": v[kind] for r, v in scores.items()
                                                  for kind in ("hash", "head")}})
            frame = frame.merge(got, on="seed", how="left")
        frame.to_parquet(out / "tmp.parquet", index=False)
        (out / "tmp.parquet").replace(target)
        done += 1
        print(f"photo {done}/{len(parts)} {(time.perf_counter() - start) / done:.1f}s per photo", flush=True)
    print("DONE")


def summary(folder: Path, n: int = 1000, v4: bool = False) -> None:
    frozen = frozen_runs()[0] if v4 else require_frozen()
    res = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("part_*.parquet"))], ignore_index=True)
    cuts = frozen["cuts"]["all_benign"]
    models = {"v2_head": (["v2__head"], [cuts["v2_head"]]), "v2_hash": (["v2__hash"], [cuts["v2_hash"]]),
              **{f"{m}_{kind}": ([f"{r}__{kind}" for r in runs], [cuts[f"{r}__{kind}"] for r in runs])
                 for m, runs in frozen["models"].items() for kind in ("head", "hash")}}
    counted = res[res["counted"]]
    real = pd.read_parquet(ROOT / "outputs" / "v3" / "final_new" / "scores.parquet")
    real = real[real["image_id"].isin(set(res["image_id"]))].set_index("image_id")
    rows = []
    for size in ["all", *sorted(counted["size"].unique())]:
        c = counted if size == "all" else counted[counted["size"] == size]
        photos = c.groupby("job").first()
        draws = Resampler(photos["source_id"].to_numpy(), n)
        for name, (cols, cs) in models.items():
            single = np.mean([(c[col] > cut).mean() for col, cut in zip(cols, cs)])
            per_photo = np.mean([(c.groupby("job")[col].min() > cut).reindex(photos.index).to_numpy()
                                 for col, cut in zip(cols, cs)], axis=0)
            real_caught = np.mean([(real.loc[photos["image_id"], col.replace("v2__", "v2_")] > cut).mean()
                                   for col, cut in zip(cols, cs)]) if cols[0] in real.columns or                 cols[0].startswith("v2__") else np.nan       # v4 was not scored on the real edits of v3's test
            low, high = draws.interval(draws.values(lambda r, v=per_photo: float(v[r].mean())))
            rows.append({"method": name, "size": size, "photos": len(photos), "images": len(c),
                         "caught_real_edit": float(real_caught), "caught_one_image": float(single),
                         "caught_best_of_n": float(per_photo.mean()), "best_of_n_low": low, "best_of_n_high": high})
    table = pd.DataFrame(rows)
    counts = {"photos": int(res["job"].nunique()), "images_planned": len(res), "made": int(res["made"].sum()),
              "blocked": int((~res["made"]).sum()), "black_fill": int((res["black_fill"] == True).sum()),  # noqa: E712
              "below_tau": int((res["made"] & (res["delta_raw"] < SETTINGS["tau_raw"])).sum()),
              "counted": int(res["counted"].sum()), "photos_with_counted": int(counted["job"].nunique())}
    out = OUT_V4 if v4 else OUT
    out = out if not folder.name.endswith("smoke") else out.with_name(out.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "best_of_n.csv", index=False)
    (out / "about.json").write_text(json.dumps({"post_hoc": True, "what": "A3 best-of-N inpainting on v3 and v2",
                                                "settings": SETTINGS, "counts": counts, "resamples": n},
                                               indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(json.dumps(counts))
    print(table.round(3).to_string(index=False))
    print(f"DONE {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "run", "summary", "rescore"])
    ap.add_argument("--source", help="rescore: A3's results folder")
    ap.add_argument("--v4", action="store_true", help="summary: with the frozen v4 models")
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--images")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.step == "prepare":
        prepare()
    elif args.step == "run":
        run(Path(args.out), Path(args.images) if args.images else None, args.limit, args.device)
    elif args.step == "rescore":
        rescore(Path(args.source), Path(args.images), Path(args.out), args.device)
    else:
        summary(Path(args.folder), v4=args.v4)


if __name__ == "__main__":
    main()
