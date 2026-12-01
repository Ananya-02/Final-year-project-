"""Phase 8 (optional): new edits made on this CPU with Stable Diffusion inpainting, hardest of N seeds.

python scripts/diffusion_attack.py time               # one SAGI-D TRAINING photo, saves timing.json
python scripts/diffusion_attack.py generate           # SAGI-D test photos, can resume
python scripts/diffusion_attack.py score --run main   # after evaluate.py --run main

"generate" uses the real mask and prompt of one SAGI-D test edit per photo, with several seeds. It does not
start if one image takes longer than the limit, and it uses fewer photos if all of them would take too long.
The result is put back into the photo inside the mask only. The model's safety checker stays on. Blocked
images are counted and not used. "score" reuses the validation thresholds and tau unchanged. Only images
with a CLIP delta of at least tau count as semantic edits. The attacker picks by score and does not steer
the generation, so this is weaker than an attack that optimises the latents.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.quality import black_shares, is_black_fill  # noqa: E402
from is_mlph.data.semantic import ClipDelta, crop_box, mask_box  # noqa: E402
from is_mlph.data.vae_regen import splice  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402
from scripts.make_harmless import save_png  # noqa: E402

OUT = ROOT / "outputs" / "diffusion"
IMAGES = ROOT / "data" / "diffusion"
MIN_FREE_GB = 1.5
SETTINGS = ("model", "revision", "size", "steps", "guidance", "seeds")


def add_prompts(edits: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Adds the SAGI-D prompt to each edit. Edits without a prompt are left out."""
    stems = index["img_path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
    prompts = pd.Series(index["prompt"].to_numpy(), index="sagid/" + stems.str.rsplit(".", n=1).str[0])
    prompts = prompts[~prompts.index.duplicated()]
    out = edits.assign(prompt=edits["image_id"].map(prompts))
    return out[out["prompt"].fillna("").str.strip() != ""]


def pick_edits(df: pd.DataFrame, index: pd.DataFrame, split: str, count: int, seed: int) -> pd.DataFrame:
    """One random semantic edit with a prompt per photo."""
    edits = df[(df["dataset"] == "sagi_d") & (df["split"] == split) & (df["label"] == "semantic_edit")]
    edits = add_prompts(edits, index)
    return edits.sample(frac=1, random_state=seed).drop_duplicates("source_id").head(count)


def photos_that_fit(seconds: float, cfg: dict) -> int:
    """0 if one image is too slow, otherwise the number of photos that fits in max_hours."""
    if seconds > cfg["max_seconds_per_image"]:
        return 0
    return min(cfg["photos"], int(cfg["max_hours"] * 3600 // (seconds * cfg["seeds"])))


class Inpainter:
    def __init__(self, cfg: dict) -> None:
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionInpaintPipeline

        # fp16 files are a smaller download; they are converted to float32 for the CPU
        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            cfg["model"], revision=cfg["revision"], variant="fp16", use_safetensors=True,
            torch_dtype=torch.float32)
        if self.pipe.safety_checker is None:
            raise SystemExit("the safety checker is missing")
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)
        self.cfg = cfg

    def __call__(self, ref: Image.Image, mask: np.ndarray, prompt: str, seed: int) -> Image.Image | None:
        """ref must be canonical. Returns the spliced image, or None if the safety checker blocked it."""
        side = (self.cfg["size"], self.cfg["size"])
        out = self.pipe(
            prompt=prompt, image=ref.resize(side, Image.Resampling.LANCZOS),
            mask_image=Image.fromarray(mask.astype(np.uint8) * 255).resize(side, Image.Resampling.NEAREST),
            height=side[1], width=side[0], num_inference_steps=self.cfg["steps"],
            guidance_scale=self.cfg["guidance"], generator=torch.Generator("cpu").manual_seed(seed))
        if out.nsfw_content_detected and out.nsfw_content_detected[0]:
            return None
        return splice(ref, out.images[0].convert("RGB").resize(ref.size, Image.Resampling.LANCZOS), mask)


def check_settings(path: Path, settings: dict) -> None:
    """Stops if the images already in the folder were made with other settings."""
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != settings:
            raise SystemExit(f"{path.parent} has images made with other settings. Move them away first.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def open_pair(row) -> tuple[Image.Image, np.ndarray]:
    with Image.open(ROOT / row.ref_path) as im:
        ref = canonical(im)
    return ref, load_mask(ROOT / row.mask_path, row.mask_kind)


def run_time(cfg: dict, df: pd.DataFrame, index: pd.DataFrame) -> None:
    d = cfg["diffusion"]
    row = next(pick_edits(df, index, "train", 1, cfg["seed"]).itertuples())
    start = time.perf_counter()
    model = Inpainter(d)
    load = time.perf_counter() - start
    ref, mask = open_pair(row)
    start = time.perf_counter()
    image = model(ref, mask, row.prompt, 0)
    seconds = time.perf_counter() - start
    if image is not None:
        save_png(image, OUT / "timing_train_example.png")
    photos = photos_that_fit(seconds, d)
    info = {"photo_split": "train", "load_seconds": load, "seconds_per_image": seconds,
            "blocked_by_safety_checker": image is None, "photos_that_fit": photos,
            "free_ram_gb_after": psutil.virtual_memory().available / 1e9,
            **{k: d[k] for k in SETTINGS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "timing.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(f"DONE the limit is {d['max_seconds_per_image']} s per image: "
          + (f"{photos} photos x {d['seeds']} seeds fit" if photos else "SKIP"))


def run_generate(cfg: dict, df: pd.DataFrame, index: pd.DataFrame) -> None:
    d = cfg["diffusion"]
    timing = json.loads((OUT / "timing.json").read_text(encoding="utf-8"))
    if any(timing[k] != d[k] for k in SETTINGS):
        raise SystemExit("the settings changed after the timing. Run the time step again.")
    count = photos_that_fit(timing["seconds_per_image"], d)
    if count == 0:
        raise SystemExit("skipped: one image takes too long on this PC")
    check_settings(IMAGES / "settings.json", {k: d[k] for k in SETTINGS})
    edits = pick_edits(df, index, "test", count, cfg["seed"])
    jobs = [(row, seed, IMAGES / f"{row.image_id.split('/', 1)[1]}_s{seed}.png")
            for row in edits.itertuples() for seed in range(d["seeds"])]

    record = OUT / "generated.csv"
    blocked: set[str] = set()
    if record.is_file():
        old = pd.read_csv(record, dtype={"file": str}, on_bad_lines="skip")
        blocked = set(old.loc[old["status"] == "blocked", "file"])
    else:
        pd.DataFrame(columns=["file", "status"]).to_csv(record, index=False)
    todo = [j for j in jobs if not j[2].is_file() and j[2].name not in blocked]
    print(f"photos={len(edits)} images={len(jobs)} already done={len(jobs) - len(todo)} to do={len(todo)} "
          f"estimate={len(todo) * timing['seconds_per_image'] / 3600:.1f} h", flush=True)
    model, start = Inpainter(d) if todo else None, time.perf_counter()
    for n, (row, seed, path) in enumerate(todo, 1):
        if psutil.virtual_memory().available / 1e9 < MIN_FREE_GB:
            raise SystemExit(f"stopped: less than {MIN_FREE_GB}GB RAM is free. Rerun to resume.")
        ref, mask = open_pair(row)
        image = model(ref, mask, row.prompt, seed)
        if image is not None:
            save_png(image, path)
        status = "blocked" if image is None else "made"
        pd.DataFrame([{"file": path.name, "status": status}]).to_csv(record, mode="a", header=False, index=False)
        print(f"{n}/{len(todo)} {(time.perf_counter() - start) / n:.1f}s per image, last {status}", flush=True)

    pool = pd.DataFrame([{"file": p.name, "seed": s, "image_id": r.image_id, "ref_id": r.ref_id,
                          "source_id": r.source_id, "ref_path": r.ref_path, "mask_path": r.mask_path,
                          "mask_kind": r.mask_kind, "made": p.is_file()} for r, s, p in jobs])
    pool.to_csv(OUT / "pool.csv", index=False)
    print(f"DONE images={len(jobs)} made={int(pool['made'].sum())} blocked={int((~pool['made']).sum())}")


def evasion_table(res: pd.DataFrame, methods: list[str], thresholds: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """The attacker_table columns, plus a bootstrap interval over photos for the hardest pick."""
    from is_mlph.eval.metrics import grouped_bootstrap
    from is_mlph.eval.report import attacker_table

    table = attacker_table(res, methods, thresholds).set_index("method")
    edits = res[res["label"] == "semantic_edit"]
    for m in methods:
        hardest = edits.groupby("source_id")[m].min()
        evades = (hardest <= thresholds[m]).to_numpy(float)
        low, high, _ = grouped_bootstrap(hardest.index.to_numpy(), lambda i, e=evades: float(e[i].mean()),
                                         n_boot, seed)
        table.loc[m, ["evasion_hardest_low", "evasion_hardest_high"]] = [low, high]
    return table.reset_index()


def run_score(cfg: dict, run: str) -> None:
    from is_mlph.baselines.scoring import BITS, PhotoScorer
    from scripts.evaluate_extra import OURS, Scorer, open_canonical

    # thresholds and tau are read from saved files and never chosen here
    thresholds = json.loads((ROOT / "outputs" / "eval" / run / "thresholds.json").read_text(encoding="utf-8"))
    tau = json.loads((ROOT / "data" / "labeled.json").read_text(encoding="utf-8"))["tau_raw"]
    pool = pd.read_csv(OUT / "pool.csv")
    made = pool[pool["made"]]
    clip, scorer = ClipDelta(cfg["clip"]["model"], cfg["clip"]["pretrained"]), Scorer(run)
    frames = []
    for n, (_, g) in enumerate(made.groupby("image_id", sort=False), 1):
        first = next(g.itertuples())
        ref, mask = open_pair(first)
        queries = [open_canonical(IMAGES / f) for f in g["file"]]
        box = mask_box(mask)
        delta = clip([crop_box(ref, box)] * len(queries), [crop_box(q, box) for q in queries])
        black = [is_black_fill(*black_shares(ref, q, mask)) for q in queries]
        tokens = scorer.tokens([ref, *queries])
        base = PhotoScorer(ref, tokens[0])
        rows = pd.DataFrame([base.score(q, t) for q, t in zip(queries, tokens[1:])])
        ours = scorer.ours(scorer.compact(tokens), np.arange(1, len(tokens)), np.zeros(len(queries), int))
        frames.append(pd.concat([g.reset_index(drop=True).assign(delta_raw=delta, black_fill=black), ours, rows],
                                axis=1))
        print(f"photos {n}/{made['image_id'].nunique()}", flush=True)
    res = pd.concat(frames, ignore_index=True)
    good = (res["delta_raw"] >= tau) & ~res["black_fill"]
    res["label"] = np.where(good, "semantic_edit", "not_counted")
    res.to_csv(OUT / f"scores_{run}.csv", index=False)
    table = evasion_table(res, OURS + list(BITS), thresholds, 1000, cfg["seed"])
    table.to_csv(OUT / f"attacker_{run}.csv", index=False)
    counts = {"images_planned": len(pool), "photos_planned": int(pool["source_id"].nunique()),
              "made": len(made), "blocked": int((~pool["made"]).sum()),
              "black_fill": int(res["black_fill"].sum()),
              "below_tau": int((~res["black_fill"] & (res["delta_raw"] < tau)).sum()),
              "semantic_edits": int(good.sum()), "photos_with_semantic_edits": int(res[good]["source_id"].nunique()),
              "tau_raw": tau}
    (OUT / f"counts_{run}.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))
    print(table.round(3).to_string(index=False))
    print("DONE")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["time", "generate", "score"])
    ap.add_argument("--run", default="main")
    args = ap.parse_args()
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))
    cfg = load_config()
    if args.step == "score":
        run_score(cfg, args.run)
        return
    df = pd.read_parquet(ROOT / "data" / "labeled.parquet")
    index = pd.read_csv(ROOT / "data" / "sagi_d" / "sagid.csv", usecols=["img_path", "prompt"])
    (run_time if args.step == "time" else run_generate)(cfg, df, index)


if __name__ == "__main__":
    main()
