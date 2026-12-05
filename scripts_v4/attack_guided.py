"""A4 guided inpainting attack on the frozen v3 (POST-HOC tests of v3). Settings: configs_v4/attacks.yaml (A4_guided).

python scripts_v4/attack_guided.py run --out <folder> [--limit 2] [--steps 3]    # Colab (or a CPU smoke test)
python scripts_v4/attack_guided.py summary <folder>                              # PC
python scripts_v4/attack_guided.py run --out <folder> --v4    /   summary <folder> --v4   # final v4 test

Same photos, masks, prompts and inpainting settings as A3 (scripts_v4/attack_inpaint.py). For each seed the
inpainting's latent image z0 is made, then changed with Adam to lower the head score of the target model (v3 large):
    loss = edit_score(head) + drift * mean((z - z0)^2)
through the same steps as A3's images: VAE decode, resize to the photo, soft splice inside the mask, resize to 448,
DINOv2, the target's hash network and head (features not rounded, so that there is a gradient). The step with the
lowest loss is kept. Both the unguided image (z0, the same image as A3 with that seed) and the guided one are then
decoded, checked by the safety checker, spliced exactly as A3 (Lanczos resize, splice) and scored exactly by every
model. A guided image counts only if it passes A3's semantic rule (CLIP delta >= tau, no black fill), so making
the edit disappear does not count as a successful attack. `moved` reports whether the guidance lowered its target.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical  # noqa: E402
from is_mlph.data.masks import load_mask  # noqa: E402
from is_mlph.data.vae_regen import BLUR_RADIUS, splice  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import Resampler  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v4.final import frozen_runs  # noqa: E402
from is_mlph_v3.model import edit_score  # noqa: E402
from is_mlph_v3.store import pool_tokens  # noqa: E402
from is_mlph_v4 import manifest  # noqa: E402
from is_mlph_v4.backbone import pick_device  # noqa: E402
from scripts_v4.attack_inpaint import JOBS, SETTINGS as A3, V3Scores  # noqa: E402
from scripts_v4.attack_pixels import V3Model, resize  # noqa: E402

A4 = yaml.safe_load((ROOT / "configs_v4" / "attacks.yaml").read_text(encoding="utf-8"))["A4_guided"]
OUT = ROOT / "outputs" / "v4" / "posthoc_v3" / "a4_guided"


def soft_mask(mask: np.ndarray, size: tuple[int, int], device) -> torch.Tensor:
    """The same soft mask as splice(), as a [1, 1, H, W] tensor from 0 to 1."""
    soft = Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.BILINEAR)
    soft = soft.filter(ImageFilter.GaussianBlur(BLUR_RADIUS))
    return torch.from_numpy(np.asarray(soft, np.float32) / 255)[None, None].to(device)


def to_tensor(img: Image.Image, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)[None].to(device)


class Guided:
    def __init__(self, device: torch.device, target: str) -> None:
        from scripts.diffusion_attack import Inpainter

        self.paint = Inpainter({k: A3[k] for k in ("model", "revision", "size", "steps", "guidance")})
        self.pipe = self.paint.pipe.to(device)
        self.pipe.vae.requires_grad_(False)
        self.target = V3Model(target, device)
        self.device = device

    def latent(self, ref: Image.Image, mask: np.ndarray, prompt: str, seed: int) -> torch.Tensor:
        side = (A3["size"], A3["size"])
        out = self.pipe(prompt=prompt, image=ref.resize(side, Image.Resampling.LANCZOS),
                        mask_image=Image.fromarray(mask.astype(np.uint8) * 255).resize(side, Image.Resampling.NEAREST),
                        height=side[1], width=side[0], num_inference_steps=A3["steps"], guidance_scale=A3["guidance"],
                        generator=torch.Generator("cpu").manual_seed(seed), output_type="latent")
        return out.images.detach()

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """[-1, 1] image of the latent, as the pipeline decodes it."""
        return self.pipe.vae.decode(z / self.pipe.vae.config.scaling_factor, return_dict=False)[0]

    def finish(self, z: torch.Tensor, ref: Image.Image, mask: np.ndarray) -> Image.Image | None:
        """Decode, safety check and splice exactly as A3. None if the safety checker blocks it."""
        with torch.no_grad():
            x = self.decode(z)
            _, flagged = self.pipe.run_safety_checker(x, self.device, x.dtype)
            if flagged is not None and flagged[0]:
                return None
            img = self.pipe.image_processor.postprocess(x, output_type="pil")[0]
        return splice(ref, img.convert("RGB").resize(ref.size, Image.Resampling.LANCZOS), mask)

    def guide(self, z0: torch.Tensor, ref: Image.Image, mask: np.ndarray, steps: int) -> tuple[torch.Tensor, float, float]:
        """(best latent, loss of z0, best loss)."""
        ref_t, soft = to_tensor(ref, self.device), soft_mask(mask, ref.size, self.device)
        fixed = self.target.reference(ref)
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=A4["lr"])
        best_z, best, first = z0.clone(), float("inf"), None
        for step in range(steps + 1):
            regen = F.interpolate((self.decode(z) / 2 + 0.5).clamp(0, 1), (ref.size[1], ref.size[0]),
                                  mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
            comp = soft * regen + (1 - soft) * ref_t
            net, head = self.target.net, self.target.head
            codes = net(pool_tokens(self.target.backbone.tokens_from_pixels(resize(comp, 448)), net.cfg.feature_grid))
            loss = edit_score(head(codes, fixed)["logits"])[0] + A4["drift"] * ((z - z0) ** 2).mean()
            value = float(loss)
            first = value if first is None else first
            if value < best:
                best, best_z = value, z.detach().clone()
            if step == steps:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        return best_z, first, best


def run(out: Path, limit: int, steps: int, device_name: str, v4: bool = False) -> None:
    from is_mlph.data.quality import black_shares, is_black_fill
    from is_mlph.data.semantic import ClipDelta, crop_box, mask_box
    from scripts_v3.predict import check_models
    from scripts_v4.attack_pixels import V2Model

    if v4:
        _, runs = frozen_runs()
    else:
        frozen = require_frozen()
        runs = [r for names in frozen["models"].values() for r in names]
        check_models(runs, frozen)
    target = A4["target_v4"] if v4 else A4["target"]
    device = pick_device(device_name)
    jobs = pd.read_parquet(JOBS)
    jobs = jobs.head(limit) if limit else jobs
    out.mkdir(parents=True, exist_ok=True)
    manifest.write(out, ROOT, "attack_guided", {"out": str(out), "limit": limit, "steps": steps, "target": target},
                   {"A3": A3, "A4": A4, "photos": len(jobs)})
    g = Guided(device, target)
    clip = ClipDelta(A3["clip_model"], A3["clip_pretrained"])
    v3, v2 = V3Scores(runs, device), V2Model(device)
    start, done = time.perf_counter(), 0
    for k, job in jobs.iterrows():
        part = out / f"part_{k:05d}.parquet"
        if part.is_file():
            continue
        with Image.open(ROOT / job["ref_path"]) as im:
            ref = canonical(im)
        mask = load_mask(ROOT / job["mask_path"], job["mask_kind"])
        rows, images = [], []
        for seed in A4["seeds"]:
            z0 = g.latent(ref, mask, job["prompt"], seed)
            z, before, after = g.guide(z0, ref, mask, steps)
            for version, latent in (("unguided", z0), ("guided", z)):
                img = g.finish(latent, ref, mask)
                rows.append({"job": k, "image_id": job["image_id"], "source_id": job["source_id"], "size": job["size"],
                             "seed": seed, "version": version, "made": img is not None,
                             "loss_before": before, "loss_after": after})
                images.append(img)
        frame = pd.DataFrame(rows)
        made = [im for im in images if im is not None]
        if made:
            box = mask_box(mask)
            delta = clip([crop_box(ref, box)] * len(made), [crop_box(q, box) for q in made])
            black = [is_black_fill(*black_shares(ref, q, mask)) for q in made]
            scores = v3(ref, made)
            two = [v2.exact(ref, q) for q in made]
            at = frame.index[frame["made"]]
            frame.loc[at, "delta_raw"], frame.loc[at, "black_fill"] = delta, black
            frame.loc[at, "v2__hash"], frame.loc[at, "v2__head"] = [s["hash"] for s in two], [s["head"] for s in two]
            for r, v in scores.items():
                for kind in ("hash", "head"):
                    frame.loc[at, f"{r}__{kind}"] = v[kind]
        else:
            frame = frame.assign(delta_raw=np.nan, black_fill=np.nan)
        frame["counted"] = (frame["made"] & (frame["delta_raw"] >= A3["tau_raw"])
                            & (frame["black_fill"] == False))  # noqa: E712
        frame.to_parquet(out / "tmp.parquet", index=False)
        (out / "tmp.parquet").replace(part)
        done += 1
        print(f"photo {k + 1}/{len(jobs)} counted guided {int(frame[frame['version'] == 'guided']['counted'].sum())}"
              f"/{len(A4['seeds'])} {(time.perf_counter() - start) / done:.1f}s per photo", flush=True)
    print("DONE")


def summary(folder: Path, n: int = 1000, v4: bool = False) -> None:
    frozen = frozen_runs()[0] if v4 else require_frozen()
    res = pd.concat([pd.read_parquet(p) for p in sorted(folder.glob("part_*.parquet"))], ignore_index=True)
    cuts = frozen["cuts"]["all_benign"]
    models = {"v2_head": (["v2__head"], [cuts["v2_head"]]), "v2_hash": (["v2__hash"], [cuts["v2_hash"]]),
              **{f"{m}_{kind}": ([f"{r}__{kind}" for r in runs], [cuts[f"{r}__{kind}"] for r in runs])
                 for m, runs in frozen["models"].items() for kind in ("head", "hash")}}
    rows = []
    for version in ("unguided", "guided"):
        c = res[(res["version"] == version) & res["counted"]]
        for size in ["all", *sorted(c["size"].unique())]:
            d = c if size == "all" else c[c["size"] == size]
            photos = d.groupby("job").first()
            draws = Resampler(photos["source_id"].to_numpy(), n)
            for name, (cols, cs) in models.items():
                per_photo = np.mean([(d.groupby("job")[col].min() > cut).reindex(photos.index).to_numpy()
                                     for col, cut in zip(cols, cs)], axis=0)
                low, high = draws.interval(draws.values(lambda r, v=per_photo: float(v[r].mean())))
                rows.append({"version": version, "method": name, "size": size, "photos": len(photos),
                             "images": len(d), "caught_one_image": float(np.mean([(d[col] > cut).mean()
                                                                                  for col, cut in zip(cols, cs)])),
                             "caught_worst_seed": float(per_photo.mean()), "low": low, "high": high})
    target = f"{A4['target_v4'] if v4 else A4['target']}__head"
    pair = res.pivot_table(index=["job", "seed"], columns="version", values=target)
    moved = {"pairs": int(pair.dropna().shape[0]),
             "exact_target_lowered": float((pair["guided"] < pair["unguided"]).mean()),
             "loss_lowered": float((res.drop_duplicates(["job", "seed"])["loss_after"]
                                    < res.drop_duplicates(["job", "seed"])["loss_before"] - 1e-6).mean()),
             "counted_unguided": int(res[(res["version"] == "unguided")]["counted"].sum()),
             "counted_guided": int(res[(res["version"] == "guided")]["counted"].sum()),
             "blocked": int((~res["made"]).sum())}
    out = ROOT / "outputs" / "v4" / "final_attacks" / "a4_guided_v4" if v4 else OUT
    out = out if not folder.name.endswith("smoke") else out.with_name(out.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "guided.csv", index=False)
    (out / "about.json").write_text(json.dumps({"post_hoc": True, "what": "A4 guided inpainting on v3 and v2",
                                                "A3": A3, "A4": A4, "moved": moved, "resamples": n},
                                               indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(json.dumps(moved))
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"DONE {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["run", "summary"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--steps", type=int, default=A4["steps"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--v4", action="store_true", help="the final v4 test: target v4 large, score v3 and v4")
    args = ap.parse_args()
    if args.step == "run":
        run(Path(args.out), args.limit, args.steps, args.device, args.v4)
    else:
        summary(Path(args.folder), v4=args.v4)


if __name__ == "__main__":
    main()
