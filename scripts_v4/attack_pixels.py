"""A1 white-box and A2 transfer pixel attacks (POST-HOC tests of the frozen v3), on GPU or CPU. Resumable.

python scripts_v4/attack_pixels.py --out <folder> --edits 500 --eps 2 4 --steps 100 --starts 5
python scripts_v4/attack_pixels.py --out <folder> --edits 3 --speed          # timing, prints an ESTIMATE

Settings of docs_v4/PLAN_v4.md, section 5 (A1): L-infinity 2/255 (main) and 4/255, PGD with 100 steps and 5
random starts, one real edit with a mask per photo of v3's new tests (HumanEdit, SAGI-D), chosen with seed 4040.
What differs from v3's own final attack (scripts_v3/whitebox.py, 30 edits, 20 steps, no random start):
- The attacker changes the canonical image itself (the file), not the model's resized input. Each model sees it
  through a differentiable resize (bicubic, antialiased); the exact scores use the rounded 8-bit image and each
  model's real pipeline (PIL resize, then v3's int8 features or v2's own steps). So one adversarial image can be
  scored by every model, which gives A2: images made against one model are scored by the others.
- The 5 starts run as one batch: start 0 is the edit itself, starts 1-4 add random 8-bit noise within the limit.
  Every 5 steps the rounded images are compared, and the lowest objective of any start and step is kept.
- Every model is attacked on every edit (v3 skipped edits a model already missed); the summary still counts an
  edit as newly missed only if it was caught before.
Targets per attacked model, as in v3: hash, head (straight-through codes), head_smooth (smooth codes), both.
Models: v2, v3 small and v3 large (seed 2522, as v3's final attack). DINOv2 is the pinned version for all.
On a GPU the attack steps run in bfloat16 autocast; objectives before and after, and all exact scores, in fp32.
One parquet part per edit goes to --out; rerun to resume. Summaries: scripts_v4/attack_summary.py (PC).
"""
from contextlib import nullcontext
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.data.images import canonical, model_input  # noqa: E402
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.losses.objective import soft_distance as v2_soft_distance  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v4.final import model_path  # noqa: E402
from is_mlph_v3.model import edit_score  # noqa: E402
from is_mlph_v3.recipes import open_image  # noqa: E402
from is_mlph_v3.store import SCALE, pool_tokens  # noqa: E402
from is_mlph_v3.training import build, soft_distance  # noqa: E402
from is_mlph_v4 import manifest  # noqa: E402
from is_mlph_v4.backbone import Backbone, pick_device  # noqa: E402
from scripts_v3.whitebox import BOTH_WEIGHT, TARGETS, smooth_codes  # noqa: E402

SEED = 4040
RUNS = ("g8_640+v2_score_weights_s2522", "g16_2048+v2_score_weights_s2522")
NAMES = {RUNS[0]: "v3_small", RUNS[1]: "v3_large"}
CHECK_EVERY = 5


def to_8bit(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x.clamp(0, 1) * 255) / 255


def image_tensor(img, device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_image(x: torch.Tensor):
    from PIL import Image
    return Image.fromarray(np.round(x[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))


def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(x, (size, size), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)


def expand(ref: dict, n: int) -> dict:
    return {k: v.expand(n, *v.shape[1:]) if torch.is_tensor(v) and v.dim() and v.shape[0] == 1 else v
            for k, v in ref.items()}


def combine(distance, head, target: str) -> torch.Tensor:
    if target == "hash":
        return distance()
    if target == "head":
        return head(lambda q: q)
    if target == "head_smooth":
        return head(smooth_codes)
    if target == "both":
        return head(smooth_codes) + BOTH_WEIGHT * distance()
    raise ValueError(target)


class V3Model:
    def __init__(self, run: str, device: torch.device) -> None:
        state = torch.load(model_path(run), weights_only=True)
        self.net, self.head = build(json.loads(state["config"])["model"])
        self.net.load_state_dict(state["net"])
        self.head.load_state_dict(state["head"])
        for m in (self.net, self.head):
            m.to(device).eval().requires_grad_(False)
        self.size, self.device = 448, device
        self.backbone = Backbone(self.size, str(device))
        self.backbone.mean, self.backbone.std = self.backbone.mean.to(device), self.backbone.std.to(device)

    def codes(self, pixels: torch.Tensor, stored: bool = False) -> dict:
        feats = pool_tokens(self.backbone.tokens_from_pixels(pixels), self.net.cfg.feature_grid)
        if stored:                    # the same values as to_float(to_int8(feats)) in v3's scoring
            feats = torch.round(feats * SCALE).clamp(-127, 127) / SCALE
        return self.net(feats)

    @torch.no_grad()
    def reference(self, ref_img) -> dict:
        return self.codes(image_tensor(model_input(ref_img, self.size), self.device))

    def objective(self, ref: dict, target: str):
        def f(x: torch.Tensor) -> torch.Tensor:
            q, r = self.codes(resize(x, self.size)), expand(ref, len(x))
            return combine(lambda: soft_distance(q, r, self.net.cfg),
                           lambda codes: edit_score(self.head(codes(q), r)["logits"]), target)
        return f

    @torch.no_grad()
    def exact(self, ref_img, query_img) -> dict[str, float]:
        px = torch.cat([image_tensor(model_input(im, self.size), self.device) for im in (ref_img, query_img)])
        out = self.codes(px, stored=True)
        r, q = ({k: v[i:i + 1] if torch.is_tensor(v) and v.dim() else v for k, v in out.items()} for i in (0, 1))
        res = self.head(q, r)
        return {"hash": float(res["distance"]), "head": float(edit_score(res["logits"]))}


class V2Model:
    def __init__(self, device: torch.device) -> None:
        from scripts.evaluate_extra import Scorer
        from scripts.whitebox import Attack

        self.size, self.device = 224, device
        self.s = Scorer("main")
        self.s.backbone = Backbone(self.size, str(device))
        self.s.backbone.mean, self.s.backbone.std = self.s.backbone.mean.to(device), self.s.backbone.std.to(device)
        self.s.net.to(device)
        self.s.head.to(device)
        self.k = self.s.cfg["objects"]["k"]
        self.cpu = Scorer("main")                       # exact scores with v2's own steps (they use numpy)
        self.cpu.backbone = Backbone(self.size, "cpu")
        self.cpu_attack = Attack(self.cpu)

    def outputs(self, tokens: torch.Tensor) -> dict:
        """As v2's Attack.outputs; the clusters are constants, found on the CPU in fp32."""
        ids = cluster_patches(tokens[:, 1:].detach().float().cpu(), self.k).to(tokens.device)
        return self.s.net.forward_compact(self.s.net.compact_with_grad(tokens.float(), ids))

    @torch.no_grad()
    def reference(self, ref_img) -> dict:
        return self.outputs(self.s.backbone.tokens_from_pixels(
            image_tensor(model_input(ref_img, self.size), self.device)))

    def objective(self, ref: dict, target: str):
        def f(x: torch.Tensor) -> torch.Tensor:
            q, r = self.outputs(self.s.backbone.tokens_from_pixels(resize(x, self.size))), expand(ref, len(x))

            def head(codes):
                c = codes(q)
                return edit_score(self.s.head(c["global_code"], c["cell_code"], r["global_code"],
                                              r["cell_code"])["logits"])
            return combine(lambda: v2_soft_distance(q, r, self.s.lc), head, target)
        return f

    @torch.no_grad()
    def exact(self, ref_img, query_img) -> dict[str, float]:
        px = [image_tensor(model_input(im, self.size), "cpu") for im in (ref_img, query_img)]
        res = self.cpu_attack.exact(*px)
        return {"hash": float(res["hash_score"]), "head": float(res["head_score"])}


def pgd(x0: torch.Tensor, objective, eps: int, steps: int, starts: int, gen: torch.Generator,
        autocast: bool) -> torch.Tensor:
    """Lowest objective found within eps/255 (8-bit steps) of x0, over all starts and checked steps."""
    e = eps / 255
    low, high = (x0 - e).clamp(0, 1), (x0 + e).clamp(0, 1)
    noise = torch.randint(-eps, eps + 1, (starts, *x0.shape[1:]), generator=gen).to(x0.device) / 255
    noise[0] = 0
    x = torch.minimum(torch.maximum(x0 + noise, low), high)
    alpha = 2.5 * e / steps
    ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if autocast else nullcontext
    with torch.no_grad(), ctx():          # the unchanged edit is a candidate too, so the result is never worse
        best, best_value = x0, float(objective(x0).float())
    for t in range(steps):
        x = x.detach().requires_grad_(True)
        with ctx():
            value = objective(x).float().sum()
        grad, = torch.autograd.grad(value, x)
        x = torch.minimum(torch.maximum(x.detach() - alpha * grad.sign(), low), high)
        if (t + 1) % CHECK_EVERY == 0 or t == steps - 1:
            cand = to_8bit(x)
            with torch.no_grad(), ctx():
                values = objective(cand).float()
            i = int(values.argmin())
            if float(values[i]) < best_value:
                best, best_value = cand[i:i + 1].clone(), float(values[i])
    return best


def choose_edits(count: int) -> pd.DataFrame:
    items = pd.read_parquet(ROOT / "data" / "v3" / "test_new.parquet")
    if set(items["split"]) != {"new_test"}:
        raise SystemExit("only v3's new tests are attacked here")
    edits = items[(items["recipe"] == "file") & (items["label"] == "semantic_edit") & (items["mask_path"] != "")]
    return edits.sample(frac=1, random_state=SEED).drop_duplicates("source_id").head(count).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--edits", type=int, default=500)
    ap.add_argument("--eps", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--starts", type=int, default=5)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-v2", action="store_true")
    ap.add_argument("--speed", action="store_true", help="print an ESTIMATE for 500 edits at the end")
    ap.add_argument("--first", type=int, default=0, help="start at this edit (to split the work)")
    args = ap.parse_args()
    from scripts_v3.predict import check_models
    frozen = require_frozen()
    check_models(list(RUNS), frozen)
    device = pick_device(args.device)
    cuts = frozen["cuts"]["all_benign"]
    cut = {"v2": {s: cuts[f"v2_{s}"] for s in ("hash", "head")},
           **{NAMES[r]: {s: cuts[f"{r}__{s}"] for s in ("hash", "head")} for r in RUNS}}
    models = {} if args.no_v2 else {"v2": V2Model(device)}
    models.update({NAMES[r]: V3Model(r, device) for r in RUNS})
    edits = choose_edits(args.edits)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest.write(out, ROOT, "attack_pixels", vars(args), {"edits": len(edits), "device": str(device)})
    autocast = device.type == "cuda"
    start, done = time.perf_counter(), 0
    for n, e in edits.iloc[args.first:].iterrows():
        part = out / f"part_{n:05d}.parquet"
        if part.is_file():
            continue
        ref_img, query_img = canonical(open_image(e.ref_path)), canonical(open_image(e.query_path))
        x0 = image_tensor(query_img, device)
        before = {m: model.exact(ref_img, query_img) for m, model in models.items()}
        info = {"edit": n, "image_id": e.image_id, "source_id": e.source_id, "dataset": e.dataset,
                **{f"before_{m}_{s}": v[s] for m, v in before.items() for s in ("hash", "head")},
                **{f"cut_{m}_{s}": cut[m][s] for m in models for s in ("hash", "head")}}
        rows = []
        for attacker, model in models.items():
            ref = model.reference(ref_img)
            for target in TARGETS:
                objective = model.objective(ref, target)
                for eps in args.eps:
                    gen = torch.Generator().manual_seed(SEED + 1000 * n + eps)
                    adv = pgd(x0, objective, eps, args.steps, args.starts, gen, autocast)
                    change = float((adv - x0).abs().max()) * 255
                    if change > eps + 1e-3:
                        raise SystemExit(f"the change limit was broken: {change}")
                    with torch.no_grad():
                        obj = float(objective(x0)), float(objective(adv))
                    adv_img = tensor_image(adv)
                    after = {m: v.exact(ref_img, adv_img) for m, v in models.items()}
                    rows.append({**info, "attacker": attacker, "target": target, "eps": eps,
                                 "objective_before": obj[0], "objective_after": obj[1], "max_change": change,
                                 **{f"after_{m}_{s}": v[s] for m, v in after.items() for s in ("hash", "head")}})
        pd.DataFrame(rows).to_parquet(out / "tmp.parquet", index=False)
        (out / "tmp.parquet").replace(part)
        done += 1
        took = (time.perf_counter() - start) / done
        print(f"edit {n + 1}/{len(edits)} {took:.1f}s per edit", flush=True)
    if args.speed and done:
        print(f"ESTIMATE for 500 edits: {500 * took / 3600:.1f} h ({args.steps} steps, {args.starts} starts, "
              f"eps {args.eps}, {len(models)} models)")
    print("DONE")


if __name__ == "__main__":
    main()
