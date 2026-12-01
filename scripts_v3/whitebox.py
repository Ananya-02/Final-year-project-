"""White-box pixel attack (PGD) on v2 and v3 with the same edits, limits and targets.

python scripts_v3/whitebox.py --split val --runs g16_1152_s2522 --edits 20 --name screen
python scripts_v3/whitebox.py --split new --runs ... --name final        # only after the design is frozen

Four attacks for each model, the same for v2 and v3:
- hash: lowers the smooth hash distance (as in v2's own test)
- head: lowers the head's log-odds of an edit, with the straight-through sign step
- head_smooth: the same, but the head gets smooth codes, so that the gradients are real ones
- both: lowers the smooth hash distance and the smooth head score together

Each model is attacked at its own input size, 224 for v2 and 448 for v3, with the same L-infinity limit.
After each attack, the rounded 8-bit image gets both exact scores. For each score and limit, worst_case()
takes the lowest score of any attack within that limit, and an edit is missed if any of them works.
An edit that both scores of a model miss before the attack is not attacked and stays missed. `share_caught`
counts every edit, so a model is not helped by edits it never caught. moved() shows whether each attack lowered its own target. If it did not, its result says nothing about
robustness. Low evasion is not proof of security, because a stronger or different attack may succeed.
"""
from pathlib import Path
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.attack.pgd import pgd_minimise  # noqa: E402
from is_mlph.data.images import canonical, model_input  # noqa: E402
from is_mlph.losses import soft_distance as v2_soft_distance  # noqa: E402
from is_mlph.models.backbone import DinoBackbone  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import require_frozen  # noqa: E402
from is_mlph_v3.model import edit_score  # noqa: E402
from is_mlph_v3.recipes import open_image  # noqa: E402
from is_mlph_v3.store import pool_tokens, to_float, to_int8  # noqa: E402
from is_mlph_v3.training import build, soft_distance  # noqa: E402

SCORES = ("hash", "head")
TARGETS = ("hash", "head", "head_smooth", "both")
NOT_ATTACKED = "none"     # rows of edits that both scores of a model already miss
BOTH_WEIGHT = 4.0        # weight of the hash distance (0 to 1) next to the log-odds, as in attack_features


def smooth_codes(out: dict) -> dict:
    """Codes from tanh(value / mean size of the values of this image), so that no bit is far into saturation."""
    codes = {}
    for name in ("global", "cell"):
        pre = out[f"{name}_pre"]
        size = pre.detach().abs().flatten(1).mean(1).clamp_min(1e-6)
        codes[f"{name}_code"] = torch.tanh(pre / size.view(-1, *[1] * (pre.dim() - 1)))
    return {**out, **codes}


def pixels(img, size: int) -> torch.Tensor:
    arr = np.array(model_input(img, size), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def combine(parts, target: str):
    """parts(x) -> (hash distance, head score for a given kind of codes). Only the needed ones are calculated."""
    def objective(x):
        distance, head = parts(x)
        if target == "hash":
            return distance()
        if target == "head":
            return head(lambda q: q)
        if target == "head_smooth":
            return head(smooth_codes)
        if target == "both":
            return head(smooth_codes) + BOTH_WEIGHT * distance()
        raise ValueError(f"unknown target: {target}")

    return objective


class V3:
    size = 448

    def __init__(self, run: str) -> None:
        state = torch.load(ROOT / "outputs" / "v3" / "checkpoints" / run / "best.pt", weights_only=True)
        self.net, self.head = build(json.loads(state["config"])["model"])
        self.net.load_state_dict(state["net"])
        self.head.load_state_dict(state["head"])
        for m in (self.net, self.head):
            m.eval().requires_grad_(False)
        self.backbone = DinoBackbone("facebook/dinov2-small", self.size)

    def hashes(self, x: torch.Tensor, stored: bool = False) -> dict:
        feats = pool_tokens(self.backbone.tokens_from_pixels(x), self.net.cfg.feature_grid)
        if stored:                 # exactly the rounded values that normal scoring uses
            feats = to_float(to_int8(feats)[0])
        return self.net(feats)

    def objective(self, ref: dict, target: str):
        def parts(x):
            q = self.hashes(x)
            return (lambda: soft_distance(q, ref, self.net.cfg).mean(),
                    lambda codes: edit_score(self.head(codes(q), ref)["logits"]).mean())

        return combine(parts, target)

    @torch.no_grad()
    def reference(self, ref: torch.Tensor) -> dict:
        return self.hashes(ref)

    @torch.no_grad()
    def exact(self, ref: torch.Tensor, query: torch.Tensor) -> dict[str, float]:
        out = self.head(self.hashes(query, True), self.hashes(ref, True))
        return {"hash": float(out["distance"]), "head": float(edit_score(out["logits"]))}


class V2:
    size = 224

    def __init__(self) -> None:
        from scripts.evaluate_extra import Scorer
        from scripts.whitebox import Attack

        self.s = Scorer("main")
        self.attack = Attack(self.s)

    @torch.no_grad()
    def reference(self, ref: torch.Tensor) -> dict:
        return self.attack.outputs(self.s.backbone.tokens_from_pixels(ref))

    def objective(self, ref: dict, target: str):
        def parts(x):
            q = self.attack.outputs(self.s.backbone.tokens_from_pixels(x))

            def head(codes):
                c = codes(q)
                logits = self.s.head(c["global_code"], c["cell_code"], ref["global_code"], ref["cell_code"])
                return edit_score(logits["logits"]).mean()      # the last class is "semantic edit"

            return lambda: v2_soft_distance(q, ref, self.s.lc).mean(), head

        return combine(parts, target)

    def exact(self, ref: torch.Tensor, query: torch.Tensor) -> dict[str, float]:
        res = self.attack.exact(ref, query)
        return {"hash": res["hash_score"], "head": res["head_score"]}


def worst_case(res: pd.DataFrame) -> pd.DataFrame:
    """One row per model, score, limit and edit: the lowest score of any attack with this limit or a smaller one."""
    rows = []
    for (model, image), g in res.groupby(["model", "image_id"], sort=False):
        for eps in sorted(g["eps"].unique()):
            within = g[g["eps"] <= eps]
            for score in SCORES:
                rows.append({"model": model, "image_id": image, "source_id": g["source_id"].iloc[0],
                             "dataset": g["dataset"].iloc[0], "score": score, "eps": eps,
                             "cut": g[f"cut_{score}"].iloc[0], "before": g[f"before_{score}"].iloc[0],
                             "after": min(g[f"before_{score}"].iloc[0], within[f"after_{score}"].min())})
    return pd.DataFrame(rows)


def summarise(worst: pd.DataFrame) -> pd.DataFrame:
    """Only edits that were caught before the attack can count as newly missed."""
    rows = []
    for (model, score, eps), g in worst.groupby(["model", "score", "eps"], sort=False):
        before, after = g["before"] > g["cut"], g["after"] > g["cut"]
        rows.append({"model": model, "score": score, "eps": eps, "edits": len(g),
                     "caught_before": int(before.sum()), "caught_after": int(after.sum()),
                     "share_caught_before": float(before.mean()), "share_caught_after": float(after.mean()),
                     "newly_missed": int((before & ~after).sum()),
                     "attack_success": float((~after[before]).mean()) if before.any() else np.nan})
    return pd.DataFrame(rows)


def moved(res: pd.DataFrame) -> pd.DataFrame:
    """Did each attack lower its own target? `lowered` is the share of edits where it did."""
    res = res[res["target"] != NOT_ATTACKED]
    out = res.assign(drop=res["objective_before"] - res["objective_after"])
    out["lowered"] = out["drop"] > 1e-6
    return out.groupby(["model", "target", "eps"], sort=False).agg(
        edits=("drop", "size"), before=("objective_before", "mean"), after=("objective_after", "mean"),
        mean_drop=("drop", "mean"), lowered=("lowered", "mean")).reset_index()


def final_cuts(runs: list[str]) -> dict:
    """The frozen main thresholds, after checking that the design is frozen and the model files are the same."""
    from scripts_v3.predict import check_models

    frozen = require_frozen()
    check_models(runs, frozen)
    cuts = frozen["cuts"]["all_benign"]
    return {"v2": {s: cuts[f"v2_{s}"] for s in SCORES}, **{r: {s: cuts[f"{r}__{s}"] for s in SCORES} for r in runs}}


def choose(split: str, count: int) -> pd.DataFrame:
    """One real edit with a mask from each photo, chosen at random with a fixed seed."""
    if split == "val":
        items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
        items = items[(items["split"] == "val")]
    else:
        require_frozen()
        items = pd.read_parquet(ROOT / "data" / "v3" / "test_new.parquet")
    edits = items[(items["recipe"] == "file") & (items["label"] == "semantic_edit") & (items["mask_path"] != "")]
    return edits.sample(frac=1, random_state=2522).drop_duplicates("source_id").head(count)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "new"], required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--no-v2", action="store_true")
    ap.add_argument("--edits", type=int, default=40)
    ap.add_argument("--eps", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cuts", default="outputs/v3/thresholds.json",
                    help="only for --split val: {model: {'hash': cut, 'head': cut}} from val_cuts.py. "
                         "The final attacks use frozen.json")
    ap.add_argument("--name", required=True)
    ap.add_argument("--threads", type=int, default=15)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cuts = final_cuts(args.runs) if args.split == "new" else json.loads(
        (ROOT / args.cuts).read_text(encoding="utf-8"))
    models = {} if args.no_v2 else {"v2": V2()}
    models.update({run: V3(run) for run in args.runs})
    missing = [m for m in models if m not in cuts]
    if missing:
        raise SystemExit(f"no validation threshold for {missing}")
    edits, rows, start = choose(args.split, args.edits), [], time.perf_counter()
    for n, e in enumerate(edits.itertuples(), 1):
        ref_img, query_img = canonical(open_image(e.ref_path)), canonical(open_image(e.query_path))
        for name, model in models.items():
            ref, query = pixels(ref_img, model.size), pixels(query_img, model.size)
            fixed, before = model.reference(ref), model.exact(ref, query)
            info = {"image_id": e.image_id, "source_id": e.source_id, "dataset": e.dataset, "model": name,
                    **{f"before_{s}": before[s] for s in SCORES}, **{f"cut_{s}": cuts[name][s] for s in SCORES}}
            if all(before[s] <= cuts[name][s] for s in SCORES):      # missed already, so nothing to attack
                rows += [{**info, "target": NOT_ATTACKED, "eps": eps, **{f"after_{s}": before[s] for s in SCORES},
                          "objective_before": np.nan, "objective_after": np.nan} for eps in args.eps]
                continue
            for target in TARGETS:
                objective = model.objective(fixed, target)
                for eps in args.eps:
                    adv = pgd_minimise(query, objective, eps / 255, max(1.0, eps / 4) / 255, args.steps)
                    change = float((adv - query).abs().max()) * 255
                    if change > eps + 0.01:
                        raise SystemExit(f"the change limit was broken: {change}")
                    after = model.exact(ref, adv)
                    with torch.no_grad():
                        soft = float(objective(query)), float(objective(adv))
                    rows.append({**info, "target": target, "eps": eps, **{f"after_{s}": after[s] for s in SCORES},
                                 "objective_before": soft[0], "objective_after": soft[1]})
        print(f"{n}/{len(edits)} {(time.perf_counter() - start) / n:.1f}s per edit", flush=True)
    out = ROOT / "outputs" / "v3" / "whitebox"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / f"{args.name}_scores.csv", index=False)
    worst = worst_case(res)
    worst.to_csv(out / f"{args.name}_worst.csv", index=False)
    table, check = summarise(worst), moved(res)
    table.to_csv(out / f"{args.name}.csv", index=False)
    check.to_csv(out / f"{args.name}_moved.csv", index=False)
    print(table.round(3).to_string(index=False))
    print("did each attack lower its own target?")
    print(check.round(4).to_string(index=False))
    print(f"DONE {time.perf_counter() - start:.0f}s RAM={psutil.Process().memory_info().rss / 1e9:.1f}GB")


if __name__ == "__main__":
    main()
