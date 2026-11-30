"""Phase 5: white-box Variant A on at most 30 SAGI-D TEST edits.

python scripts/whitebox.py --run main

Run evaluate.py first. Its validation thresholds are used unchanged. Each method is attacked through its
own soft distance, and the 8-bit result is scored with the method's exact hash. head_score is also
reported, but it is not attacked directly. Edits that were missed before the attack are counted apart.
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.attack.pgd import pgd_minimise  # noqa: E402
from is_mlph.data.images import model_input  # noqa: E402
from is_mlph.data.objects import cluster_patches  # noqa: E402
from is_mlph.losses import soft_distance  # noqa: E402
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts.evaluate_extra import Scorer, open_canonical  # noqa: E402

MAX_EDITS = 30


def pixels(img) -> torch.Tensor:
    arr = np.array(model_input(img), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


class Attack:
    def __init__(self, scorer: Scorer) -> None:
        self.s = scorer
        self.k = scorer.cfg["objects"]["k"]
        scorer.net.eval()
        scorer.head.eval()
        for module in (scorer.net, scorer.head):
            module.requires_grad_(False)

    def outputs(self, tokens: torch.Tensor) -> dict:
        """Clusters are recomputed for each image and treated as constants in the gradient."""
        ids = cluster_patches(tokens[:, 1:], self.k) if self.s.net.cfg.use_object else None
        return self.s.net.forward_compact(self.s.net.compact_with_grad(tokens, ids))

    def distances(self, ref: torch.Tensor) -> dict:
        with torch.no_grad():
            ref_tokens = self.s.backbone.tokens_from_pixels(ref)
            ref_out = self.outputs(ref_tokens)

        def is_mlph(x):
            return soft_distance(self.outputs(self.s.backbone.tokens_from_pixels(x)), ref_out, self.s.lc).mean()

        def dino_cls_sign(x):
            # smooth version of "share of CLS signs that differ"
            a, b = self.s.backbone.tokens_from_pixels(x)[:, 0], ref_tokens[:, 0]
            return 0.5 * (1 - F.cosine_similarity(torch.tanh(a), torch.tanh(b), dim=-1)).mean()

        return {"is_mlph": is_mlph, "dino_cls_sign": dino_cls_sign}

    @torch.no_grad()
    def exact(self, ref: torch.Tensor, query: torch.Tensor) -> dict[str, float]:
        """Exact scores, with the same steps as the main evaluation (fp16 tokens, real signs)."""
        tokens = self.s.backbone.tokens_from_pixels(torch.cat([ref, query])).numpy().astype(np.float16)
        ours = self.s.ours(self.s.compact(tokens), [1], [0]).iloc[0]
        signs = tokens[:, 0] > 0
        return {"hash_score": float(ours["hash_score"]), "head_score": float(ours["head_score"]),
                "dino_cls_sign": float((signs[0] != signs[1]).mean())}


def summarise(res: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    """One row per attack and scored method. 'newly evades' counts only edits that were caught before."""
    rows = []
    for (attack, method), g in res.groupby(["attack", "method"], sort=False):
        before, after = g["before"] <= thresholds[method], g["after"] <= thresholds[method]
        caught = ~before
        rows.append({"attack": attack, "scored with": method, "edits": len(g),
                     "missed_before": int(before.sum()), "missed_after": int(after.sum()),
                     "caught_before": int(caught.sum()), "newly_evades": int((caught & after).sum()),
                     "new_evasion_rate": float(after[caught].mean()) if caught.any() else np.nan,
                     "mean_score_before": g["before"].mean(), "mean_score_after": g["after"].mean(),
                     # the smooth distance the attack lowers, to show whether the attack itself worked
                     "mean_soft_before": g["soft_before"].mean(), "mean_soft_after": g["soft_after"].mean(),
                     "soft_drop": 1 - g["soft_after"].mean() / max(g["soft_before"].mean(), 1e-12)})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--edits", type=int, default=MAX_EDITS)
    ap.add_argument("--labels", default="data/labeled.parquet")
    args = ap.parse_args()
    torch.set_num_threads(max(1, psutil.cpu_count(logical=False) - 1))

    scorer = Scorer(args.run)
    wb = scorer.cfg["whitebox"]
    out = ROOT / "outputs" / "eval" / args.run
    thresholds = json.loads((out / "thresholds.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(ROOT / args.labels)
    df = df[(df["dataset"] == "sagi_d") & (df["split"] == "test") & (df["label"] == "semantic_edit")]
    # one random edit per photo, so the photos are independent of each other
    df = df.sample(frac=1, random_state=scorer.cfg["seed"]).drop_duplicates("source_id")
    df = df.head(min(args.edits, MAX_EDITS))

    attack, rows, start = Attack(scorer), [], time.perf_counter()
    for n, row in enumerate(df.itertuples(), 1):
        ref, query = (pixels(open_canonical(ROOT / p)) for p in (row.ref_path, row.query_path))
        before = attack.exact(ref, query)
        for name, distance in attack.distances(ref).items():
            adv = pgd_minimise(query, distance, wb["eps"] / 255, wb["step"] / 255, wb["steps"])
            with torch.no_grad():   # the value that the attack really lowers
                soft_before, soft_after = float(distance(query)), float(distance(adv))
            change = float((adv - query).abs().max()) * 255
            if change > wb["eps"] + 0.01:
                raise SystemExit(f"the change limit was broken: {change}")
            after = attack.exact(ref, adv)
            # the IS-MLPH attack is scored on both IS-MLPH scores, the baseline attack on its own hash
            for method in (("hash_score", "head_score") if name == "is_mlph" else ("dino_cls_sign",)):
                rows.append({"image_id": row.image_id, "source_id": row.source_id, "attack": name,
                             "method": method, "before": before[method], "after": after[method],
                             "soft_before": soft_before, "soft_after": soft_after,
                             "max_pixel_change": change})
        print(f"{n}/{len(df)} {(time.perf_counter() - start) / n:.1f}s per edit (both attacks)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / "whitebox_scores.csv", index=False)
    table = summarise(res, thresholds)
    table.to_csv(out / "whitebox.csv", index=False)
    print(f"\neps={wb['eps']}/255 step={wb['step']}/255 steps={wb['steps']}, 224x224 input")
    print(table.round(4).to_string(index=False))
    print("soft_drop is the relative fall of the smooth distance that the attack lowers. If it is small, "
          "the attack was too weak to test the hash. If it is large but the exact score hardly changes, "
          "the attack did not carry over to the bits. Low evasion is not proof of security in either "
          "case, because a stronger or different attack may succeed.")
    print(f"DONE {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
