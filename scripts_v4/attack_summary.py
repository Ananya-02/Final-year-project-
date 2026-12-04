"""Tables of A1 (white-box) and A2 (transfer) from the parts written by scripts_v4/attack_pixels.py. POST-HOC.

python scripts_v4/attack_summary.py outputs/v4/colab/A1_pixels       # -> outputs/v4/posthoc_v3/a1_a2_pixels/

- whitebox.csv: for each model and score, the share of edits caught before and after the worst of its own four
  attacks within each limit (an edit counts as newly missed only if it was caught before), with photo intervals.
- transfer.csv: the same, but the attacks were made against another model (A2).
- moved.csv: whether each attack lowered its own target. PLAN_v4 rule 5: an attack that lowers its target on fewer
  than 90% of the edits says nothing about robustness.
- control.csv: the scores before the attack against v3's published scores of the same edits (GPU against CPU).
Thresholds: frozen.json, all_benign (the values are stored in each part).
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.compare import Resampler  # noqa: E402
from scripts_v4.attack_pixels import NAMES  # noqa: E402

OUT = ROOT / "outputs" / "v4" / "posthoc_v3" / "a1_a2_pixels"
SCORES = ("hash", "head")


def read(folder: Path) -> pd.DataFrame:
    parts = sorted(Path(folder).glob("part_*.parquet"))
    if not parts:
        raise SystemExit(f"no parts in {folder}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def worst(res: pd.DataFrame, victim: str, attackers: list[str], score: str, eps: int) -> pd.DataFrame:
    """One row per edit: before, and the lowest score after any attack of `attackers` within eps."""
    rows = res[res["attacker"].isin(attackers) & (res["eps"] <= eps)]
    after = rows.groupby("edit")[f"after_{victim}_{score}"].min()
    first = res.drop_duplicates("edit").set_index("edit")
    before = first[f"before_{victim}_{score}"]
    return pd.DataFrame({"source_id": first["source_id"], "before": before,
                         "after": np.minimum(before, after.reindex(before.index)),
                         "cut": first[f"cut_{victim}_{score}"]})


def table(res: pd.DataFrame, models: list[str], transfer: bool, n: int) -> pd.DataFrame:
    out = []
    for victim in models:
        groups = [(a, [a]) for a in models if a != victim] if transfer else [(victim, [victim])]
        for attacker, attackers in groups:
            for score in SCORES:
                for eps in sorted(res["eps"].unique()):
                    w = worst(res, victim, attackers, score, eps).reset_index(drop=True)
                    before, after = (w["before"] > w["cut"]).to_numpy(), (w["after"] > w["cut"]).to_numpy()
                    draws = Resampler(w["source_id"].to_numpy(), n)
                    low, high = draws.interval(draws.values(lambda r: float(after[r].mean())))
                    out.append({"victim": victim, "attacker": attacker, "score": score, "eps": eps, "edits": len(w),
                                "share_caught_before": float(before.mean()), "share_caught_after": float(after.mean()),
                                "after_low": low, "after_high": high, "newly_missed": int((before & ~after).sum()),
                                "attack_success": float((~after[before]).mean()) if before.any() else np.nan})
    return pd.DataFrame(out)


def moved(res: pd.DataFrame) -> pd.DataFrame:
    out = res.assign(drop=res["objective_before"] - res["objective_after"])
    out["lowered"] = out["drop"] > 1e-6
    t = out.groupby(["attacker", "target", "eps"], sort=False).agg(
        edits=("drop", "size"), before=("objective_before", "mean"), after=("objective_after", "mean"),
        mean_drop=("drop", "mean"), lowered=("lowered", "mean")).reset_index()
    t["counts"] = t["lowered"] >= 0.9
    return t


def control(res: pd.DataFrame) -> pd.DataFrame:
    """Scores before the attack (this run) against v3's final evaluation (CPU) of the same edits."""
    pub = pd.read_parquet(ROOT / "outputs" / "v3" / "final_new" / "scores.parquet")
    first = res.drop_duplicates("edit").merge(pub, on="image_id", how="left", validate="one_to_one")
    rows = []
    columns = {"v2": {"hash": "v2_hash", "head": "v2_head"},
               **{name: {s: f"{run}__{s}" for s in SCORES} for run, name in NAMES.items()}}
    for model, cols in columns.items():
        if f"before_{model}_head" not in first:
            continue
        for score, c in cols.items():
            a, b, cut = first[f"before_{model}_{score}"], first[c], first[f"cut_{model}_{score}"]
            rows.append({"model": model, "score": score, "edits": int(b.notna().sum()),
                         "max_abs_difference": float((a - b).abs().max()),
                         "mean_abs_difference": float((a - b).abs().mean()),
                         "flag_changes": int(((a > cut) != (b > cut))[b.notna()].sum())})
    return pd.DataFrame(rows)


def main() -> None:
    folder = Path(sys.argv[1])
    res = read(folder)
    models = [m for m in ("v2", "v3_small", "v3_large") if (res["attacker"] == m).any()]
    out = OUT if not folder.name.endswith("smoke") else OUT.with_name(OUT.name + "_smoke")
    out.mkdir(parents=True, exist_ok=True)
    tables = {"whitebox": table(res, models, False, 1000), "transfer": table(res, models, True, 1000),
              "moved": moved(res), "control": control(res)}
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=False)
    manifests = sorted(folder.glob("manifest_*.json"))
    (out / "about.json").write_text(json.dumps({
        "post_hoc": True, "what": "A1 white-box and A2 transfer pixel attacks on the frozen v3 (v3's new tests)",
        "from": str(folder.relative_to(ROOT)) if folder.is_relative_to(ROOT) else str(folder),
        "edits": int(res["edit"].nunique()), "photos": int(res["source_id"].nunique()),
        "manifests": [m.name for m in manifests]}, indent=2), encoding="utf-8")
    pd.set_option("display.width", 220)
    print(tables["whitebox"].round(3).to_string(index=False))
    print(tables["transfer"][tables["transfer"]["score"] == "head"].round(3).to_string(index=False))
    print(tables["moved"].round(3).to_string(index=False))
    print(tables["control"].round(5).to_string(index=False))
    print(f"DONE {out}")


if __name__ == "__main__":
    main()
