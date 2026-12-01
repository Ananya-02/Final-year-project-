"""Fix the final models, thresholds and map cut-offs from validation images, before any final test.

python scripts_v3/freeze.py --small RUN --large RUN      # names without the seed, for example g16_640

Needs the validation scores of v2 and the baselines (score_others.py --name val) and of every seed of both
v3 models (predict.py --name val). It writes configs_v3/frozen.json and a draft of docs_v3/FROZEN.md. Both
must be read and committed before any test image may be used. It refuses to replace an existing freeze.
"""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.model import ModelConfig  # noqa: E402
from is_mlph_v3.results import V2_NAMES, BASELINES, column, fit_all, join, read_scores  # noqa: E402
from is_mlph_v3.store import Store  # noqa: E402
from scripts_v3.predict import checkpoint, file_hash  # noqa: E402

ITEMS, STORE = "data/v3/items_clean.parquet", "train_448"


def result(run: str) -> dict:
    return json.loads((checkpoint(run).parent / "result.json").read_text(encoding="utf-8"))


def report(run: str) -> dict:
    return json.loads((checkpoint(run).parent / "val_report.json").read_text(encoding="utf-8"))


def main_score(reports: list[dict]) -> str:
    """Rule 7: the score with the higher mean validation selection over the seeds. A tie goes to the head."""
    means = {k: sum(r[f"{k}_selection"] for r in reports) / len(reports) for k in ("head", "hash")}
    return "hash" if means["hash"] > means["head"] else "head"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", required=True)
    ap.add_argument("--large", required=True)
    args = ap.parse_args()
    paths = ROOT / "configs_v3" / "frozen.json", ROOT / "docs_v3" / "FROZEN.md"
    if any(p.exists() for p in paths):
        raise SystemExit("the design is already frozen. Nothing is replaced.")
    seeds = yaml.safe_load((ROOT / "configs_v3" / "experiments.yaml").read_text(encoding="utf-8"))["seeds"]
    models = {"v3_small": [f"{args.small}_s{s}" for s in seeds], "v3_large": [f"{args.large}_s{s}" for s in seeds]}
    runs = [r for names in models.values() for r in names]
    bits = {}
    for name, names in models.items():
        configs = [result(r)["config"]["model"] for r in names]
        if any(c != configs[0] for c in configs):
            raise SystemExit(f"the seeds of {name} have different model settings")
        bits[name] = ModelConfig(**configs[0]).total_bits
    if bits != {"v3_small": 640, "v3_large": 2048}:
        raise SystemExit(f"the plan says 640 and 2048 bits, but these models have {bits}")
    store = Store(ROOT / "cache" / "v3" / STORE)
    items = pd.read_parquet(ROOT / ITEMS)
    items = items[items["split"] == "val"]
    predictions = {r: pd.read_parquet(ROOT / "cache" / "v3" / "pred_val" / f"{r}.parquet") for r in runs}
    frame = join(items, read_scores(ROOT / "cache" / "v3" / "scores_val"), predictions, store)
    fitted = fit_all(frame, models)
    old = json.loads((ROOT / "outputs" / "eval" / "main" / "thresholds.json").read_text(encoding="utf-8"))
    fitted["cuts"]["v2_original"] = {m: old[V2_NAMES.get(m, m)] for m in BASELINES}
    frozen = {"models": models, "bits": bits,
              "main_score": {m: main_score([report(r) for r in names]) for m, names in models.items()},
              "best_epoch": {r: report(r)["epoch"] for r in runs},
              "checkpoints": {r: file_hash(checkpoint(r)) for r in runs}, **fitted}
    paths[0].write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# v3: frozen design", "",
             "Written by `scripts_v3/freeze.py` from validation images only, before any final test.",
             "Committed before any test image was scored. The exact values are in `configs_v3/frozen.json`.",
             "Nothing here is changed because of a test result.", "",
             *[f"- **{m}** ({bits[m]} bits): {', '.join(names)}. Main score: {frozen['main_score'][m]}."
               for m, names in models.items()],
             "- Thresholds: at most 1% false alarms on validation images, (a) over all benign images, including "
             "the strong changes, and (b) over the kinds that v2 used. v2 and the baselines are also shown with "
             "their original v2 thresholds.",
             f"- Validation images for the thresholds: {fitted['counts']}.", ""]
    paths[1].write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: frozen[k] for k in ("models", "bits", "main_score", "best_epoch", "counts")}, indent=2))
    print(pd.DataFrame(fitted["cuts"]).round(4).to_string())
    print("main columns:", {m: [column(r, s) for r in models[m]] for m, s in frozen["main_score"].items()})
    print("DONE. Read both files, then commit them.")


if __name__ == "__main__":
    main()
