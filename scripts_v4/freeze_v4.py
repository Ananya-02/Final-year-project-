"""Freeze v4 from validation images only (docs_v4/PLAN_v4.md, sections 4 and 5), before the fresh test is used.

python scripts_v4/freeze_v4.py            # reads outputs/v4/changes/plan_a_choice.json; commits and tags v4-frozen

v4_small and v4_large are the 3 seeds of each size with the changes kept for that size (none kept: the G2 baseline).
Thresholds (1% false alarms on the validation benign images: all of them, and v2's kinds) and map cut-offs are
fitted exactly as v3's (is_mlph_v3.results.fit_all) for v3 and v4 together; v3's must come out equal to its frozen
values. Writes configs_v4/frozen_v4.json and docs_v4/FROZEN_v4.md, commits them with the change verdicts and tags
v4-frozen. It refuses to replace an existing freeze.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from is_mlph_v3.frozen import git  # noqa: E402
from is_mlph_v3.model import ModelConfig  # noqa: E402
from is_mlph_v3.results import fit_all, join, read_scores  # noqa: E402
from is_mlph_v4.final import PREFIX, load_checkpoint, score  # noqa: E402
from is_mlph_v4.store import ColourStore  # noqa: E402

PLAN = yaml.safe_load((ROOT / "configs_v4" / "changes.yaml").read_text(encoding="utf-8"))
SIZES = {"v4_small": "g8_640+v2_score_weights", "v4_large": "g16_2048+v2_score_weights"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    paths = ROOT / "configs_v4" / "frozen_v4.json", ROOT / "docs_v4" / "FROZEN_v4.md"
    if any(p.exists() for p in paths):
        raise SystemExit("v4 is already frozen. Nothing is replaced.")
    torch.set_num_threads(15)
    choice = json.loads((ROOT / "outputs" / "v4" / "changes" / "plan_a_choice.json").read_text(encoding="utf-8"))
    v3 = json.loads((ROOT / "configs_v3" / "frozen.json").read_text(encoding="utf-8"))
    base = ROOT / "outputs" / "v4" / "checkpoints" / PLAN["baseline"]
    models = {k: list(v) for k, v in v3["models"].items()}
    files, search, kept = {}, {}, {}
    for model, run in SIZES.items():
        changes = choice["choice"][run]
        trained = [c for c in changes if c != "M2_alignment_search"]
        folder = base / "+".join(sorted(trained)) if trained else base
        kept[model] = changes
        search[model] = PLAN["M2_alignment_search"]["shares"] if "M2_alignment_search" in changes else None
        models[model] = []
        for seed in PLAN["seeds"]:
            name = f"{PREFIX}{run}_s{seed}"
            models[model].append(name)
            files[name] = (folder / f"{run}_s{seed}" / "best.pt").relative_to(ROOT).as_posix()
    store = ColourStore(ROOT / "cache" / "v4" / PLAN["baseline"])
    items = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    items = items[items["split"] == "val"]
    queries = items[items["label"] != "ref"]
    queries = queries[~queries["image_id"].isin(store.missing)].reset_index(drop=True)
    pred_dir = ROOT / "cache" / "v4" / "pred_val_frozen"
    pred_dir.mkdir(parents=True, exist_ok=True)
    predictions = {r: pd.read_parquet(ROOT / "cache" / "v3" / "pred_val" / f"{r}.parquet")
                   for m in v3["models"] for r in v3["models"][m]}
    for model in SIZES:
        for name in models[model]:
            target = pred_dir / f"{name}.parquet"
            if not target.is_file():
                pred = score(*load_checkpoint(ROOT / files[name]), queries, store, search[model])
                pred.to_parquet(pred_dir / "tmp", index=False)
                os.replace(pred_dir / "tmp", target)
            predictions[name] = pd.read_parquet(target)
            print("scored", name, flush=True)
    frame = join(items, read_scores(ROOT / "cache" / "v3" / "scores_val"), predictions, store)
    fitted = fit_all(frame, models)
    for point in ("all_benign", "standard"):
        for k, v in v3["cuts"][point].items():
            if abs(fitted["cuts"][point][k] - v) > 1e-6:
                raise SystemExit(f"v3's threshold {point} {k} came out {fitted['cuts'][point][k]}, frozen {v}")
    fitted["cuts"]["v2_original"] = v3["cuts"]["v2_original"]
    bits = {**v3["bits"]}
    for model in SIZES:
        cfgs = [json.loads(torch.load(ROOT / files[n], weights_only=True)["config"])["model"] for n in models[model]]
        bits[model] = ModelConfig(**cfgs[0]).total_bits
    frozen = {"models": models, "bits": bits, "files": files, "search": search, "changes_kept": kept,
              "main_score": {**v3["main_score"], "v4_small": "head", "v4_large": "head"},
              "checkpoints": {**v3["checkpoints"], **{n: sha(ROOT / p) for n, p in files.items()}},
              "store": PLAN["baseline"], **fitted}
    paths[0].write_text(json.dumps(frozen, indent=2, sort_keys=True), encoding="utf-8")
    lines = ["# v4: frozen design (post-hoc improvement of v3, Plan A)", "",
             "Written by `scripts_v4/freeze_v4.py` from validation images only, before the fresh test was used.",
             "The exact values are in `configs_v4/frozen_v4.json`. Nothing here is changed because of a test result.",
             "", "Changes tested one at a time against the G2 baseline (rule: `docs_v4/PLAN_v4.md`, section 4;",
             "settings: `configs_v4/changes.yaml`; verdicts: `outputs/v4/changes/`):", "",
             *[f"- {c}: " + ", ".join(f"{r.split('+')[0]} {'kept' if k else 'dropped'}" for r, k in v.items())
               for c, v in choice["verdicts"].items()], "",
             *[f"- **{m}** ({bits[m]} bits): changes {kept[m] or 'none (the G2 baseline, v3 trained again)'}; "
               f"seeds {', '.join(models[m])}. Main score: head." for m in SIZES],
             "- v3 and v2 keep their frozen thresholds (checked equal when fitted again).",
             f"- Validation images for the thresholds: {fitted['counts']}.", ""]
    paths[1].write_text("\n".join(lines), encoding="utf-8")
    git(ROOT, "add", "configs_v4/frozen_v4.json", "docs_v4/FROZEN_v4.md", "outputs/v4/changes",
        "outputs/v4/gates", *sorted({str(Path(f).parent.parent) for f in files.values()}))
    git(ROOT, "commit", "-q", "-m", "v4 frozen (Plan A): models, thresholds and map cut-offs from validation only\n\n"
        "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    git(ROOT, "tag", "v4-frozen")
    print(json.dumps({k: frozen[k] for k in ("models", "bits", "changes_kept", "search")}, indent=2))
    print("DONE: committed and tagged v4-frozen")


if __name__ == "__main__":
    main()
