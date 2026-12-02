"""Markdown tables from the measured final results, so that no number is copied by hand.

python scripts_v3/report.py --set new      # -> outputs/v3/report_new.md
python scripts_v3/report.py --set old      # -> outputs/v3/report_old.md (labelled post-hoc)

It reads only outputs/v3/final_<set>/ and configs_v3/frozen.json. It computes nothing new except counts of
the verdicts that evaluate.py already wrote. Rerunning it replaces only the Markdown file.
"""
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402

OTHERS = ["v2_hash", "v2_head", "madphash_lite", "photodna_approx", "sharpness"]
NAMES = {"v2_hash": "v2 hash (640 bits)", "v2_head": "v2 head (640 bits)",
         "madphash_lite": "MADPHash-lite (our reduced version, 2,048 bits, not official)",
         "photodna_approx": "PhotoDNA approximation (not the real PhotoDNA)", "sharpness": "sharpness only (shortcut check)"}
POINTS = {"all_benign": "every benign validation image, including the strong changes (main)",
          "standard": "only the kinds of benign image that v2 used, in the fit and in the test",
          "v2_original": "v2 and the baselines at their own v2 thresholds, v3 at its standard thresholds"}


def num(value, digits: int = 3) -> str:
    return "n/a" if pd.isna(value) else f"{value:.{digits}f}"


def with_interval(row: pd.Series, key: str) -> str:
    return f"{num(row[key])} [{num(row[f'{key}_low'])}, {num(row[f'{key}_high'])}]"


def sets_last(frame: pd.DataFrame) -> pd.DataFrame:
    """Puts the all_sets column after the single data sets."""
    if "all_sets" not in frame.columns:
        return frame
    return frame[[c for c in frame.columns if c != "all_sets"] + ["all_sets"]]


def markdown(frame: pd.DataFrame) -> str:
    frame = sets_last(frame)
    if frame.empty:
        return "(no rows)\n"
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def order(names, frozen: dict) -> list[str]:
    """v3 models first (main score first), then v2 and the baselines in a fixed order."""
    ours = []
    for model, score in frozen["main_score"].items():
        other = "hash" if score == "head" else "head"
        ours += [f"{model}_{score}", f"{model}_{other}"]
    rest = [n for n in OTHERS if n in set(names)] + sorted(set(names) - set(ours) - set(OTHERS))
    return [n for n in ours if n in set(names)] + rest


def label(name: str, frozen: dict) -> str:
    for model, score in frozen["main_score"].items():
        for kind in ("head", "hash"):
            if name == f"{model}_{kind}":
                main = " (main score)" if kind == score else ""
                shown = model if model.startswith("v3") else f"v3 {model}"
                return f"{shown} {kind}, {frozen['bits'][model]} bits{main}"
    return NAMES.get(name, name)


def by_data(table: pd.DataFrame, key: str, frozen: dict, interval: bool = True) -> pd.DataFrame:
    """Rows: methods. Columns: data sets, all_sets last. Cells: the value with its 95% interval."""
    sets = sorted(set(table["data"]) - {"all_sets"}) + (["all_sets"] if "all_sets" in set(table["data"]) else [])
    rows = []
    for method in order(table["method"].unique(), frozen):
        row = {"method": label(method, frozen)}
        for name in sets:
            hit = table[(table["method"] == method) & (table["data"] == name)]
            row[name] = "" if hit.empty else (with_interval(hit.iloc[0], key) if interval else num(hit.iloc[0][key]))
        rows.append(row)
    return pd.DataFrame(rows)


def write(folder: Path, frozen: dict) -> str:
    about = json.loads((folder / "about.json").read_text(encoding="utf-8"))
    read = {p.stem: pd.read_csv(p) for p in folder.glob("*.csv")}
    out = [f"# v3 final results: {about['set']} tests\n",
           f"Made by `scripts_v3/report.py` from `outputs/v3/{folder.name}`. "
           f"{about['images']} images from {about['photos']} photos, {about['resamples']} resamples of photos "
           f"for the 95% intervals.\n"]
    if about.get("post_hoc"):
        out.append("**POST-HOC.** These are v2's old test photos. v2's results on them were read on 2026-12-01 "
                   "before v3 was designed, so these photos are not unseen for the comparison.\n")
    out.append("Models: " + "; ".join(f"{m} ({frozen['bits'][m]} bits, seeds {', '.join(runs)}, main score "
                                      f"{frozen['main_score'][m]})" for m, runs in frozen["models"].items()) + "\n")
    det, diffs = read.get("detection", pd.DataFrame()), read.get("differences", pd.DataFrame())
    for view in ("labelled", "all_real_edits"):
        for point, meaning in POINTS.items():
            pick = det[(det["edits_counted"] == view) & (det["point"] == point)]
            if pick.empty:
                continue
            title = "labelled edits" if view == "labelled" else "all real edits (ambiguous edits count as edits)"
            out.append(f"\n## Detection, {title}, thresholds: {point}\n\nThresholds: {meaning}. "
                       f"1% false alarms on validation images; none was fitted on test images.\n")
            for negative, key, what in (("benign", "tpr", "TPR on edits"), ("benign", "fpr", "FPR on benign changes"),
                                        ("harmless_regen", "fpr", "FPR on harmless AI copies"),
                                        ("benign", "auc", "AUC, edits against benign changes")):
                part = pick[pick["negatives"] == negative]
                if not part.empty:
                    out.append(f"\n### {what}\n\n" + markdown(by_data(part, key, frozen)))
            d = diffs[(diffs["edits_counted"] == view) & (diffs["point"] == point) & (diffs["negatives"] == "benign")]
            if not d.empty:
                out.append("\n### Paired differences (v3 minus the other method, 95% interval over photos)\n\n"
                           "'better' or 'worse' only when the interval leaves out 0. Not corrected for the number "
                           "of comparisons.\n\n")
                d = d.assign(cell=[f"{r.difference:+.3f} [{r.low:+.3f}, {r.high:+.3f}] {r.verdict}"
                                   for r in d.itertuples()])
                table = d.pivot_table(index=["method", "against", "metric"], columns="data", values="cell",
                                      aggfunc="first").reset_index()
                table["method"] = [label(m, frozen) for m in table["method"]]
                out.append(markdown(table))
                sets = d[d["data"] != "all_sets"]
                if not sets.empty:
                    count = sets.groupby(["method", "against", "metric"])["verdict"].value_counts().unstack(
                        fill_value=0).reset_index()
                    count["method"] = [label(m, frozen) for m in count["method"]]
                    out.append("\nNumber of data sets (all_sets left out) with each verdict:\n\n" + markdown(count))
    main = read.get("detection", pd.DataFrame())
    main = main[(main["edits_counted"] == "labelled") & (main["point"] == "all_benign")] if len(main) else main
    for name, title, key in (("tpr_by_size", "TPR by edit size", "size"), ("tpr_by_tool", "TPR by edit tool", "generator"),
                             ("fpr_by_change", "FPR by benign change", "kind"),
                             ("fpr_by_harmless", "FPR by harmless AI copy", "kind")):
        t = read.get(name)
        if t is None or t.empty:
            continue
        t = t[(t["edits_counted"] == "labelled") & (t["point"] == "all_benign") & (t["data"] == "all_sets")]
        methods_ = order([c for c in t.columns if c not in {key, "images", "photos", "point", "data",
                                                            "edits_counted"}], frozen)
        shown = t[[key, "images", "photos", *methods_]].copy()
        shown[methods_] = shown[methods_].map(num)
        shown.columns = [key, "images", "photos", *[label(m, frozen) for m in methods_]]
        out.append(f"\n## {title} (all sets, labelled edits, all_benign thresholds)\n\n" + markdown(shown))
    seeds = read.get("seeds")
    if seeds is not None and not seeds.empty:
        s = seeds[(seeds["edits_counted"] == "labelled") & (seeds["point"] == "all_benign")].copy()
        s["method"] = [label(m, frozen) for m in s["method"]]
        for c in ("tpr_min", "tpr_max", "auc_min", "auc_max"):
            s[c] = s[c].map(num)
        out.append("\n## Spread between seeds (all_benign thresholds)\n\n"
                   + markdown(s[["data", "method", "seeds", "tpr_min", "tpr_max", "auc_min", "auc_max"]]))
    loc = read.get("localization")
    if loc is not None and not loc.empty:
        loc = loc[loc["edits_counted"] == "labelled"].copy()
        loc["cell"] = [with_interval(r, "iou") + f" (n={r['edits']})" for _, r in loc.iterrows()]
        table = loc.pivot_table(index=["grid", "size", "method"], columns="data", values="cell",
                                aggfunc="first").reset_index()
        out.append("\n## Localization: mean IoU of edited cells (map cut-offs from validation)\n\nTarget cells: at "
                   "least half edited, or the most edited cell when none is. Every real edit with a known area "
                   "counts, so this is not v2's published IoU rule.\n\n" + markdown(table))
        ld = read.get("localization_differences")
        if ld is not None and not ld.empty:
            ld = ld[(ld["edits_counted"] == "labelled") & (ld["size"] == "all")].copy()
            ld["cell"] = [f"{r.difference:+.3f} [{r.low:+.3f}, {r.high:+.3f}] {r.verdict}" for r in ld.itertuples()]
            out.append("\n### IoU differences from v2\n\n" + markdown(
                ld.pivot_table(index=["method", "grid"], columns="data", values="cell", aggfunc="first").reset_index()))
    cls = read.get("classes")
    if cls is not None and not cls.empty:
        c = cls[cls["edits_counted"] == "labelled"].copy()
        c["macro_f1"] = [f"{num(r.macro_f1)} [{num(r.low)}, {num(r.high)}]" for r in c.itertuples()]
        cols = [k for k in c.columns if k.startswith("correct_") or k.endswith("_called_benign")
                or k.endswith("_called_harmless")]
        c[cols] = c[cols].map(num)
        out.append("\n## Three classes (benign, harmless AI copy, semantic edit), v2's kinds of benign image\n\n"
                   + markdown(c[["data", "method", "images", "macro_f1", *cols]]))
    if len(main):
        out.append("\n## Notes\n\n- Every number above was read from the CSV files named at the top.\n"
                   "- A v3 model with several seeds is scored as the mean over its seeds; the spread is in the "
                   "seed table.\n")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["new", "old"], required=True)
    args = ap.parse_args()
    folder = ROOT / "outputs" / "v3" / f"final_{args.set}"
    if not (folder / "about.json").is_file():
        raise SystemExit(f"{folder} has no finished results")
    frozen = json.loads((ROOT / "configs_v3" / "frozen.json").read_text(encoding="utf-8"))
    path = ROOT / "outputs" / "v3" / f"report_{args.set}.md"
    path.write_text(write(folder, frozen), encoding="utf-8")
    print("written", path)


if __name__ == "__main__":
    main()
