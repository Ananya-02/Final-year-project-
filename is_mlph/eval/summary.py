"""Build the measured-results part of RESULTS.md from saved files. No number is typed by hand."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from is_mlph.eval.figures import NAMES
from is_mlph.eval.metrics import auc, grouped_bootstrap

BEGIN = "<!-- AUTO:BEGIN made by scripts/summarise_results.py, do not edit by hand -->"
END = "<!-- AUTO:END -->"


def markdown(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            return "n/a" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v).replace("|", "/")

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def interval(value: float, low: float, high: float) -> str:
    return "n/a" if np.isnan(value) else f"{value:.3f} [{low:.3f}, {high:.3f}]"


def paired_auc_difference(df: pd.DataFrame, a: str, b: str, n: int = 1000, seed: int = 0,
                          negative: str = "benign") -> dict:
    """AUC of a minus AUC of b on the same pairs (semantic edits against one kind of negative).

    The interval resamples source photos. 'clearly better' needs the whole interval above 0.
    """
    d = df[df["label"].isin([negative, "semantic_edit"])]
    edit = (d["label"] == "semantic_edit").to_numpy()
    x, y = d[a].to_numpy(float), d[b].to_numpy(float)

    def diff(i):
        e = edit[i]
        return auc(x[i][~e], x[i][e]) - auc(y[i][~e], y[i][e])

    low, high, used = grouped_bootstrap(d["source_id"].to_numpy(), diff, n, seed)
    verdict = "clearly better" if low > 0 else "clearly worse" if high < 0 else "no clear difference"
    return {"difference": diff(np.arange(len(d))), "low": low, "high": high, "resamples": used,
            "verdict": verdict}


def detection_table(d: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Method": d["method"].map(NAMES), "Bits": d["bits"].map(lambda b: "-" if pd.isna(b) else int(b)),
        "TPR [95% CI]": [interval(*v) for v in zip(d["tpr"], d["tpr_low"], d["tpr_high"])],
        "FPR on these negatives [95% CI]": [interval(*v) for v in zip(d["fpr"], d["fpr_low"], d["fpr_high"])],
        "AUC [95% CI]": [interval(*v) for v in zip(d["auc"], d["auc_low"], d["auc_high"])]})


def insert(text: str, block: str) -> str:
    """Replace the marked part of the file, or add it at the end. The rest is never changed."""
    new = f"{BEGIN}\n{block.strip()}\n{END}"
    if BEGIN in text and END in text:
        return text[:text.index(BEGIN)] + new + text[text.index(END) + len(END):]
    if BEGIN in text or END in text:
        raise ValueError("only one of the two markers is in the file")
    return text.rstrip() + "\n\n" + new + "\n"


def build(root: Path, runs: list[str], main: str = "main", n_boot: int = 1000) -> tuple[str, list[str]]:
    """Returns (markdown, list of missing parts)."""
    base, missing, out = root / "outputs" / "eval", [], ["# Measured results (final data)\n"]

    def part(title: str, path: Path, make) -> None:
        if path.is_file():
            out.append(f"## {title}\nSource: `{path.relative_to(root).as_posix()}`\n\n{make(path)}\n")
        else:
            missing.append(f"{title} ({path.relative_to(root).as_posix()})")

    def labels(path):
        df = pd.read_parquet(path, columns=["dataset", "split", "label", "source_id"])
        t = df.groupby(["dataset", "split", "label"]).agg(pairs=("label", "size"),
                                                          photos=("source_id", "nunique")).reset_index()
        rule = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        return (f"Label rule (from SAGI-D train only): `{json.dumps(rule)}`. Ambiguous edits are not used "
                f"for training, tuning or the main tables. They have their own table below.\n\n"
                f"{markdown(t)}")

    part("Labelled pairs", root / "data" / "labeled.parquet", labels)

    def training(path):
        rows = []
        for run in runs:
            f = root / "outputs" / "checkpoints" / run / "result.json"
            if f.is_file():
                rows.append({"run": run, **json.loads(f.read_text(encoding="utf-8"))})
            else:
                missing.append(f"training result of {run}")
        return ("The validation scores below chose the epoch, so they are optimistic and are **not** test "
                f"results.\n\n{markdown(pd.DataFrame(rows))}")

    part("Training", root / "outputs" / "checkpoints" / main / "result.json", training)

    def detection(path):
        df, text = pd.read_csv(path), []
        for (name, view), d in df.groupby(["set", "view"], sort=False):
            first = d.iloc[0]
            text.append(f"### {name}, negatives: {view}\n{int(first['edits'])} semantic edits, "
                        f"{int(first['n_negatives'])} negatives, {int(first['photos'])} photos.\n\n"
                        + markdown(detection_table(d)))
        return ("Thresholds: 1% FPR on SAGI-D validation benign pairs, unchanged for every set. The FPR on a "
                "test set can therefore differ from 1%.\n\n" + "\n\n".join(text))

    part("Detection of semantic edits", base / main / "detection.csv", detection)

    def all_edits(path):
        df, text = pd.read_csv(path), []
        for (name, used), d in df.groupby(["set", "edits_used"], sort=False):
            text.append(f"### {name}: {used}\n{int(d.iloc[0]['edits'])} edits.\n\n"
                        + markdown(detection_table(d.assign(bits=np.nan)).drop(columns="Bits")))
        return ("The label rule leaves out ambiguous edits, which can make the main tables look easier than "
                "real use. Ambiguous edits are real AI edits, some with large changes and some with hardly "
                "any. Negatives are all benign variants, and the thresholds are the same as above.\n\n"
                + "\n\n".join(text))

    part("Including the ambiguous edits", base / main / "all_edits.csv", all_edits)

    def versus_sharpness(path):
        df, rows = pd.read_parquet(path), []
        df = df[df["set"] != "sagi_d_val"]
        for name, d in df.groupby("set"):
            matched = d[(d["label"] != "benign") | d["op"].str.startswith("size_match")]
            for view, data in (("all benign", d), ("size_match only", matched)):
                for m in ("hash_score", "head_score"):
                    r = paired_auc_difference(data, m, "sharpness", n_boot)
                    rows.append({"Set": name, "Negatives": view, "Method": NAMES[m],
                                 "AUC difference [95% CI]": interval(r["difference"], r["low"], r["high"]),
                                 "Against sharpness": r["verdict"]})
        t = pd.DataFrame(rows)
        weak = int((t["Against sharpness"] != "clearly better").sum())
        note = (f"**Warning: {weak} of {len(t)} comparisons are not clearly better than sharpness alone.** "
                "Those do not show that the method detects the edit itself." if weak else
                "Every comparison is clearly better than sharpness alone. This rules out that one cue, "
                "but not every possible shortcut.")
        return f"{note}\n\n{markdown(t)}"

    part("Same pairs: IS-MLPH against sharpness alone", base / main / "scores.parquet", versus_sharpness)

    def versus_all(path):
        df, rows = pd.read_parquet(path), []
        rivals = [m for m in NAMES if m in df.columns and m not in ("hash_score", "head_score")]
        for name, d in df[df["set"] != "sagi_d_val"].groupby("set"):
            for negative in ("benign", "harmless_regen"):
                if not (d["label"] == negative).any():
                    continue
                for m in rivals:
                    r = paired_auc_difference(d, "hash_score", m, n_boot, negative=negative)
                    rows.append({"Set": name, "Negatives": negative, "Baseline": NAMES[m],
                                 "AUC difference [95% CI]": interval(r["difference"], r["low"], r["high"]),
                                 "IS-MLPH hash score is": r["verdict"]})
        t = pd.DataFrame(rows)
        counts = t["IS-MLPH hash score is"].value_counts().to_dict()
        return ("IS-MLPH hash score minus each baseline. **Every** baseline is listed, so none is picked by its "
                "result. This table was added after the main test results had been seen. Intervals are not "
                f"corrected for the number of comparisons. Verdicts: `{json.dumps(counts)}`.\n\n"
                f"{markdown(t)}")

    part("Same pairs: IS-MLPH hash score against every baseline", base / main / "scores.parquet", versus_all)

    def attacker(path):
        df = pd.read_csv(path)
        df["method"] = df["method"].map(NAMES)
        return ("Evasion: lower is better. N is the number of semantic edits per reference.\n\n"
                + markdown(df[["set", *[c for c in df.columns if c != "set"]]]))

    part("Hardest-of-N attacker", base / main / "attacker.csv", attacker)
    part("Edited area", base / main / "area.csv", lambda p: markdown(
        pd.read_csv(p).assign(method=lambda d: d["method"].map(NAMES))
        [["set", "area", "edits", "method", "tpr", "auc"]]))
    part("Classes and localization", base / main / "extra.json",
         lambda p: "```json\n" + p.read_text(encoding="utf-8") + "\n```")
    for title, name, text in (
            ("Robustness (false-alarm rate)", "robustness", "Lower is better. SAGI-D test photos."),
            ("DISC21 distractors (false-match rate)", "distractors",
             "Lower is better. The licence is not verified. The decision head score is not a distance."),
            ("White-box attack, Variant A", "whitebox",
             "Low evasion is not proof of security. A small soft_drop means that the attack was weak.")):
        part(title, base / main / f"{name}.csv",
             lambda p, text=text: text + "\n\n" + markdown(pd.read_csv(p).replace(NAMES), 4))

    rows = []
    for run in runs:
        f = base / run / "detection.csv"
        if not f.is_file():
            missing.append(f"evaluation of {run}")
            continue
        d = pd.read_csv(f)
        d = d[(d["set"] == "sagi_d_test") & (d["view"] == "all benign")].set_index("method")
        rows.append({"Run": run, "Bits": int(d.loc["hash_score", "bits"]),
                     **{f"{short} {stat.upper()} [95% CI]": interval(
                         *(d.loc[m, c] for c in (stat, f"{stat}_low", f"{stat}_high")))
                        for m, short in (("hash_score", "Hash"), ("head_score", "Head"))
                        for stat in ("tpr", "auc")}})
    if rows:
        out.append("## Ablations, hash sizes and the median rule (SAGI-D test, all benign variants)\n"
                   "Each run was trained once with one seed, so small differences are not evidence. "
                   "`median_rule` uses other labels, so its task differs and its row **must not** be "
                   "compared directly with the others.\n\n" + markdown(pd.DataFrame(rows)) + "\n")
    out.append("## Missing parts\n" + ("\n".join(f"- {m}" for m in missing) if missing else "None.") + "\n")
    return "\n".join(out), missing
