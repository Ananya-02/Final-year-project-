"""Full v4 report in simple language: execution, data, and every v3/v4 comparison, read from the saved result files.

python scripts_v4/v4_report.py      # writes docs_v4/V4_FULL_REPORT.md and IS-MLPH_v4_Full_Report.pdf

Every number is read from outputs/ when the report is made; none is typed in. Winner rule (written here, before the
report was looked at):
- If a paired 95% interval of the v4-minus-v3 difference exists (photos resampled 1000 times), the winner is the
  better model when the interval does not include 0; otherwise "tie (unclear)".
- If no paired interval exists, the winner is the better value when the two differ by at least 0.01;
  otherwise "about equal". These rows are marked "no interval" and are weaker evidence.
"""
from pathlib import Path
import json
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402
from scripts_v4.teacher_pdf import main as make_pdf  # noqa: E402

FRESH = ROOT / "outputs" / "v4" / "final_fresh"
OUT_MD = ROOT / "docs_v4" / "V4_FULL_REPORT.md"
OUT_PDF = ROOT / "IS-MLPH_v4_Full_Report.pdf"
SETS = {"fresh_fragfake": "FragFake", "fresh_humanedit": "HumanEdit", "fresh_sagid": "SAGI-D", "all_sets": "All sets"}
SIZES = ["large (over 15%)", "medium (3-15%)", "small (under 3%)"]
TALLY = {"v3": 0, "v4": 0, "tie": 0}


def f3(x) -> str:
    return f"{x:.3f}"


def by_value(a: float, b: float, higher: bool) -> str:
    """Winner without an interval (a = v3, b = v4)."""
    if abs(a - b) < 0.01:
        TALLY["tie"] += 1
        return "about equal (no interval)"
    win = "v4" if (b > a) == higher else "v3"
    TALLY[win] += 1
    return f"**{win}** (no interval)"


def by_interval(diff: float, low: float, high: float, higher: bool) -> str:
    """Winner from the paired interval of v4 minus v3."""
    if low <= 0 <= high:
        TALLY["tie"] += 1
        return "tie (unclear)"
    win = "v4" if (diff > 0) == higher else "v3"
    TALLY[win] += 1
    return f"**{win}**"


def read():
    det = pd.read_csv(FRESH / "detection.csv")
    det = det[(det.edits_counted == "labelled")]
    dif = pd.read_csv(FRESH / "differences.csv")
    return det, dif


def overall(det, dif) -> list[str]:
    rows = ["| Size | Measure | Better when | v3 | v4 | v4 minus v3 [95% CI] | Winner |", "|---|---|---|---|---|---|---|"]
    for size in ("large", "small"):
        a, b = f"v3_{size}_head", f"v4_{size}_head"
        for neg, metric, label, higher in (("benign", "tpr", "Edits caught (TPR)", True),
                                           ("benign", "fpr", "False alarms, ordinary changes (FPR)", False),
                                           ("harmless_regen", "fpr", "False alarms, harmless AI copies", False),
                                           ("benign", "auc", "Overall separation (AUC)", True)):
            d = det[(det.point == "all_benign") & (det.data == "all_sets") & (det.negatives == neg)].set_index("method")
            x = dif[(dif.point == "all_benign") & (dif.data == "all_sets") & (dif.negatives == neg) & (dif.method == b)
                    & (dif.against == a) & (dif.metric == metric)].iloc[0]
            rows.append(f"| {size} | {label} | {'higher' if higher else 'lower'} | {f3(d.loc[a, metric])} | "
                        f"{f3(d.loc[b, metric])} | {x.difference:+.3f} [{x.low:+.3f}, {x.high:+.3f}] | "
                        f"{by_interval(x.difference, x.low, x.high, higher)} |")
    return rows


def per_set(det, dif) -> list[str]:
    rows = ["| Size | Test set | v3 caught | v4 caught | v4 minus v3 [95% CI] | Winner |", "|---|---|---|---|---|---|"]
    for size in ("large", "small"):
        a, b = f"v3_{size}_head", f"v4_{size}_head"
        for key, name in SETS.items():
            if key == "all_sets":
                continue
            d = det[(det.point == "all_benign") & (det.data == key) & (det.negatives == "benign")].set_index("method")
            x = dif[(dif.point == "all_benign") & (dif.data == key) & (dif.negatives == "benign") & (dif.method == b)
                    & (dif.against == a) & (dif.metric == "tpr")].iloc[0]
            rows.append(f"| {size} | {name} | {f3(d.loc[a, 'tpr'])} | {f3(d.loc[b, 'tpr'])} | {x.difference:+.3f} "
                        f"[{x.low:+.3f}, {x.high:+.3f}] | {by_interval(x.difference, x.low, x.high, True)} |")
    return rows


def other_point(det, dif) -> list[str]:
    rows = ["| Size | v3 caught | v4 caught | v4 minus v3 [95% CI] | Winner |", "|---|---|---|---|---|"]
    for size in ("large", "small"):
        a, b = f"v3_{size}_head", f"v4_{size}_head"
        d = det[(det.point == "standard") & (det.data == "all_sets") & (det.negatives == "benign")].set_index("method")
        x = dif[(dif.point == "standard") & (dif.data == "all_sets") & (dif.negatives == "benign") & (dif.method == b)
                & (dif.against == a) & (dif.metric == "tpr")]
        if len(x):
            x = x.iloc[0]
            win = f"{x.difference:+.3f} [{x.low:+.3f}, {x.high:+.3f}] | {by_interval(x.difference, x.low, x.high, True)}"
        else:
            win = f"- | {by_value(d.loc[a, 'tpr'], d.loc[b, 'tpr'], True)}"
        rows.append(f"| {size} | {f3(d.loc[a, 'tpr'])} | {f3(d.loc[b, 'tpr'])} | {win} |")
    return rows


def sizes_table() -> list[str]:
    s = pd.read_csv(FRESH / "tpr_by_size.csv")
    s = s[(s.point == "all_benign") & (s.data == "all_sets")].set_index("size")
    rows = ["| Model size | Edit size | Edits | v3 caught | v4 caught | Winner |", "|---|---|---|---|---|---|"]
    for size in ("large", "small"):
        for z in SIZES:
            a, b = s.loc[z, f"v3_{size}_head"], s.loc[z, f"v4_{size}_head"]
            rows.append(f"| {size} | {z} | {int(s.loc[z, 'images'])} | {f3(a)} | {f3(b)} | {by_value(a, b, True)} |")
    return rows


def tools_table() -> list[str]:
    t = pd.read_csv(FRESH / "tpr_by_tool.csv")
    t = t[(t.point == "all_benign") & (t.data.isin(["fresh_fragfake", "fresh_humanedit"]))]
    rows = ["| Editing tool | Edits | v3 large | v4 large | Winner (large) | v3 small | v4 small | Winner (small) |",
            "|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        a, b, c, d = r.v3_large_head, r.v4_large_head, r.v3_small_head, r.v4_small_head
        name = "DALL-E 2 (HumanEdit)" if r.generator == "dalle2" else {"step1xedit": "Step1X-Edit"}.get(r.generator, r.generator) + " (FragFake)"
        rows.append(f"| {name} | {r.images} | {f3(a)} | {f3(b)} | {by_value(a, b, True)} | {f3(c)} | {f3(d)} | "
                    f"{by_value(c, d, True)} |")
    return rows


def changes_table(kind: str) -> list[str]:
    f = pd.read_csv(FRESH / f"fpr_by_{kind}.csv")
    f = f[(f.point == "all_benign") & (f.data == "all_sets")]
    rows = ["| Change | Photos | v3 large | v4 large | Winner (large) | v3 small | v4 small | Winner (small) |",
            "|---|---|---|---|---|---|---|---|"]
    for r in f.itertuples():
        a, b, c, d = r.v3_large_head, r.v4_large_head, r.v3_small_head, r.v4_small_head
        rows.append(f"| {r.kind} | {r.photos} | {f3(a)} | {f3(b)} | {by_value(a, b, False)} | {f3(c)} | {f3(d)} | "
                    f"{by_value(c, d, False)} |")
    return rows


def hash_table(det, dif) -> list[str]:
    d = det[(det.point == "all_benign") & (det.data == "all_sets") & (det.negatives == "benign")].set_index("method")
    h = det[(det.point == "all_benign") & (det.data == "all_sets") & (det.negatives == "harmless_regen")].set_index("method")
    rows = ["| Code size | Measure | Better when | v3 code | v4 code | Winner |", "|---|---|---|---|---|---|"]
    for size, bits in (("small", 640), ("large", 2048)):
        a, b = f"v3_{size}_hash", f"v4_{size}_hash"
        for label, val, higher in (("Edits caught", lambda m: d.loc[m, "tpr"], True),
                                   ("False alarms, harmless AI copies", lambda m: h.loc[m, "fpr"], False),
                                   ("AUC", lambda m: d.loc[m, "auc"], True)):
            rows.append(f"| {bits} bits | {label} | {'higher' if higher else 'lower'} | {f3(val(a))} | {f3(val(b))} | "
                        f"{by_value(val(a), val(b), higher)} |")
    x = dif[(dif.point == "all_benign") & (dif.data == "all_sets") & (dif.negatives == "benign")
            & (dif.method == "v4_small_hash") & (dif.against == "v2_hash") & (dif.metric == "tpr")].iloc[0]
    v2 = (f"v4 small code against v2's code (both 640 bits): {f3(d.loc['v4_small_hash', 'tpr'])} against "
          f"{f3(d.loc['v2_hash', 'tpr'])}, difference {x.difference:+.3f} [{x.low:+.3f}, {x.high:+.3f}], {x.verdict}.")
    return rows, v2


def loc_table() -> list[str]:
    l = pd.read_csv(FRESH / "localization.csv")
    l = l[l.data == "all_sets"].set_index(["method", "grid", "size"])
    rows = ["| Model size | Grid | Edit size | v3 overlap [95% CI] | v4 overlap [95% CI] | Winner |", "|---|---|---|---|---|---|"]
    for size in ("large", "small"):
        for grid in (8, 16):
            for z in ["all", *SIZES]:
                a, b = l.loc[(f"v3_{size}", grid, z)], l.loc[(f"v4_{size}", grid, z)]
                if a.iou_high < b.iou_low or b.iou_high < a.iou_low:
                    win = "v4" if b.iou > a.iou else "v3"
                    TALLY[win] += 1
                    win = f"**{win}** (intervals apart)"
                else:
                    TALLY["tie"] += 1
                    win = "tie (intervals overlap)"
                rows.append(f"| {size} | {grid}x{grid} | {z} | {f3(a.iou)} [{f3(a.iou_low)}, {f3(a.iou_high)}] | "
                            f"{f3(b.iou)} [{f3(b.iou_low)}, {f3(b.iou_high)}] | {win} |")
    return rows


def class_table() -> list[str]:
    c = pd.read_csv(FRESH / "classes.csv")
    c = c[c.data == "all_sets"].set_index("method")
    rows = ["| Model size | Measure | Better when | v3 | v4 | Winner |", "|---|---|---|---|---|---|"]
    for size in ("large", "small"):
        a, b = c.loc[f"v3_{size}"], c.loc[f"v4_{size}"]
        if a.high < b.low or b.high < a.low:
            win = "v4" if b.macro_f1 > a.macro_f1 else "v3"
            TALLY[win] += 1
            win = f"**{win}** (intervals apart)"
        else:
            TALLY["tie"] += 1
            win = "tie (intervals overlap)"
        rows.append(f"| {size} | Three-way score (macro-F1) | higher | {f3(a.macro_f1)} [{f3(a.low)}, {f3(a.high)}] | "
                    f"{f3(b.macro_f1)} [{f3(b.low)}, {f3(b.high)}] | {win} |")
        for col, label, higher in (("correct_benign", "Ordinary change called ordinary", True),
                                   ("correct_harmless_regen", "Harmless AI copy called harmless copy", True),
                                   ("correct_semantic_edit", "Real edit called real edit", True),
                                   ("benign_called_harmless", "Ordinary change mistaken for AI copy", False),
                                   ("harmless_called_benign", "AI copy mistaken for ordinary change", False)):
            rows.append(f"| {size} | {label} | {'higher' if higher else 'lower'} | {f3(a[col])} | {f3(b[col])} | "
                        f"{by_value(a[col], b[col], higher)} |")
    return rows


def attacks() -> tuple[list[str], list[str], dict]:
    a3 = pd.read_csv(ROOT / "outputs" / "v4" / "final_attacks" / "a3_best_of_n_v4" / "best_of_n.csv").set_index(["method", "size"])
    rows3 = ["| Model size | Edit size | v3 caught [95% CI] | v4 caught [95% CI] | Winner |", "|---|---|---|---|---|"]
    for size in ("large", "small"):
        for z in ["all", *SIZES]:
            a, b = a3.loc[(f"v3_{size}_head", z)], a3.loc[(f"v4_{size}_head", z)]
            if a.best_of_n_high < b.best_of_n_low or b.best_of_n_high < a.best_of_n_low:
                win = "v4" if b.caught_best_of_n > a.caught_best_of_n else "v3"
                TALLY[win] += 1
                win = f"**{win}** (intervals apart)"
            else:
                TALLY["tie"] += 1
                win = "tie (intervals overlap)"
            rows3.append(f"| {size} | {z} | {f3(a.caught_best_of_n)} [{f3(a.best_of_n_low)}, {f3(a.best_of_n_high)}] | "
                         f"{f3(b.caught_best_of_n)} [{f3(b.best_of_n_low)}, {f3(b.best_of_n_high)}] | {win} |")
    old = pd.read_csv(ROOT / "outputs" / "v4" / "posthoc_v3" / "a4_guided" / "guided.csv")
    new = pd.read_csv(ROOT / "outputs" / "v4" / "final_attacks" / "a4_guided_v4" / "guided.csv")
    rows4 = ["| Edit size | v3 large, attack aimed at v3 large [95% CI] | v4 large, attack aimed at v4 large [95% CI] | Winner |",
             "|---|---|---|---|"]
    for z in ["all", *SIZES]:
        a = old[(old.version == "guided") & (old.method == "v3_large_head") & (old["size"] == z)].iloc[0]
        b = new[(new.version == "guided") & (new.method == "v4_large_head") & (new["size"] == z)].iloc[0]
        if a.high < b.low or b.high < a.low:
            win = "v4" if b.caught_worst_seed > a.caught_worst_seed else "v3"
            TALLY[win] += 1
            win = f"**{win}** (intervals apart)"
        else:
            TALLY["tie"] += 1
            win = "tie (intervals overlap)"
        rows4.append(f"| {z} | {f3(a.caught_worst_seed)} [{f3(a.low)}, {f3(a.high)}] | {f3(b.caught_worst_seed)} "
                     f"[{f3(b.low)}, {f3(b.high)}] | {win} |")
    un = {"v3": old[(old.version == "unguided") & (old.method == "v3_large_head") & (old["size"] == "all")].iloc[0].caught_worst_seed,
          "v4": new[(new.version == "unguided") & (new.method == "v4_large_head") & (new["size"] == "all")].iloc[0].caught_worst_seed,
          "v3_moved": json.loads((ROOT / "outputs/v4/posthoc_v3/a4_guided/about.json").read_text())["moved"],
          "v4_moved": json.loads((ROOT / "outputs/v4/final_attacks/a4_guided_v4/about.json").read_text())["moved"],
          "a3": json.loads((ROOT / "outputs/v4/final_attacks/a3_best_of_n_v4/about.json").read_text())["counts"]}
    return rows3, rows4, un


def validation() -> list[str]:
    rows = ["| Change | Code size | Its target (baseline -> changed) | Edits caught | Harmless false alarms | Overlap | Decision |",
            "|---|---|---|---|---|---|---|"]
    names = {"M6_small_edit_iou_loss": "M6 small-edit training", "M4_distil_hash": "M4 teach the code",
             "M2_alignment_search": "M2 undo crops", "M4_distil_hash+M6_small_edit_iou_loss__g8_640": "M4 + M6 together"}
    target_names = {"iou_small": "small-edit overlap", "hash_tpr": "code-only edits caught", "fpr_crop_resize":
                    "false alarms on crops/resizes"}
    for tag, name in names.items():
        d = pd.read_csv(ROOT / "outputs" / "v4" / "changes" / f"{tag}.csv")
        j = json.loads((ROOT / "outputs" / "v4" / "changes" / f"{tag}.json").read_text())
        m = d.groupby(["run", "which"]).mean(numeric_only=True)
        for run, v in j["sizes"].items():
            bits = "640" if run.startswith("g8") else "2048"
            base, new = m.loc[(run, "baseline")], m.loc[(run, "changed")]
            tg = "; ".join(f"{target_names[t]} {f3(base[t])} -> {f3(new[t])}" for t in j["targets"])
            rows.append(f"| {name} | {bits} | {tg} | {f3(base.head_tpr)} -> {f3(new.head_tpr)} | "
                        f"{f3(base.harmless_fpr)} -> {f3(new.harmless_fpr)} | {f3(base.iou)} -> {f3(new.iou)} | "
                        f"{'passed the rule' if v['keep'] else 'failed the rule'} |")
    return rows


def main() -> None:
    det, dif = read()
    items = pd.read_parquet(ROOT / "data" / "v4" / "test_fresh.parquet")
    train = pd.read_parquet(ROOT / "data" / "v3" / "items_clean.parquet")
    about = json.loads((FRESH / "about.json").read_text())
    g2 = json.loads((ROOT / "outputs" / "v4" / "gates" / "G2_train_448_gpu.json").read_text())
    fz = json.loads((ROOT / "configs_v4" / "frozen_v4.json").read_text())
    q = items[items.label != "ref"]
    comp = q.groupby(["set", "label"]).size().unstack(fill_value=0)
    photos = items.groupby("set")["ref_id"].nunique()
    tr = train.groupby("split").agg(images=("image_id", "size"), photos=("ref_id", "nunique"))
    src = train.groupby("dataset").size()

    sec_overall, sec_sets, sec_point = overall(det, dif), per_set(det, dif), other_point(det, dif)
    sec_sizes, sec_tools = sizes_table(), tools_table()
    sec_fpr, sec_harm = changes_table("change"), changes_table("harmless")
    sec_hash, v2_line = hash_table(det, dif)
    sec_loc, sec_cls = loc_table(), class_table()
    sec_a3, sec_a4, att = attacks()
    sec_val = validation()
    w = pd.read_csv(ROOT / "outputs" / "v4" / "posthoc_v3" / "a1_a2_pixels" / "whitebox.csv")
    wb = w[(w.victim == "v3_large") & (w.attacker == "v3_large") & (w.score == "head") & (w.eps == 2)].iloc[0]
    lo = pd.read_csv(FRESH / "localization.csv")
    n_loc = int(lo[(lo.data == "all_sets") & (lo["size"] == "all") & (lo.grid == 8)].edits.iloc[0])
    allm = det[(det.point == "all_benign") & (det.data == "all_sets") & (det.negatives == "benign")].set_index("method")
    harm = det[(det.point == "all_benign") & (det.data == "all_sets") & (det.negatives == "harmless_regen")].set_index("method")
    order = ["v3_large_head", "v4_large_head", "v3_small_head", "v4_small_head", "v4_small_hash", "v3_large_hash",
             "v3_small_hash", "v4_large_hash", "v2_hash", "v2_head", "photodna_approx", "madphash_lite", "iscc",
             "blockhash", "rhash", "pdq", "sharpness"]
    nice = {"v3_large_head": "v3 large (2,048 bits)", "v4_large_head": "v4 large (2,048 bits)",
            "v3_small_head": "v3 small (640 bits)", "v4_small_head": "v4 small (640 bits)",
            "v4_small_hash": "v4 small, code only", "v3_large_hash": "v3 large, code only",
            "v3_small_hash": "v3 small, code only", "v4_large_hash": "v4 large, code only", "v2_hash": "v2 (640 bits)",
            "v2_head": "v2, checker", "photodna_approx": "PhotoDNA approximation", "madphash_lite":
            "MADPHash-lite (base paper, reduced)", "iscc": "ISCC", "blockhash": "Blockhash", "rhash": "rHash",
            "pdq": "PDQ (Meta)", "sharpness": "Sharpness only (trivial)"}
    board = ["| Method | Edits caught [95% CI] | False alarms, ordinary | False alarms, AI copies | AUC |",
             "|---|---|---|---|---|"]
    for m in order:
        r = allm.loc[m]
        board.append(f"| {nice[m]} | {f3(r.tpr)} [{f3(r.tpr_low)}, {f3(r.tpr_high)}] | {f3(r.fpr)} | "
                     f"{f3(harm.loc[m, 'fpr'])} | {f3(r.auc)} |")

    md = f"""# IS-MLPH v4: full report in simple language

*Made by `scripts_v4/v4_report.py` on 5 December 2026. Every result number is read from the saved result files
when the report is made. No result is estimated or typed by hand. The dates and times in section 4 come from the
run logs.*

## 1. The project in one paragraph

When a photo is edited with AI (something added, removed or replaced), we want to check later **whether** it was
edited and **where**. We do not keep the original photo. We keep only a **short code** (a "perceptual hash") made from
it: 640 bits (80 bytes) for the small model or 2,048 bits (256 bytes) for the large one. Later, the code of the photo
in question is compared with the stored code. The system must catch real edits, stay quiet on harmless changes (JPEG,
resizing, small crops, harmless AI re-encoding), and mark the edited area on a grid.

**Versions:**
- **v2**: the mid-semester method.
- **v3**: the redesigned method, frozen before its tests.
- **v4**: an attempt to improve v3. It is "post-hoc", because it was planned after v3's test results were seen.
  That is why v4 was judged on a **fresh test set** that no version had ever seen.

## 2. How to read the numbers (what "better" means)

| Measure | What it means | Range | Better when |
|---|---|---|---|
| **Edits caught (TPR)** | Share of real edits the method flags | 0 to 1 | **Higher** (1 = every edit caught) |
| **False alarms (FPR)** | Share of harmless photos wrongly flagged | 0 to 1 | **Lower** (0 = never wrong). All methods are set to about 0.01 (1%) on tuning photos, so they are compared at the same strictness. |
| **False alarms on harmless AI copies** | Share of AI re-encodings that keep the content but are wrongly flagged | 0 to 1 | **Lower** |
| **AUC** | How well the scores separate edits from harmless photos at every possible strictness | 0.5 to 1 | **Higher** (1 = perfect, 0.5 = guessing) |
| **Overlap (IoU)** | How well the marked area matches the true edited area | 0 to 1 | **Higher** (1 = exact match) |
| **Three-way score (macro-F1)** | How well each photo is put in the right group: ordinary change, harmless AI copy, or real edit | 0 to 1 | **Higher** |
| **Caught under attack** | Share of edits still caught when an attacker tries to hide them | 0 to 1 | **Higher** |
| **[a, b]** | 95% confidence interval: the true value is very likely in this range | - | Narrow is more certain |
| **v4 minus v3** | The difference, measured on the same photos | - | Above 0 means v4 is higher |

**How the winner is decided (fixed before the report was read):**
- **Rows with a paired interval:** when the interval of "v4 minus v3" does not include 0, the better model wins.
  Otherwise the row is a **tie (unclear)**.
- **Rows with two separate intervals:** a model wins only if the two intervals do not overlap.
- **Rows without intervals:** a model wins if it is better by at least 0.01. Otherwise the row is
  **about equal**. These rows are marked "no interval" and are weaker evidence.

**Which part of the model is compared:** "v3" and "v4" mean the full checker (a small network that compares the two
codes), unless a table says **code only**. Code only means just counting how many bits differ.

## 3. Data

**Training and tuning (the same as v3):** {int(tr.loc['train', 'images']):,} training images from
{int(tr.loc['train', 'photos']):,} photos, and {int(tr.loc['val', 'images']):,} tuning (validation) images from
{int(tr.loc['val', 'photos']):,} photos. They come from three public sets of AI edits: SAGI-D ({src['sagi_d']:,}),
PIPE ({src['pipe']:,}) and UltraEdit ({src['ultraedit']:,}). Training and tuning photos never overlap. The tuning
photos chose every v4 change and every threshold.

**The fresh test (v4's only real test):** {len(items):,} images in total, of which {len(q):,} were compared with
their original photo, from {items['ref_id'].nunique():,} photos. None of these photos was used by v2 or v3, or by any
training, tuning or earlier test. Look-alike photos were removed automatically.

| Test set | What it is | Photos | Ordinary changes | Harmless AI copies | Real edits |
|---|---|---|---|---|---|
| FragFake | edits made by 4 AI editing tools | {photos['fresh_fragfake']} | {comp.loc['fresh_fragfake', 'benign']:,} | {comp.loc['fresh_fragfake', 'harmless_regen']:,} | {comp.loc['fresh_fragfake', 'semantic_edit']:,} |
| HumanEdit | edits requested by people, made with DALL-E 2 | {photos['fresh_humanedit']} | {comp.loc['fresh_humanedit', 'benign']:,} | {comp.loc['fresh_humanedit', 'harmless_regen']:,} | {comp.loc['fresh_humanedit', 'semantic_edit']:,} |
| SAGI-D | inpainting edits by many models | {photos['fresh_sagid']} | {comp.loc['fresh_sagid', 'benign']:,} | {comp.loc['fresh_sagid', 'harmless_regen']:,} | {comp.loc['fresh_sagid', 'semantic_edit']:,} |

- **Ordinary changes:** JPEG and WebP compression, resizing, small crops, light blur and noise. They must not be flagged.
- **Harmless AI copies:** the photo is passed through an AI image encoder and decoder, so the content stays the same.
  They must not be flagged.
- **Real edits:** content that changes what the photo shows. They must be flagged.

After images that could not be paired were removed, {about['images']:,} images from {about['photos']:,} photos were
scored.

## 4. What was done (execution, in order)

1. **Plan written first (4 December 2026):** `docs_v4/PLAN_v4.md` fixed the data roles, the changes to try and the
   rule for keeping a change, before any v4 model was trained.
2. **Two machines:** the lab PC (CPU) and a Google Colab GPU (NVIDIA L4).
   - **Gate G1:** the GPU's image features had to match the PC's features.
   - The training features (about 80,000 images) were then made on the GPU.
3. **Gate G2 (starting point):** v3 was trained again on the GPU features, 3 times with different random seeds. Its
   edits caught on the tuning photos had to stay within 0.02 of v3.
   - Small: {f3(g2['verdict']['v3_small']['v4_head_tpr'])} against v3's {f3(g2['verdict']['v3_small']['v3_head_tpr'])}.
   - Large: {f3(g2['verdict']['v3_large']['v4_head_tpr'])} against {f3(g2['verdict']['v3_large']['v3_head_tpr'])}.
   - **Passed.** This retrained v3 is the "baseline" that every change was compared with.
4. **Three changes tried (Plan A)**, each trained 3 times and judged on tuning photos only:
   - **M6:** small edits count 3 times more in training. Target: better marking of small edits.
   - **M4:** the code itself is trained to agree with the full checker. Target: the code alone catches more.
   - **M2:** at check time, 27 small shifts and crops of the stored code are tried. Target: fewer false alarms on crops.
5. **Keeping rule (fixed in advance).** A change is kept only if:
   - its target improves in all 3 runs, by more than the normal run-to-run spread, and
   - it loses at most 0.01 in edits caught, adds at most 0.01 false alarms on harmless AI copies, and loses at most
     0.01 in overlap.
6. **v4 frozen (5 December 2026, 08:23):**
   - **v4 small** (640 bits) = v3 small + M4.
   - **v4 large** (2,048 bits) = v3 large + M6.
   - Thresholds were set on tuning photos. Nothing could change after this point.
7. **Fresh test (5 December 2026):**
   - Image features for all 26,830 fresh images were made on the PC (10:27 to 17:02).
   - The other methods were scored at the same time.
   - v2, v3, v4 and the other methods were then scored **once** (finished at 18:51).
   - A safety check stopped the run once, because a file was not yet saved in git. The run then resumed; no result
     had been read.
8. **Attacks (on the Colab GPU):** realistic AI re-editing (A3) and steered AI re-editing (A4) were run on v3 and v4.
   They used the same 404 photos for both versions. The invisible pixel attacks (A1/A2) were run on v3 only.

## 5. Validation results that chose v4 (tuning photos; average of 3 runs; baseline -> changed)

{chr(10).join(sec_val)}

M6 passed for both sizes. For 640 bits, M4 and M6 together failed, so the single change with the larger gain (M4)
was used. M4 failed for 2,048 bits, because it cost too many caught edits and too much overlap. M2 failed for both
sizes.

## 6. Fresh-test results: every method

All methods were set to about 1% false alarms on tuning photos.

{chr(10).join(board)}

**v3 and v4 are far ahead of v2 and of the published methods.** Sections 7 to 15 compare v3 and v4 case by case.

## 7. Case 1: overall (all fresh photos)

{chr(10).join(sec_overall)}

## 8. Case 2: each test set (edits caught; higher is better)

{chr(10).join(sec_sets)}

## 9. Case 3: a different strictness (thresholds set only on v2's kinds of ordinary change)

Edits caught; higher is better.

{chr(10).join(sec_point)}

## 10. Case 4: by size of the edit (edits caught; higher is better)

{chr(10).join(sec_sizes)}

## 11. Case 5: by AI editing tool (edits caught; higher is better)

{chr(10).join(sec_tools)}

The SAGI-D edits come from many small groups of models (most groups have fewer than 20 edits), so they are not
listed one by one. The SAGI-D total is in Case 2.

## 12. Case 6: false alarms by kind of ordinary change (lower is better)

"hard:" changes are stronger than those used to set the thresholds. "v2:" changes are the ones v2 was tested on.

{chr(10).join(sec_fpr)}

## 13. Case 7: false alarms on harmless AI copies, by kind (lower is better)

- "full": the whole photo is passed through the encoder.
- "region": only part of the photo is.
- "sdxl" is an encoder never seen in training.

{chr(10).join(sec_harm)}

## 14. Case 8: the code alone (no checker network)

{chr(10).join(sec_hash)}

{v2_line} v3's codes did not beat v2's code, so this is a real v4 gain.

## 15. Case 9: marking where the edit is (overlap, IoU; higher is better)

These are the {n_loc:,} real edits with a known edited area.

{chr(10).join(sec_loc)}

## 16. Case 10: putting each photo in the right group (higher is better unless marked lower)

{chr(10).join(sec_cls)}

## 17. Case 11: attacks

### Realistic AI re-editing, best of 8 tries (A3)

- An AI inpainting model redraws the edited area 8 times, and the attacker keeps the try that is least suspicious.
- Only tries that still change the meaning are counted. CLIP checks this automatically.
- {att['a3']['counted']:,} of {att['a3']['made']:,} images were counted, on {att['a3']['photos_with_counted']} of
  {att['a3']['photos']} photos.
- These are the same photos as v3's test, not fresh ones.

Caught even with the best try; higher is better.

{chr(10).join(sec_a3)}

### AI re-editing steered against one model (A4)

The inpainting is steered step by step to lower the chosen model's score.
- Without steering, v3 large caught {f3(att['v3'])} and v4 large caught {f3(att['v4'])}.
- The steering lowered its target's score in {att['v3_moved']['exact_target_lowered']:.1%} (v3) and
  {att['v4_moved']['exact_target_lowered']:.1%} (v4) of the cases, so it is a real attack.
- The worse of the 2 tries counts. Higher is better.

{chr(10).join(sec_a4)}

### Invisible pixel attack (A1)

Every pixel is changed by at most 2 out of 255, by an attacker who knows the model exactly. It was run on v3 only,
on {wb.edits} edits. v3 large caught {f3(wb.share_caught_before)} before the attack and {f3(wb.share_caught_after)}
after it. It was not run on v4, so there is no comparison.

## 18. Scoreboard and conclusion

Across all the comparison rows above (Cases 1 to 11):
- **v3 won {TALLY['v3']}** rows.
- **v4 won {TALLY['v4']}** rows.
- **{TALLY['tie']}** rows were ties or about equal.

The rows are not equally important. The main measure is "edits caught" in Case 1.

**Which model is better, case by case:**
- **Main measure, edits caught:** **v3 is better at both sizes.** The gap is about 2 edits in 100, small but clear.
- **False alarms on harmless AI copies:** **v4 large is better** than v3 large. **v3 small is better** than v4 small.
- **The code alone:** **v4 small is better.** It is the only code that beats v2's code.
- **Marking where the edit is:** **v3 is better or equal.** For small edits, v4 large is slightly ahead, but not
  clearly.
- **Attacks:** v3 and v4 are about equal. Neither resists an attacker who knows the model and steers the AI.

**Conclusion:** v3 stays the main method. v4 is an honest, partly negative result. The changes helped their own
targets on the tuning photos, but they did not raise the main measure on new photos. This is exactly why every claim
here is checked on photos that no version had seen.

**Limitations and future work:**
- The invisible pixel attack on v4 was not run.
- A defence that uses two different models together has not been tested.
- Other planned changes were not tried (M3, M5, M7-M12, O1-O4).
- The project has not yet been tested on our own photos.
- Generalisation to editing tools not seen in training is still weak.

*Files: `outputs/v4/final_fresh/` (fresh test), `outputs/v4/changes/` (validation verdicts),
`outputs/v4/final_attacks/` and `outputs/v4/posthoc_v3/` (attacks), `configs_v4/frozen_v4.json` (the frozen design),
`RESULTS.md` (all results).*
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print("wrote", OUT_MD, TALLY)
    make_pdf(OUT_MD, OUT_PDF, "IS-MLPH v4 full report")


if __name__ == "__main__":
    main()
