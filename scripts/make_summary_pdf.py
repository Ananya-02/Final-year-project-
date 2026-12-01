"""Build the project summary PDF. Every result is read from the saved files when the PDF is made.

python scripts/make_summary_pdf.py            # writes IS-MLPH_Project_Summary.pdf in the project folder

Runs that have not finished are named as unfinished. Times that were not measured are called estimates.
Needs reportlab. It can run while stage 2 is running, because it only reads finished results.
"""
from datetime import datetime
from pathlib import Path
import json
import re
import sys

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.eval import figures as fg  # noqa: E402
from is_mlph.eval.figures import NAMES  # noqa: E402
from is_mlph.utils.config import ROOT, load_config  # noqa: E402

OUT = ROOT / "IS-MLPH_Project_Summary.pdf"
FIGS = ROOT / "outputs" / "report"
MAIN = ROOT / "outputs" / "eval" / "main"
WIDTH = A4[0] - 3.6 * cm
NAVY, LIGHT, LINE = colors.HexColor("#0e3d7e"), colors.HexColor("#eef4fc"), colors.HexColor("#c2c2c2")
NOTE = colors.HexColor("#fff6e5")

SETS = {"sagi_d_test": "SAGI-D test", "magicbrush_turn1": "MagicBrush turn 1",
        "magicbrush_later": "MagicBrush later turns", "opensdi_external_test": "OpenSDI",
        "tgif2_external_test": "TGIF2"}
SHORT = {"hash_score": "IS-MLPH hash", "head_score": "IS-MLPH head", "madphash_lite": "MADPHash-lite*",
         "dino_cls_sign": "DINOv2 CLS signs", "dino_patch_sign": "DINOv2 patch signs",
         "photodna_approx": "PhotoDNA approx.", "pdq": "PDQ", "iscc": "ISCC", "blockhash": "Blockhash",
         "rhash": "rHash", "sharpness": "Sharpness only"}
ABLATIONS = {
    "main": "Main model (640 bits)",
    "ablate_no_local": "No local branch",
    "ablate_no_object": "No object branch",
    "ablate_concat": "Concatenation instead of the gate",
    "ablate_no_hard": "No hardest-of-N loss",
    "ablate_no_negative": "No different-photo loss (our extra term)",
    "ablate_fixed_margin": "Fixed margin (not scaled by CLIP score)",
    "ablate_two_class": "Two classes instead of three",
    "ablate_cell16": "16 bits per cell (1152 bits)",
    "bits_256": "256 bits", "bits_384": "384 bits", "bits_1280": "1280 bits",
    "median_rule": "Median label rule (different labels, do not compare)"}

for name, file in (("Body", "arial.ttf"), ("Body-Bold", "arialbd.ttf"), ("Body-Italic", "ariali.ttf"),
                   ("Body-BoldItalic", "arialbi.ttf"), ("Mono", "consola.ttf")):
    pdfmetrics.registerFont(TTFont(name, rf"C:\Windows\Fonts\{file}"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-BoldItalic")

S = {
    "title": ParagraphStyle("title", fontName="Body-Bold", fontSize=19, leading=26, textColor=NAVY,
                            alignment=TA_CENTER),
    "sub": ParagraphStyle("sub", fontName="Body", fontSize=11.5, leading=17, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=15.5, leading=20, textColor=NAVY,
                         spaceBefore=14, spaceAfter=6, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=11.8, leading=15, spaceBefore=9, spaceAfter=3,
                         keepWithNext=1),
    "p": ParagraphStyle("p", fontName="Body", fontSize=9.6, leading=13.6, spaceAfter=5),
    "li": ParagraphStyle("li", fontName="Body", fontSize=9.6, leading=13.4, leftIndent=13, bulletIndent=3,
                         spaceAfter=2.5),
    "cell": ParagraphStyle("cell", fontName="Body", fontSize=8, leading=10.2),
    "head": ParagraphStyle("head", fontName="Body-Bold", fontSize=8, leading=10.2, textColor=colors.white),
    "cap": ParagraphStyle("cap", fontName="Body-Italic", fontSize=8.2, leading=11,
                          textColor=colors.HexColor("#555555"), spaceBefore=2, spaceAfter=7),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.2, leading=11.5, leftIndent=6),
    "toc1": ParagraphStyle("toc1", fontName="Body", fontSize=10.5, leading=17),
}

story = []


def h1(text):
    story.append(Paragraph(text, S["h1"]))


def h2(text):
    story.append(Paragraph(text, S["h2"]))


def p(text):
    story.append(Paragraph(text, S["p"]))


def bullets(*items):
    for item in items:
        story.append(Paragraph(item, S["li"], bulletText="•"))
    story.append(Spacer(1, 4))


def caption(text):
    story.append(Paragraph(text, S["cap"]))


def table(rows, widths=None, bold_first_col=False):
    """rows[0] is the header. widths are shares of the page width."""
    share = widths or [1] * len(rows[0])
    total = sum(share)
    body = [[Paragraph(str(c), S["head"]) for c in rows[0]]]
    for row in rows[1:]:
        body.append([Paragraph(f"<b>{c}</b>" if bold_first_col and i == 0 else str(c), S["cell"])
                     for i, c in enumerate(row)])
    t = Table(body, colWidths=[WIDTH * s / total for s in share], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    story.append(t)
    story.append(Spacer(1, 6))


def box(text, background=LIGHT):
    t = Table([[Paragraph(text, S["p"])]], colWidths=[WIDTH])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), background), ("BOX", (0, 0), (-1, -1), 0.6, LINE),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)
    story.append(Spacer(1, 7))


def code(*lines):
    for line in lines:
        story.append(Paragraph(line.replace("&", "&amp;").replace("<", "&lt;").replace(" ", "&nbsp;"), S["code"]))
    story.append(Spacer(1, 6))


def picture(path, width=WIDTH, text=""):
    from PIL import Image as Pil
    with Pil.open(path) as im:
        w, h = im.size
    story.append(KeepTogether([Image(str(path), width=width, height=width * h / w),
                               Paragraph(text, S["cap"])]))


def flow(steps):
    """A simple top-to-bottom diagram."""
    rows = []
    for i, (name, text) in enumerate(steps):
        rows.append([Paragraph(f"<b>{name}</b>", S["cell"]), Paragraph(text, S["cell"])])
        if i < len(steps) - 1:
            rows.append([Paragraph("<para align='center'>↓</para>", S["cell"]), ""])
    t = Table(rows, colWidths=[WIDTH * 0.27, WIDTH * 0.73])
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for i in range(0, len(rows), 2):
        style += [("BACKGROUND", (0, i), (0, i), colors.HexColor("#cce3fd")),
                  ("BOX", (0, i), (-1, i), 0.8, NAVY)]
    for i in range(1, len(rows), 2):
        style += [("TOPPADDING", (0, i), (-1, i), 0), ("BOTTOMPADDING", (0, i), (-1, i), 0)]
    t.setStyle(TableStyle(style))
    story.append(t)
    story.append(Spacer(1, 7))


# ---------- reading the saved results ----------

def read_log(name: str) -> str:
    path = ROOT / "logs" / name
    if not path.is_file():
        return ""
    raw = path.read_bytes().replace(b"\x00", b"")
    return raw.decode("utf-8", errors="ignore")


def step_times(name: str) -> tuple[dict[str, float], set[str], list[str]]:
    """Minutes of each step that ended with exit 0, plus the finished steps and the failed steps."""
    starts, minutes, done, failed = {}, {}, set(), []
    for clock, rest in re.findall(r"\d\d-\d\d (\d\d:\d\d:\d\d) (.+)", read_log(name)):
        now = sum(int(v) * f for v, f in zip(clock.split(":"), (3600, 60, 1)))
        rest = rest.strip()
        if rest.startswith("start "):
            starts[rest[6:]] = now
        elif m := re.match(r"(\S+) exit (-?\d+)", rest):
            if m[2] == "0":
                done.add(m[1])
                if m[1] in starts:
                    minutes[m[1]] = ((now - starts[m[1]]) % 86400) / 60
            else:
                failed.append(m[1])
    return minutes, done, failed


def md_tables(heading: str) -> list[list[list[str]]]:
    """Tables of one section of RESULTS.md, so measured values are not typed again."""
    text = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    part = text.split(f"## {heading}", 1)[1].split("\n## ", 1)[0]
    found, rows = [], []
    for line in part.splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip().replace("<", "&lt;") for c in line.strip("|").split("|")]
            if not all(re.fullmatch(r"-+", c) for c in cells):
                rows.append(cells)
        elif rows:
            found.append(rows)
            rows = []
    return found


def f3(v) -> str:
    return "n/a" if pd.isna(v) else f"{v:.3f}"


def pct(v) -> str:
    return "n/a" if pd.isna(v) else f"{100 * v:.1f}%"


def ci(row, col) -> str:
    return f"{row[col]:.3f} [{row[col + '_low']:.3f}, {row[col + '_high']:.3f}]"


cfg = load_config()
det = pd.read_csv(MAIN / "detection.csv").set_index(["set", "view", "method"]).sort_index()
every = pd.read_csv(MAIN / "all_edits.csv").set_index(["set", "edits_used", "method"]).sort_index()
attack = pd.read_csv(MAIN / "attacker.csv").set_index(["set", "method"]).sort_index()
area = pd.read_csv(MAIN / "area.csv")
robust = pd.read_csv(MAIN / "robustness.csv")
distract = pd.read_csv(MAIN / "distractors.csv").set_index("method")
white = pd.read_csv(MAIN / "whitebox.csv").set_index(["attack", "scored with"])
extra = json.loads((MAIN / "extra.json").read_text(encoding="utf-8"))
limits = json.loads((MAIN / "thresholds.json").read_text(encoding="utf-8"))
rule = json.loads((ROOT / "data" / "labeled.json").read_text(encoding="utf-8"))
labels = pd.read_parquet(ROOT / "data" / "labeled.parquet",
                         columns=["dataset", "split", "label", "kind", "source_id", "ref_id", "image_id"])
train_result = json.loads((ROOT / "outputs" / "checkpoints" / "main" / "result.json").read_text(encoding="utf-8"))
mins1, _, _ = step_times("stage1.log")
mins2, done2, failed2 = step_times("stage2.log")
now = datetime.now()
finished = "stage 2 finished" in read_log("stage2.log")

runs = [r for r in ABLATIONS if r not in ("main", "median_rule")]
ready = ["main"] + [r for r in [*runs, "median_rule"] if f"eval_{r}" in done2]
waiting = [r for r in [*runs, "median_rule"] if r not in ready]
pair_minutes = [mins2[f"train_{r}"] + mins2[f"eval_{r}"] for r in runs
                if f"train_{r}" in mins2 and f"eval_{r}" in mins2]
per_run = float(np.mean(pair_minutes))

B = "all benign"

DIFF = ROOT / "outputs" / "diffusion"
timing = json.loads((DIFF / "timing.json").read_text(encoding="utf-8")) if (DIFF / "timing.json").is_file() else None
new_edits = None
if (DIFF / "attacker_main.csv").is_file() and (DIFF / "counts_main.json").is_file():
    new_edits = (pd.read_csv(DIFF / "attacker_main.csv").set_index("method"),
                 json.loads((DIFF / "counts_main.json").read_text(encoding="utf-8")))
if new_edits:
    phase8 = "Done"
    log8 = (ROOT / "logs" / "diffusion_generate.log").read_bytes().replace(b"\0", b"").decode("utf-8", "ignore")
    speed8 = re.findall(r"([0-9.]+)s per image", log8)[-1]
elif timing:
    phase8 = (f"One image took {timing['seconds_per_image']:.1f} s. The results were not ready when this PDF "
              "was made")
else:
    phase8 = "Not started"

paired = [r for tab in md_tables("Same pairs: IS-MLPH hash score against every baseline") for r in tab[1:]]
verdicts = pd.Series([r[4] for r in paired]).value_counts()
sharp = [r for tab in md_tables("Same pairs: IS-MLPH against sharpness alone") for r in tab[1:]]


def d(s, m, col, view=B):
    return det.loc[(s, view, m), col]


ours, mad = "hash_score", "madphash_lite"
sag = "sagi_d_test"
conf = np.array(extra[sag]["confusion_rows_true_columns_predicted"])
wb_h, wb_d = white.loc[("is_mlph", "hash_score")], white.loc[("dino_cls_sign", "dino_cls_sign")]


def rob(op, level, m):
    return robust[(robust["op"] == op) & (robust["level"] == level) & (robust["method"] == m)]["rate"].iloc[0]


n_images = len(set(labels["ref_id"]) | set(labels["image_id"]))
n_photos = labels["source_id"].nunique()


def count(ds, split, label):
    return int(((labels["dataset"] == ds) & (labels["split"] == split) & (labels["label"] == label)).sum())


def photos(ds, split):
    return labels.loc[(labels["dataset"] == ds) & (labels["split"] == split), "source_id"].nunique()


# ---------- cover ----------
story += [Spacer(1, 3.2 * cm), Paragraph("IS-MLPH v2", S["title"]),
          Paragraph("Inpainting-Sensitive Multi-Level Perceptual Hashing", S["title"]), Spacer(1, 0.6 * cm),
          Paragraph("<b>Complete project summary</b><br/>Method, data, steps, results, comparisons, "
                    "limits and remaining work", S["sub"]),
          Spacer(1, 0.8 * cm),
          Paragraph("Ananya Anindita (2522111)<br/>Supervisor: Dr. Prabhakar Sharma Neog<br/>"
                    "Department of Computer Science and Engineering, NIT Silchar", S["sub"]),
          Spacer(1, 1 * cm)]
state = (f"Stages 1 and 2 have finished. Phase 8 (optional): {phase8[0].lower() + phase8[1:]}." if finished
         else f"Training and testing of the extra models are still running. {len(ready) - 1} of "
              f"{len(runs) + 1} extra models are finished. The main model's planned tests are finished.")
box(f"<b>Snapshot: {now:%d %B %Y, %H:%M}.</b> {state}<br/><br/>"
    "<b>About the numbers.</b> Results were measured in this project and are read from its saved files. "
    "Numbers from the mid-sem slides are not used as results. Times marked as estimates are not measured.")
story.append(PageBreak())

story.append(Paragraph("Contents", ParagraphStyle("c", parent=S["h1"])))
toc = TableOfContents()
toc.levelStyles = [S["toc1"]]
story += [toc, PageBreak()]

# ---------- 1 ----------
h1("1. The project in one page")
p("<b>Problem.</b> A perceptual hash is a short code for an image. Similar images should get similar codes, "
  "even after JPEG compression, resizing or a small crop. AI inpainting can replace an object and leave "
  "the rest of the image almost unchanged. A normal hash may then hardly change, so the edit is missed.")
p(f"<b>Idea.</b> IS-MLPH stores a 640-bit hash with two parts: 128 bits for the whole image, and 8 bits for "
  f"each cell of an 8×8 grid (512 bits). The grid keeps local evidence that a whole-image hash can lose. "
  "From the <b>two stored hashes alone</b>, a small network predicts the type of change and the edited area.")
p("<b>Goals.</b> (1) Stay stable under normal changes, (2) separate harmless AI regeneration from real "
  "(semantic) edits, and (3) show where the edit is.")
h2("Main findings")
bullets(
    f"<b>It works best on SAGI-D, the dataset it was trained on.</b> On separate test photos, the hash catches "
    f"<b>{pct(d(sag, ours, 'tpr'))}</b> of the semantic edits (95% interval "
    f"{pct(d(sag, ours, 'tpr_low'))} to {pct(d(sag, ours, 'tpr_high'))}), with "
    f"{pct(d(sag, ours, 'fpr'))} false alarms on normal changes and an AUC of {f3(d(sag, ours, 'auc'))}. "
    f"Its detection rate is higher than that of the five classical hashes and the two untrained "
    f"DINOv2 hashes.",
    f"<b>MADPHash-lite catches more edits on every test set</b> ({pct(d(sag, mad, 'tpr'))} on SAGI-D). It is "
    f"our small reimplementation, not the published MADPHash, and it stores 2048 bits. At its threshold, "
    f"it wrongly flags {pct(d(sag, mad, 'fpr', 'harmless_regen'))} of the harmless copies, against "
    f"{pct(d(sag, ours, 'fpr', 'harmless_regen'))} for IS-MLPH.",
    "<b>It is much weaker on the other datasets:</b> "
    + ", ".join(f"{SETS[s]} {pct(d(s, ours, 'tpr'))}" for s in list(SETS)[1:]) + ".",
    f"<b>Finding the edited area</b> works partly on SAGI-D (IoU "
    f"{f3(extra[sag]['localization_0.5']['iou'])}) and poorly elsewhere (IoU "
    f"{f3(min(extra[s]['localization_0.5']['iou'] for s in list(SETS)[1:]))} to "
    f"{f3(max(extra[s]['localization_0.5']['iou'] for s in list(SETS)[1:]))}).",
    f"<b>It does not resist an attacker who has the model.</b> Of the {int(wb_h['caught_before'])} edits "
    f"caught before the attack, {int(wb_h['newly_evades'])} were missed after it.",
    "<b>So the honest claim is limited.</b> IS-MLPH is a compact 640-bit hash that detects many SAGI-D "
    "edits, with few false alarms on normal changes. The results do not show that it is the best method "
    "overall, that it works equally well on other datasets, or that it is secure.")

# ---------- 2 ----------
h1("2. Background")
h2("The base paper")
p("M. Steinebach and Y. Yannikos, <i>Robust Hashing Meets Inpainting</i> (ARES 2025 Workshops), tests "
  "Blockhash, rHash, ISCC and PhotoDNA. The paper reports that these hashes struggle to detect inpainting "
  "but can react strongly to simple changes such as cropping. It shows a conflict between being <b>robust</b> "
  "to harmless changes and <b>sensitive</b> to real ones, and calls for semantically aware hashes.")
h2("The mid-sem work")
p("The mid-sem slides describe 43 original photos with 4 mask settings each (172 inpainted images), distance "
  "graphs for the classical hashes, and a comparison of crop and inpainting distances. <b>These images "
  "were not found on this PC, so that experiment was not repeated.</b> Its numbers are on the slides "
  "and are kept separate from the results here. A similar test on 200 SAGI-D photos is in section 8.10.")
h2("What this version adds")
bullets("A working global, object and local hash that is trained and tested.",
        "Three kinds of change (benign, harmless regeneration and semantic edit) instead of two.",
        "A map of the edited area that needs only the two stored hashes.",
        "Training on the hardest of a photo's available edits (up to 4).",
        "Four edit datasets, with three used only for testing, plus unrelated images as distractors.",
        "Comparisons with eight baseline methods and a sharpness-only control, fixed thresholds, and "
        "95% confidence intervals for the main detection results.",
        "Tests for robustness, the hardest edits, unrelated images, white-box attacks, parts of the model "
        "(ablations) and hash size.")

# ---------- 3 ----------
h1("3. What was done, step by step")
status2 = "Finished" if finished else "Running"
table([
    ["Phase", "What was done and how", "Status"],
    ["0. Setup and data", "Python 3.12 and Git installed. Data downloaded, opened and checked. Image pairs "
     "checked, black (failed) edits removed, and photo overlap between splits prevented.",
     "Done, except own images (missing) and DISC21 licence (open)"],
    ["1. Features and labels", "DINOv2 features saved for every image. Harmless copies made with a VAE. CLIP "
     "scores calculated, the label rule set on training data, and 72 labelled examples viewed.", "Done"],
    ["2. Model", "Hash network, 1-bit (sign) step, shift-tolerant comparison and decision head built, with "
     "tests.", "Done"],
    ["3. Training", f"Main model trained for {train_result['epochs_run']} epochs in "
     f"{train_result['train_seconds']:.0f} s (feature loading not included). It stopped early, and the best "
     "epoch was chosen on validation data.", "Done"],
    ["4. Baselines", "Five classical hashes, two untrained DINOv2 hashes, a sharpness-only control and "
     "MADPHash-lite.", "Done. NeuralHash is not available"],
    ["5. Evaluation", "Detection, harmless copies, ambiguous edits, edited area, hardest edit, localization, "
     "robustness, unrelated images and white-box attack.", "Done for the main model"],
    ["6. Ablations and sizes", "Eight models with one part changed, three other hash sizes, and one run with "
     "the median label rule.", f"{len(ready) - 1} of {len(runs) + 1} done"
     + (f". Not finished: {', '.join(waiting)}" if waiting else "")],
    ["7. Reporting", "The code for tables and figures is ready. The summary has no missing parts, all tests "
     "passed, and all 8 figures were checked by eye.", "Done" if finished and new_edits
     else "Done for stage 2" if finished
     else "Waiting for stage 2"],
    ["8. Optional diffusion attack", "Stable Diffusion inpainting on this CPU makes new edits of SAGI-D test "
     "photos, with several versions of each. One training image was timed first.", phase8],
], [1.35, 4.4, 1.7], bold_first_col=True)
p(f"<b>Stage 1</b> prepares the final data, and <b>stage 2</b> trains and tests the models. Stage 2 status: "
  f"<b>{status2}</b>. Failed steps in its current log: <b>{', '.join(failed2) or 'none'}</b>.")
p("<b>Software tests.</b> All 226 automatic tests passed after the last run. They check that the code works as "
  "intended, but not that the research results are strong.")
p("<b>Computer.</b> Windows 11, Intel i7-13700, 15.7 GB RAM, no GPU. DINOv2 was therefore kept frozen, and "
  "only the small hash network and decision head were trained. The datasets are limited subsets.")

# ---------- 4 ----------
h1("4. Images and datasets")
p(f"The final labelled data uses <b>{n_images:,} different images</b> (references, normal variants, harmless "
  f"copies and edits) made from <b>{n_photos:,} different source photos</b>. It has <b>{len(labels):,} "
  f"pairs</b>, each comparing one image with its reference. Most of these images are not new photos: "
  f"{int((labels['kind'] == 'benign').sum()):,} are normal variants made by the project. The 3,000 DISC21 "
  "images are extra and not part of these totals.")
h2("4.1 Where the images came from")
table([
    ["Dataset", "Used for", "Amount used", "Licence"],
    ["SAGI-D (Kaggle, version 8)", "Training, validation and main test",
     "4,100 edits selected, 4,076 used", "CC BY 4.0"],
    ["MagicBrush (test split)", "External test only", "1,053 edits of 535 photos", "CC BY 4.0"],
    ["OpenSDI (FLUX)", "External test only", "423 edits of 423 photos", "CC BY-SA 4.0"],
    ["TGIF2 (FLUX.1 Fill)", "External test only", "2,997 edits downloaded, 2,803 used (333 photos)",
     "CC BY-SA 4.0"],
    ["DISC21", "Unrelated images, test only", "3,000 images", "<b>Not verified</b>"],
    ["Own images", "Repeat of the mid-sem test", "Not found, so not used", "Own images"],
], [1.7, 1.8, 2.3, 1.2], bold_first_col=True)
p("“External” means that the dataset was never used to train the model or choose thresholds. The full SAGI-D "
  "dataset is 194.8 GB, so a subset was used. Photos with 2 to 4 edits were chosen more often, because the "
  "hardest-edit test needs several edits per photo. The subset therefore does not have SAGI-D's natural mix.")
h2("4.2 Final number of pairs")
rows = [["Set", "Photos", "Semantic edits", "Ambiguous edits", "All edits", "Harmless copies", "Normal variants"]]
for ds, split, name in (("sagi_d", "train", "SAGI-D train"), ("sagi_d", "val", "SAGI-D validation"),
                        ("sagi_d", "test", "SAGI-D test"), ("magicbrush", "external_test", "MagicBrush"),
                        ("opensdi", "external_test", "OpenSDI"), ("tgif2", "external_test", "TGIF2")):
    sem, amb = count(ds, split, "semantic_edit"), count(ds, split, "ambiguous")
    rows.append([name, f"{photos(ds, split):,}", f"{sem:,}", f"{amb:,}", f"{sem + amb:,}",
                 f"{count(ds, split, 'harmless_regen'):,}", f"{count(ds, split, 'benign'):,}"])
table(rows, [1.6, 0.8, 1, 1.1, 0.9, 1, 1], bold_first_col=True)
caption("A few photos are in more than one test set, so the photo counts add up to slightly more than "
        "the total above. No test photo is used for training or validation.")
h2("4.3 Normal (benign) variants")
p("Every reference has 7 variants: JPEG 50, JPEG 90, resize to half and back, crop 10, crop 30, WebP 75, and "
  "<b>size_match</b>. Six were planned, and size_match was added because edited images often had a "
  "different size from their reference. It resizes the reference to the size of one of its edits. If that "
  "size is the same, it uses a fixed scale from 0.4 to 0.9 for that photo.")
h2("4.4 Data checks")
bullets(
    "<b>No photo in both training and test:</b> each photo has one ID across all datasets. 23 SAGI-D "
    "training or validation edits were removed because their photo is in an external test set. "
    "The final overlap check passed.",
    "<b>Failed edits:</b> 195 edits had a masked area that was simply black (194 in TGIF2 and 1 in SAGI-D "
    "training) and were removed. A pixel rule found them, not a model. TGIF2 test images helped set this "
    "rule, before any model was tested on them.",
    "<b>Pair checks:</b> all 2,997 TGIF2 pairs and 423 OpenSDI pairs matched outside the edited area. "
    "Four other OpenSDI pairs could not be checked and were left out.",
    "<b>Alignment:</b> 300 random SAGI-D training pairs were checked, and 299 could be measured. The largest "
    "shift was 1.97 pixels. One grid cell is 32 pixels wide at that scale.",
    "<b>MagicBrush masks:</b> the <i>transparent</i> area shows the edit. In the examples viewed, edited "
    "images had a small watermark and first-turn originals did not, so turn 1 is reported separately.")

# ---------- 5 ----------
h1("5. Methodology")
h2("5.1 Pipeline")
flow([
    ("1. Prepare the image", "Convert to RGB and limit the long side to 512 pixels (never enlarge). Every "
     "image goes through this step."),
    ("2. DINOv2-S/14 (frozen)", "Resize to 224×224. DINOv2 gives 1 whole-image (CLS) token and 256 patch "
     "tokens (16×16), each with 384 values."),
    ("3. Three kinds of information", "<b>Global:</b> CLS token. <b>Object:</b> averages of 6 groups of "
     "similar patches. <b>Local:</b> patch averages on an 8×8 grid."),
    ("4. Combine with a gate", "For each cell, a learned gate balances local detail against "
     "global and object information."),
    ("5. Turn values into bits", "The sign of each output gives one bit: 128 global bits + 64 cells × 8 bits "
     "= <b>640 bits (80 bytes)</b>. Only these bits are stored."),
    ("6. Compare two hashes", "Use Hamming distance (the share of bits that differ). Each cell is compared "
     "with the cells around the same place (3×3) and keeps the smallest distance."),
    ("7. Decision head", "Uses only the two hashes to predict benign, harmless or semantic, and an "
     "8×8 map of the edited area."),
])
h2("5.2 Object groups")
p("The plan used MobileSAM object masks, but only for reference images. References and edited images would "
  "then be processed differently, and the model could learn that difference instead of the edit. "
  "So the plan's fallback is used for <b>every</b> image: its patch tokens are split into K = 6 groups with "
  "cosine k-means. The starting points are not random, so the groups are repeatable. "
  "These groups act like objects, but they are not true object masks.")
h2("5.3 Combining the levels and making bits")
p("Global, object and local features are each projected to 192 values: <i>g</i>, <i>o</i> and <i>l</i>. "
  "For each cell:")
code("context = W1 [g ; o]", "gate    = sigmoid( W2 [g ; o ; l] )",
     "cell    = gate * l + (1 - gate) * context",
     "global bits = sign( Wg g )        cell bits = sign( Wc cell )")
p("The global bits come from the global branch only. Cell bits use all three levels. The sign step has no useful "
  "gradient, so training uses a <b>straight-through estimator</b>: real signs going forward and the "
  "gradient of tanh going backward. The model has <b>443,564 trained parameters</b> (433,480 in the hash "
  "network and 10,084 in the decision head).")
h2("5.4 Hash score")
code("score = 0.5 x (global Hamming distance)",
     "      + 0.5 x (average of the 6 most different cells out of 64)")
p("Each Hamming distance is the share of bits that differ. Averaging all 64 cells would hide a small "
  "edit, so only the most different 10% are used. The 3×3 comparison allows small shifts, such as "
  "those from a small crop. A higher score means that an edit is more likely.")
h2("5.5 Decision head")
p("The input is an 8×8 map of cell distances and an 8×8 map filled with the global distance. "
  "Two 3×3 convolution layers with 32 channels feed two outputs: an 8×8 edit map and the class. "
  "The <b>head score</b> is the probability of a semantic edit.")
h2("5.6 Training losses")
p("Training uses a smooth version of the hash score, where <i>d</i> is the distance from an image to its "
  "reference. <i>δ</i> is the CLIP change score, scaled from 0 to 1. The semantic margin is "
  "<i>m</i>(δ) = 0.1 + 0.4δ, so larger content changes are pushed further away.")
w = cfg["loss"]["weights"]
table([
    ["Loss", "What it does", "Formula", "Weight"],
    ["Pull", "Keeps normal variants close", "mean d(benign)", w["pull"]],
    ["Order", "Puts the three classes in order: benign &lt; harmless &lt; semantic",
     "max(0, d_b + 0.1 − d_h) + max(0, d_h + m(δ) − d_s)", w["order"]],
    ["Hardest-of-N", "Pushes a photo's closest semantic edit past the largest benign distance sampled for it",
     "max(0, max d_b + 0.1 + m(δ) − min d_s)", w["hard"]],
    ["Different photos (extra term)", "Keeps different photos apart", "max(0, 0.3 − d(photo A, photo B))",
     w["negative"]],
    ["Class", "Predicts the type of change. Classes count equally", "cross-entropy", w["cls"]],
    ["Location", "Predicts the edited cells. The target is empty unless the edit is semantic",
     "binary cross-entropy + Dice", w["loc"]],
    ["Bit balance", "Makes each bit +1 about half the time and avoids repeated bits",
     "mean² + correlation²", w["balance"]],
], [1.35, 2.6, 2.6, 0.65], bold_first_col=True)
caption("d_b, d_h and d_s are benign, harmless and semantic distances. In the hardest-of-N loss, max d_b is "
        "over the sampled benign variants and min d_s over that photo's semantic edits. "
        "The formulas are shortened. The exact versions are in is_mlph/losses/objective.py.")
h2("5.7 Training settings")
t = cfg["train"]
table([
    ["Setting", "Value"],
    ["Optimizer", f"AdamW, learning rate {t['lr']} with cosine decay, weight decay {t['weight_decay']}, "
     f"gradient limit {t['grad_clip']}"],
    ["Batch", f"{t['refs_per_batch']} photos, each with {t['benign_per_ref']} random normal variants and all "
     "its harmless copies and semantic edits"],
    ["Epochs", f"At most {t['epochs']}, stopping after {t['patience']} epochs without a better validation "
     f"result. The main model ran {train_result['epochs_run']} epochs, and the best was epoch 7"],
    ["How the epoch was chosen", "Highest validation detection rate of the head at 1% false alarms. AUC breaks ties"],
    ["Validation score of that epoch", f"Detection rate {f3(train_result['best_val_tpr'])}, AUC "
     f"{f3(train_result['best_val_auc'])}. <b>This is not a test result.</b> It is optimistic because it "
     "chose the epoch"],
    ["Seed", f"{cfg['seed']}. Each model was trained once"],
], [1.5, 5])

# ---------- 6 ----------
h1("6. How the labels were made")
p("<b>CLIP change score.</b> The area around the mask is cut out of the reference and the edited image. "
  "CLIP ViT-B/16 compares the two crops, and the score is 1 − their cosine similarity. "
  "The hash uses DINOv2 features, not CLIP features.")
bullets(
    "<b>Benign:</b> the 7 normal variants.",
    "<b>Harmless regeneration:</b> each SAGI-D photo has two copies passed through the Stable Diffusion VAE. "
    "One is fully regenerated, and the other changes only inside a real edit's mask. There is no prompt or "
    "planned edit. Small faces and text can still change. The external sets have no copies of this kind.",
    f"<b>Cut-off τ = {rule['tau_raw']:.4f}:</b> the 95th percentile of the scores of the "
    f"{rule['n_harmless']:,} harmless SAGI-D training copies. Only training data was used.",
    "<b>Semantic edit:</b> a real edit with a score of at least τ.",
    "<b>Ambiguous:</b> a real edit below τ. These edits are left out of training, tuning and the main "
    "tables. They have their own results in section 8.4.")
p(f"<b>Why the planned rule was changed.</b> The plan called edits below the median CLIP score harmless. In "
  f"the examples checked, that group included real changes, such as a removed car. With that rule, "
  f"1,447 of the {rule['n_edits']:,} training edits would be called harmless. It is therefore run "
  f"only as a separate check, with a median of {rule['median_raw']:.4f}.")
box("<b>Label check and its limits.</b> Claude (the AI assistant) looked at 72 SAGI-D training examples. All "
    "24 semantic examples showed visible changes. The 12 random harmless copies kept their main content. "
    "Some of the 12 harmless copies with the highest scores had smeared faces or garbled text. Many of the "
    "24 ambiguous examples were real edits. <b>No person has checked these labels yet.</b> Please check the "
    "sheets with your supervisor: outputs/checks/labels_*.jpg (not the labels_partial_* files).", NOTE)

# ---------- 7 ----------
h1("7. Comparison methods and test rules")
h2("7.1 Methods compared")
table([
    ["Method", "How it works here", "Stored size"],
    ["Blockhash", "16×16 grey image, compared with its median", "256 bits"],
    ["rHash", "As Blockhash, but each quarter has its own median", "256 bits"],
    ["ISCC", "DCT hash based on the base paper's description, not the official iscc-core", "64 bits"],
    ["PhotoDNA approximation", "Sobel edge features. <b>Not Microsoft's real PhotoDNA</b>", "1,152 bits"],
    ["PDQ", "Meta's PDQ through the pdqhash package", "256 bits"],
    ["DINOv2 CLS signs", "Signs of the untrained (frozen) CLS features", "384 bits"],
    ["DINOv2 patch signs", "Signs of all frozen patch features", "98,304 bits"],
    ["MADPHash-lite*", "<b>Our reduced reimplementation</b>: EfficientNet-B0, 64 real values, triplet losses, "
     "trained on 800 photos for 3 epochs, scored with L2 distance", "2,048 bits"],
    ["Sharpness only", "Control: change in sharpness. It is not a hash", "-"],
    ["NeuralHash", "<b>Not available.</b> No legitimate model files were provided", "-"],
], [1.5, 4.4, 1.1], bold_first_col=True)
caption("* MADPHash-lite is based on a short description. The original paper and code were not checked and its "
        "settings were not tuned, so its results say nothing about the published MADPHash.")
h2("7.2 Test rules")
bullets(
    "<b>Fixed thresholds:</b> each method's threshold allows at most 1% false alarms on the SAGI-D "
    "<b>validation</b> benign pairs. The same threshold is used on every test set, so the false-alarm "
    f"rate on a test set can differ from 1%. The IS-MLPH hash threshold is {limits['hash_score']:.4f}.",
    "<b>TPR (detection rate):</b> share of semantic edits caught. Higher is better.",
    "<b>FPR (false-alarm rate):</b> share of harmless or normal images wrongly flagged. Lower is better.",
    "<b>AUC:</b> how well the scores separate the two groups over all possible thresholds. 0.5 is chance "
    "and 1.0 is perfect.",
    "<b>95% intervals:</b> 1,000 bootstrap samples of whole source photos, because images of one photo "
    "are related. Separate intervals are not a direct test of the difference between two methods.",
    "<b>Hardest of N:</b> for each photo, an attacker picks the real edit with the lowest score. "
    "Evasion is the share of photos where that edit is missed. Lower is better.",
    "<b>IoU and F1:</b> overlap between the predicted and true edited cells. Higher is better. Edits that "
    "never cover at least half of a cell cannot be scored this way and are left out.")

# ---------- 8 ----------
h1("8. Results of the main model")
p("The results below come from the finished tests. Unless stated, TPR and FPR use the fixed thresholds, "
  "only semantic edits count as edits, and the negatives are the 7 normal variants.")
h2("8.1 SAGI-D test")
first = det.loc[(sag, B, ours)]
p(f"{int(first['edits'])} semantic edits and {int(first['n_negatives']):,} normal variants. The test set has "
  f"{int(first['photos'])} photos. The values in brackets are 95% intervals.")
order = list(SHORT)
table([["Method", "TPR", "FPR", "AUC"]]
      + [[SHORT[m], *(ci(det.loc[(sag, B, m)], c) for c in ("tpr", "fpr", "auc"))] for m in order],
      [1.6, 2, 2, 2], bold_first_col=True)
sub = det.loc[(sag, B)].reset_index()
picture(fg.rates_with_intervals(sub, "tpr", "tpr_low", "tpr_high",
                                "Semantic edits caught, SAGI-D test (95% interval)",
                                "TPR at the fixed validation threshold", FIGS, "detection_sagid"),
        WIDTH * 0.8, "Figure 1. Detection rates on SAGI-D test. Actual false-alarm rates differ between "
                     "methods (see the table above).")


def matrix(col, best):
    names = list(SETS)
    out = [["Method", *SETS.values()]]
    top = {s: best(d(s, m, col) for m in order if m != "sharpness") for s in names}
    for m in order:
        out.append([SHORT[m], *(f"<b>{f3(d(s, m, col))}</b>" if col != "fpr" and d(s, m, col) == top[s]
                                else f3(d(s, m, col)) for s in names)])
    return out


h2("8.2 All five test sets")
table([["Test set", "Semantic edits", "Normal variants", "Photos in the set"]]
      + [[SETS[s], f"{int(d(s, ours, 'edits')):,}", f"{int(d(s, ours, 'n_negatives')):,}",
          f"{int(d(s, ours, 'photos')):,}"] for s in SETS], [2, 1.2, 1.2, 1.2], bold_first_col=True)
for col, text, best in (("tpr", "Detection rate (TPR, higher is better)", max),
                        ("fpr", "False-alarm rate on normal variants (FPR, lower is better)", min),
                        ("auc", "AUC (higher is better)", max)):
    story.append(Paragraph(f"<b>{text}</b>", S["p"]))
    table(matrix(col, best), [1.7, 1.1, 1.1, 1.1, 1.1, 1.1], bold_first_col=True)
caption("Bold numbers are the highest in their column. This is not a significance test. The FPRs are not "
        "equal, so compare TPR together with FPR. Intervals for all five sets are in the appendix.")
h2("8.3 Harmless copies (SAGI-D test only)")
p(f"This compares the same semantic edits with {int(d(sag, ours, 'n_negatives', 'harmless_regen'))} harmless "
  "copies. It tests whether a hash reacts to the content change rather than only to AI processing.")
hr = "harmless_regen"
table([["Method", "TPR on edits", "FPR on harmless copies", "AUC against harmless copies"]]
      + [[SHORT[m], f3(d(sag, m, "tpr", hr)), ci(det.loc[(sag, hr, m)], "fpr"), ci(det.loc[(sag, hr, m)], "auc")]
         for m in order], [1.6, 1.1, 2, 2], bold_first_col=True)
better = [m for m in order if m not in (ours, "head_score", "sharpness")
          and d(sag, m, "auc", hr) > d(sag, ours, "auc", hr)]
p(f"<b>What this shows.</b> IS-MLPH flags far fewer harmless copies than MADPHash-lite "
  f"({pct(d(sag, ours, 'fpr', hr))} against {pct(d(sag, mad, 'fpr', hr))}), but each method has its own "
  f"threshold. The threshold does not affect AUC. The AUC values above IS-MLPH's "
  f"{f3(d(sag, ours, 'auc', hr))} are: "
  + ", ".join(f"{SHORT[m]} {f3(d(sag, m, 'auc', hr))}" for m in better)
  + ". IS-MLPH is therefore <b>not</b> the best method on this measure. At the fixed thresholds, the "
    "classical hashes in this list flag no harmless copies but also catch fewer edits.")
h2("8.4 Results when ambiguous edits are included")
kinds = list(every.index.get_level_values("edits_used").unique())
full = next(k for k in kinds if k.startswith("all"))
table([["Test set", "All real edits", "IS-MLPH hash TPR", "MADPHash-lite* TPR", "DINOv2 CLS signs TPR"]]
      + [[SETS[s], f"{int(every.loc[(s, full, ours), 'edits']):,}", ci(every.loc[(s, full, ours)], "tpr"),
          ci(every.loc[(s, full, mad)], "tpr"), ci(every.loc[(s, full, "dino_cls_sign")], "tpr")] for s in SETS],
      [1.5, 0.9, 1.9, 1.9, 1.9], bold_first_col=True)
p("These results include both semantic and ambiguous edits, with the same thresholds. They matter because "
  "the main tables leave out ambiguous edits, which can make the test easier. This matters most for TGIF2: "
  f"{pct(count('tgif2', 'external_test', 'ambiguous') / 2803)} of its edits are ambiguous, and IS-MLPH's TPR "
  f"falls from {pct(d('tgif2_external_test', ours, 'tpr'))} to "
  f"{pct(every.loc[('tgif2_external_test', full, ours), 'tpr'])}.")
h2("8.5 Effect of the size of the edited area (IS-MLPH hash)")
mine = area[area["method"] == ours]
bins = list(dict.fromkeys(mine["area"]))


def area_cell(s, a):
    r = mine[(mine["set"] == s) & (mine["area"] == a)].iloc[0]
    return f"{f3(r['tpr'])} ({int(r['edits'])})" if r["edits"] else "none"


table([["Edited area", *SETS.values()]] + [[a, *(area_cell(s, a) for s in SETS)] for a in bins],
      [1.1, 1.1, 1.1, 1.1, 1.1, 1.1], bold_first_col=True)
big = mine[(mine["set"] == sag) & (mine["area"] == bins[-1])].iloc[0]
p(f"Each cell shows the TPR and, in brackets, the number of edits. Small edits are much harder to catch, and some "
  f"groups are too small for firm conclusions. {int(big['edits'])} of the "
  f"{int(mine[mine['set'] == sag]['edits'].sum())} SAGI-D test edits cover over 15% of the image, which "
  "may help explain the better SAGI-D result. It is not the full reason: in the groups from 3% to 15%, "
  "the TPR is also lower on every external set than on SAGI-D.")
h2("8.6 Hardest of N")
rows = [["Set and method", "Photos with a semantic edit", "Average N (max)", "Evasion, all edits",
         "Evasion, hardest edit", "Hardest edit, photos with N ≥ 2"]]
for s in (sag, "tgif2_external_test"):
    for m in (ours, mad, "dino_cls_sign", "photodna_approx", "pdq"):
        r = attack.loc[(s, m)]
        rows.append([f"{SETS[s]}: {SHORT[m]}", int(r["refs"]), f"{r['mean_n']:.2f} ({int(r['max_n'])})",
                     pct(r["evasion_all_edits"]), pct(r["evasion_hardest"]),
                     f"{pct(r['evasion_hardest_n_2_or_more'])} ({int(r['refs_n_2_or_more'])} photos)"])
table(rows, [2.5, 1.1, 1, 1.1, 1.1, 1.6], bold_first_col=True)
p("Lower is better. MADPHash-lite has lower evasion than IS-MLPH on both sets. On TGIF2, "
  "every method is evaded often when the attacker picks the hardest edit. MagicBrush and OpenSDI have one "
  "edit per reference, so there is nothing to choose. The base paper aimed for 16 variants per image, so "
  "this test is smaller.")
h2("8.7 Finding the edited area and naming the change")
table([["Test set", "Edits scored", "Edits too small to score", "IoU", "F1", "Non-edits with any cell marked"]]
      + [[SETS[s], extra[s]["localization_0.5"]["n"], extra[s]["edits_without_a_half_covered_cell"],
          f3(extra[s]["localization_0.5"]["iou"]), f3(extra[s]["localization_0.5"]["f1"]),
          f"{100 * extra[s]['benign_or_harmless_with_any_cell_flagged']:.2f}%"] for s in SETS],
      [1.6, 0.9, 1.3, 0.8, 0.8, 1.4], bold_first_col=True)
p("The model rarely marks an area when there is no semantic edit, but it often misses edited areas outside "
  "SAGI-D. Some SAGI-D images were fully regenerated and can also change outside the mask, so "
  "their mask shows the planned edit and not every changed pixel.")
picture(fg.confusion_chart(conf, ["benign", "harmless", "semantic"], "Predicted class, SAGI-D test", FIGS,
                           "confusion_sagid"),
        WIDTH * 0.5, f"Figure 2. Macro-F1 is {f3(extra[sag]['macro_f1_over_present_classes'])}. The head "
                     f"names {conf[2, 2]} of {conf[2].sum()} semantic edits correctly, but only {conf[1, 1]} of "
                     f"{conf[1].sum()} harmless copies. It calls {conf[0, 1]} of {conf[0].sum():,} normal "
                     "variants harmless, so harmless and normal images are often confused. "
                     "This uses the class with the highest probability, not the fixed threshold.")
h2("8.8 Robustness to normal changes")
rows = [["Change", *(SHORT[m] for m in (ours, "photodna_approx", "pdq", "dino_cls_sign", "blockhash"))]]
for op, level, name in (("jpeg", 50, "JPEG quality 50"), ("webp", 50, "WebP quality 50"),
                        ("noise", 8, "Noise, sigma 8"), ("crop", 10, "Crop 10"), ("crop", 25, "Crop 25"),
                        ("crop", 50, "Crop 50"), ("resize", 0.5, "Resize to 50% and back"),
                        ("resize", 0.25, "Resize to 25% and back"), ("blur", 1, "Blur, radius 1"),
                        ("blur", 2, "Blur, radius 2")):
    rows.append([name, *(pct(rob(op, level, m)) for m in (ours, "photodna_approx", "pdq", "dino_cls_sign",
                                                          "blockhash"))])
table(rows, [1.9, 1.1, 1.2, 1, 1.3, 1], bold_first_col=True)
picture(fg.robustness_panels(robust, "False alarms after normal changes, 200 SAGI-D test photos", FIGS,
                             "robustness"), WIDTH,
        "Figure 3. False alarms for every change and level tested. Lower is better. MADPHash-lite was not "
        "included in this test.")
p("Each value is the false-alarm rate on 200 SAGI-D test photos. <b>“Crop 50” does not remove half the image.</b> "
  "It removes 50 rows and 50 columns from the top-left at a 1024-pixel scale. That is about 5% of "
  "the long side (25 pixels on a 512-pixel image).")
p(f"IS-MLPH has few false alarms after JPEG, WebP, noise and small crops. At crop 50 its rate is "
  f"{pct(rob('crop', 50, ours))}, against {pct(rob('crop', 50, 'photodna_approx'))} for the PhotoDNA "
  f"approximation and {pct(rob('crop', 50, 'pdq'))} for PDQ. DINOv2 CLS signs are similar to IS-MLPH, at "
  f"{pct(rob('crop', 50, 'dino_cls_sign'))}. Strong shrinking ({pct(rob('resize', 0.25, ours))}) and strong "
  f"blur ({pct(rob('blur', 2, ours))}) are weak points. All five classical hashes "
  "have no false alarms in those two tests.")
h2("8.9 Unrelated images and the white-box attack")
zero = [SHORT[m] for m in order if m in distract.index and distract.loc[m, "rate"] == 0]
p(f"<b>Unrelated images.</b> Each of {int(distract.loc[ours, 'pairs']):,} DISC21 images was compared with "
  f"one random photo from the {int(distract.loc[ours, 'photos'])} SAGI-D test photos. A false match is an unrelated image that is "
  f"accepted as a copy. The IS-MLPH hash's false-match rate was {pct(distract.loc[ours, 'rate'])}. Methods with "
  f"no false matches: {', '.join(zero)}. MADPHash-lite was not included. A result of 0% in this sample "
  "does not mean that false matches are impossible, and it does not set IS-MLPH apart from these "
  "methods. <b>Do not publish or submit this result until the DISC21 licence is confirmed.</b>")
p(f"<b>White-box attack.</b> The attacker has the model and makes small pixel changes of up to "
  f"{cfg['whitebox']['eps']}/255 in {cfg['whitebox']['steps']} PGD steps, so that an edit looks unedited to "
  f"the hash. The attack uses {int(wb_h['edits'])} SAGI-D test edits, each from a different photo.")
table([["Method attacked", "Caught before", "Of these, missed after", "New evasion rate", "All missed after the attack"]]
      + [[n, f"{int(r['caught_before'])} of {int(r['edits'])}", int(r["newly_evades"]),
          pct(r["new_evasion_rate"]), f"{int(r['missed_after'])} of {int(r['edits'])}"]
         for n, r in (("IS-MLPH hash", wb_h), ("DINOv2 CLS signs", wb_d))],
      [1.7, 1.1, 1.3, 1.2, 1.4], bold_first_col=True)
p("Both methods fail against this attack, so <b>we cannot claim resistance to white-box attacks</b>. "
  "The sample is small, and images were attacked at 224×224 pixels. Attacking the diffusion model "
  "itself (Variant B) was not feasible on this CPU and is future work.")

h2("8.10 Other checks")
p("<b>Base-paper style test.</b> This uses 200 SAGI-D <b>training</b> photos with 463 edits, from data "
  "downloaded before the final set was complete. It is not a repeat of the mid-sem test. "
  "For each photo, the closest AI edit is compared with normal changes.")
table(md_tables("Classical hashes: closest AI edit against benign changes")[0], [2, 1, 1, 1, 1.1, 1.1, 1.1],
      bold_first_col=True)
p("The last four columns are shares of the 200 photos. The sixth column shows how often the closest "
  "edit's distance is no larger than the crop 10 distance. Distances cannot be compared between methods. "
  "For some photos and methods, an edit has a smaller distance than a small crop. This agrees with the "
  "base paper's concern but <b>does not confirm the mid-sem figure</b>.")
shortcut = md_tables("Control: can size or sharpness alone separate edits")
p("<b>Can image size or sharpness give the answer away?</b> Separate classifiers used only size or only "
  "sharpness, on 9,608 pairs of edits and normal variants. They are controls and are not part of IS-MLPH. "
  "An AUC near 0.5 means no useful clue, and a higher AUC means a stronger one.")
for label, tab in zip(("Size only (AUC)", "Sharpness only (AUC)"), shortcut):
    story.append(Paragraph(f"<b>{label}</b>", S["p"]))
    table(tab, [2, 1.5, 1.5, 1.5], bold_first_col=True)
p("IS-MLPH never receives the original image size, because every image becomes 224×224. Sharpness can still "
  "be visible to it, so <b>this risk is reduced, not removed</b>. TGIF2's size AUC of 1.000 against "
  "size_match comes from how that variant is made. "
  f"In the main test, sharpness alone catches {pct(d(sag, 'sharpness', 'tpr'))} of the SAGI-D edits, "
  f"against {pct(d(sag, ours, 'tpr'))} for IS-MLPH. This test uses a fixed threshold and a simpler "
  "sharpness score. In the paired AUC test, IS-MLPH is clearly better than sharpness in "
  f"{sum(r[4] == 'clearly better' for r in sharp)} of {len(sharp)} comparisons. This rules out sharpness alone, "
  "but not every possible shortcut.")

h2("8.11 Paired comparison with every baseline")
p("This is the most direct AUC comparison in this project, because both methods are tested on the same images. "
  "Each cell shows the <b>IS-MLPH hash's AUC minus the baseline's AUC</b>, with the 95% interval from 1,000 "
  "resamples of photos. <b>Better</b> means that the whole interval is above 0, and <b>worse</b> "
  "that it is below 0. Otherwise it says <b>unclear</b>.")
cols = [("sagi_d_test", "benign", "SAGI-D"), ("sagi_d_test", "harmless_regen", "SAGI-D harmless copies"),
        ("magicbrush_turn1", "benign", "MagicBrush turn 1"), ("magicbrush_later", "benign", "MagicBrush later"),
        ("opensdi_external_test", "benign", "OpenSDI"), ("tgif2_external_test", "benign", "TGIF2")]
cells = {(r[0], r[1], r[2]): f"<b>{r[4].replace('clearly ', '').replace('no clear difference', 'unclear')}</b>"
                             f"<br/>{r[3]}" for r in paired}
rows = [["Baseline", *(c[2] for c in cols)]]
for m in ("madphash_lite", "photodna_approx", "pdq", "iscc", "rhash", "blockhash", "dino_cls_sign",
          "dino_patch_sign", "sharpness"):
    rows.append([SHORT[m], *(cells[(s, neg, NAMES[m])] for s, neg, _ in cols)])
table(rows, [1.15, 1, 1, 1, 1, 1, 1], bold_first_col=True)
p(f"Of {len(paired)} comparisons, IS-MLPH is clearly better in <b>{verdicts.get('clearly better', 0)}</b>, "
  f"clearly worse in <b>{verdicts.get('clearly worse', 0)}</b> and not clearly different in "
  f"<b>{verdicts.get('no clear difference', 0)}</b>. The comparisons are not independent, and the "
  "intervals are not corrected for the number of comparisons. The table includes every baseline tested, "
  "but it was added after the main results had been seen.")
bullets("<b>MADPHash-lite</b> is clearly better than IS-MLPH on all five sets with normal variants. Against "
        "harmless copies there is no clear difference.",
        "<b>The PhotoDNA approximation</b> is clearly better on later-turn MagicBrush, OpenSDI, TGIF2 and "
        "harmless copies. There is no clear difference on SAGI-D or MagicBrush turn 1 with normal variants.",
        "<b>ISCC and PDQ</b> are clearly better on later-turn MagicBrush and against harmless copies.",
        "<b>DINOv2 CLS signs:</b> IS-MLPH is clearly better with normal variants on every set except OpenSDI. "
        "There is no clear difference on OpenSDI or against harmless copies.")

h2("8.12 New edits made with Stable Diffusion (Phase 8)")
p(f"For up to {cfg['diffusion']['photos']} SAGI-D test photos, Stable Diffusion inpainting uses a real edit's mask "
  f"and prompt to make {cfg['diffusion']['seeds']} versions of each. Images are made at "
  f"{cfg['diffusion']['size']}×{cfg['diffusion']['size']} in {cfg['diffusion']['steps']} steps, and only the "
  "masked area is put back (with a soft edge). The model's safety checker stays on. The attacker picks the "
  "version with the lowest score, separately for each method. This is weaker than changing the "
  "generation to fool the hash.")
if new_edits:
    tab8, c8 = new_edits
    p(f"{c8['images_planned']} images of {c8['photos_planned']} photos were planned, and {c8['made']} were kept. "
      f"The safety checker blocked {c8['blocked']}. Of the kept images, {c8['black_fill']} were black, and "
      f"{c8['below_tau']} others had a CLIP score below τ. These do not count as semantic edits. "
      f"<b>That leaves {c8['semantic_edits']} semantic edits from {c8['photos_with_semantic_edits']} photos.</b>")
    table([["Method", "Photos", "Average N (max)", "Evasion, all edits", "Evasion, hardest edit [95% interval]"]]
          + [[SHORT[m], int(tab8.loc[m, "refs"]), f"{tab8.loc[m, 'mean_n']:.2f} ({int(tab8.loc[m, 'max_n'])})",
              pct(tab8.loc[m, "evasion_all_edits"]),
              f"{pct(tab8.loc[m, 'evasion_hardest'])} [{pct(tab8.loc[m, 'evasion_hardest_low'])}, "
              f"{pct(tab8.loc[m, 'evasion_hardest_high'])}]"] for m in order if m in tab8.index],
          [1.6, 0.8, 1.3, 1.3, 2.4], bold_first_col=True)
    k8 = c8["photos_with_semantic_edits"]
    miss8 = {m: round(tab8.loc[m, "evasion_hardest"] * k8) for m in tab8.index}
    p(f"Lower is better. <b>With the hardest edit of each photo, the IS-MLPH hash misses {miss8[ours]} of the {k8} "
      f"photos and the head misses {miss8['head_score']}.</b> DINOv2 CLS signs miss {miss8['dino_cls_sign']}, and the "
      f"PhotoDNA approximation misses {miss8['photodna_approx']}. The hash therefore has <b>no advantage over "
      "DINOv2 CLS signs</b> on the hardest edits. Its interval also overlaps the PhotoDNA approximation's. "
      "No paired tests were run here.")
    bullets(
        "<b>Not new photos:</b> these photos were already used in the main test. The sample is also small, so "
        "the intervals are wide.",
        "<b>Mostly large edits:</b> the test reuses real SAGI-D masks and prompts. The median mask covers 35.4% of "
        "the photo, and 50 of the 60 masks cover more than 15%. Small edits are hardly tested.",
        "<b>No false-alarm test:</b> there are no new unedited or harmless images here. The methods have "
        "different false-alarm rates, so these evasion rates alone do not rank them.",
        "<b>Possible texture clue:</b> images are made at a low resolution and resized. Sharpness alone misses "
        "almost all the edits, but other texture clues are not ruled out.",
        "<b>Left out:</b> edits below τ, which can make the test easier, and MADPHash-lite, which was not scored.",
        "<b>Not proof of security:</b> one model was used, and the attacker does not steer it. The white-box "
        "attack in section 8 still succeeds. Do not compare these rates directly with section 8.6.")
    p(f"<b>Time:</b> the images took {speed8} seconds each on average, about "
      f"{float(speed8) * c8['images_planned'] / 3600:.1f} hours in total.")
else:
    p(f"<b>Status:</b> {phase8}. There are no results in this PDF yet.")

# ---------- 9 ----------
h1("9. Ablations and hash sizes")
p("An ablation changes one part of the model to see whether that part helps. The table covers "
  "SAGI-D test and normal variants. Every row uses its own validation thresholds.")
rows, result = [["Model", "Bits", "Hash TPR [95% interval]", "Hash FPR", "Hash AUC", "Head TPR", "Head AUC"]], {}
for r in ABLATIONS:
    if r not in ready:
        continue
    t_run = pd.read_csv(ROOT / "outputs" / "eval" / r / "detection.csv")
    t_run = t_run[(t_run["set"] == sag) & (t_run["view"] == B)].set_index("method")
    hs, hd = t_run.loc["hash_score"], t_run.loc["head_score"]
    result[r] = hs
    rows.append([ABLATIONS[r], int(hs["bits"]), ci(hs, "tpr"), f3(hs["fpr"]), f3(hs["auc"]), f3(hd["tpr"]),
                 f3(hd["auc"])])
table(rows, [2.5, 0.6, 2, 0.8, 0.8, 0.8, 0.8], bold_first_col=True)
if waiting:
    p("<b>Not finished when this PDF was made:</b> " + ", ".join(ABLATIONS[r] for r in waiting) + ".")
if all(r in ready for r in ("bits_256", "bits_384", "bits_1280")):
    frames = []
    for r in ("bits_256", "bits_384", "main", "bits_1280"):
        x = pd.read_csv(ROOT / "outputs" / "eval" / r / "detection.csv")
        frames.append(x[(x["set"] == sag) & (x["view"] == B) & x["method"].isin(["hash_score", "head_score"])])
    picture(fg.bits_chart(pd.concat(frames), "Hash size, SAGI-D test (95% interval)", FIGS, "bits"),
            WIDTH * 0.62, "Figure 4. Detection rate by hash size. The hash TPR rises with size, but the "
                          "decision head's TPR does not rise steadily.")
apart = [ABLATIONS[r] for r in result if r not in ("main", "median_rule")
         and (result[r]["tpr_high"] < result["main"]["tpr_low"] or result[r]["tpr_low"] > result["main"]["tpr_high"])]
parts = [r for r in result if r.startswith("ablate_") and r != "ablate_cell16"]
low = min(parts, key=lambda r: result[r]["tpr"])
p(f"<b>How to read this.</b> The lowest hash TPR among the finished 640-bit ablations is for "
  f"“{ABLATIONS[low]}”: {f3(result[low]['tpr'])}, against {f3(result['main']['tpr'])} for the main model. "
  + ("The interval does not overlap the main model's for: " + ", ".join(apart) + ". " if apart else
     "Every finished model's hash TPR interval overlaps the main model's. ")
  + "This is not a direct test of the differences. Each model was trained once with one seed, so "
  "<b>small differences are not evidence that a part helps or does not help</b>. The best model on the "
  "test data is not chosen as a new main model, because that would be tuning on the test set. The "
  "median-rule model has different labels, so its row must not be compared with the others.")

# ---------- 10 ----------
h1("10. Overall comparison")
table([
    ["Question", "What the results show"],
    ["IS-MLPH or classical hashes?",
     f"At the fixed thresholds, IS-MLPH has a higher TPR on SAGI-D ({f3(d(sag, ours, 'tpr'))}, against "
     f"{f3(max(d(sag, m, 'tpr') for m in ('blockhash', 'rhash', 'iscc', 'photodna_approx', 'pdq')))} for "
     "the best classical hash). Its actual FPR also differs. The PhotoDNA approximation has a higher TPR on "
     "later-turn MagicBrush. The approximation's AUC is also clearly better there, on OpenSDI, on TGIF2 and against harmless "
     "copies. ISCC and PDQ are also clearly better on later-turn MagicBrush and against harmless copies. "
     "IS-MLPH is not better on every measure."],
    ["IS-MLPH or untrained DINOv2 CLS signs?",
     f"On SAGI-D, IS-MLPH has a higher TPR ({f3(d(sag, ours, 'tpr'))} against "
     f"{f3(d(sag, 'dino_cls_sign', 'tpr'))}). On the external sets the gap is smaller. DINOv2 CLS signs have "
     "a higher TPR on OpenSDI and almost the same TPR on TGIF2, so training helps less outside SAGI-D."],
    ["IS-MLPH or MADPHash-lite?",
     "With normal variants, MADPHash-lite has a higher TPR and a clearly better AUC on all five sets. It also has "
     "lower hardest-edit evasion on SAGI-D and TGIF2. IS-MLPH uses 640 bits instead of 2,048 and flags fewer "
     "SAGI-D harmless copies at the fixed thresholds. There is no clear AUC difference on those copies. "
     "MADPHash-lite was not in the robustness, unrelated-image, white-box and Phase 8 tests. Its settings were not "
     "tuned, and these results do not apply to the original MADPHash."],
    ["Does it work on other datasets?",
     "Only partly. Detection and localization are much weaker. OpenSDI and TGIF2 contain only FLUX edits "
     "here, so we cannot make claims about image generators in general."],
    ["Does it find the edited area?", "Partly on SAGI-D and poorly on the other sets."],
    ["Can it identify harmless AI changes?",
     "It usually avoids flagging harmless copies as semantic edits. Its three-class output often confuses "
     "harmless copies with normal variants."],
    ["Is it secure against attackers?", "No. It fails against the white-box attack."],
], [1.7, 5.3], bold_first_col=True)
h2("What you can and cannot claim")
bullets(
    "<b>You can say:</b> on this SAGI-D test set, at the fixed thresholds, the 640-bit hash had a higher "
    "detection rate than the classical and untrained DINOv2 hashes tested, with less than 1% false "
    "alarms on normal variants.",
    "<b>You can say:</b> the project tests on other datasets and reports where the method is weak, instead "
    "of showing only its best results.",
    "<b>Do not say:</b> it is state of the art, beats MADPHash, works with every image generator, reliably "
    "finds edited areas, is secure against attacks, or confirms the mid-sem result.")

# ---------- 11 ----------
h1("11. Changes from the original plan")
table([
    ["Plan", "What was done", "Why"],
    ["Mid-sem images", "A base-paper style test on 200 SAGI-D photos", "The 43 + 172 images were not found"],
    ["Median CLIP score separates harmless and semantic edits", "VAE copies are harmless. Edits below τ "
     "are ambiguous", "Examples below the median included real content changes"],
    ["MobileSAM on reference images", "Patch groups for every image (the plan's fallback)",
     "References and queries must be processed in the same way"],
    ["Six normal variants", "Seven, with size_match added", "Image size could give away the answer"],
    ["No direct loss for different photos", "Extra different-photo loss, with its own ablation",
     "No other loss directly keeps different photos apart"],
    ["SAGI-D: 3,600 train, 600 validation, 800 test edits", "Limited to 2,900, 500 and 700",
     "The larger download was estimated at 17.2 GB"],
    ["About 3,000 OpenSDI images", "423 pairs", "Only 427 IDs were in both the real and fake "
     "groups, and 423 could be checked"],
    ["Review stops during the work", "Work continued without stopping", "You asked for this. It is recorded in DECISIONS.md"],
    ["NeuralHash comparison", "Not run", "No legitimate model files were provided"],
], [2.2, 2.4, 2.6])
box("<b>Rule after seeing the test results.</b> The main model's test results were first read on 1 December "
    "2026 at about 14:53. The model, training settings, label rule and thresholds were not changed because "
    "of them. The remaining runs were already planned. The comparison with every baseline was added to the "
    "final summary later, and it is labelled that way. Any later change to the method must be called "
    "<b>post-hoc</b>. A new claim needs test photos that have not been evaluated before, and the original "
    "results must stay in the report.", NOTE)

# ---------- 12 ----------
h1("12. Limitations")
bullets(
    "<b>Data:</b> the datasets are limited subsets, and your own images are missing.",
    "<b>Labels:</b> CLIP scores are not human labels, and no person has checked the labels yet. "
    "Leaving out ambiguous edits can make the main results look better than real use.",
    "<b>Harmless class:</b> VAE copies are only one narrow kind of AI regeneration. Some small faces and "
    "text can change.",
    "<b>Possible clues:</b> size and sharpness differences are reduced but not removed. MagicBrush turn 1 "
    "may also have a watermark clue.",
    "<b>Small edits:</b> detection is weak for small edits. An 8×8 grid is also too coarse to locate them well.",
    "<b>One seed:</b> each model was trained once. The intervals cover differences between test photos, "
    "not differences between training runs.",
    "<b>Baselines:</b> MADPHash-lite, the PhotoDNA approximation and ISCC are not the official versions, "
    "and NeuralHash is missing.",
    "<b>Attacks:</b> the main hardest-of-N test uses only existing edits (at most 4 in SAGI-D and 9 in "
    "TGIF2). Phase 8 is small, reuses real masks and prompts, and does not steer the generation. Only one "
    "kind of white-box attack was tested.",
    "<b>Licences:</b> the DISC21 licence is not verified. Check the licences of the VAE and the Stable "
    "Diffusion inpainting model before sharing images made with them.")

# ---------- 13 ----------
h1("13. What is left, and how long it may take")
p(f"Training and testing one extra model took <b>{per_run:.1f} minutes on average</b> (from "
  f"{min(pair_minutes):.1f} to {max(pair_minutes):.1f} minutes, {len(pair_minutes)} finished models). "
  "Except for this measured average, <b>the times below are estimates, not measurements</b>.")
rows = [["Work left", "Estimated time", "Who"]]
wait_low, wait_high = 0.0, 0.0
if waiting:
    wait_high = len(waiting) * per_run
    rows.append([f"Finish {len(waiting)} models: {', '.join(waiting)}",
                 f"Up to about {wait_high:.0f} min. Less if one is already running", "Computer"])
if not finished:
    rows.append(["Make the final figures and summary (1,000 resamples)", "10 to 20 min", "Computer"])
if not finished:
    rows.append(["Run all tests, check every figure and table, and update the documents", "30 to 45 min", "Claude"])
images8 = timing["photos_that_fit"] * timing["seeds"] if timing else 0
hours8 = images8 * timing["seconds_per_image"] / 3600 if timing else 0.0
if not new_edits:
    rows.append(["<b>Optional Phase 8:</b> " + (f"create {images8} images and score them" if timing else
                                                "download the model, time one image, then create and score the images"),
                 f"About {hours8:.1f} hours in total if each image takes as long as the timed one "
                 f"({timing['seconds_per_image']:.1f} s), plus about 10 to 20 min for scoring. Less if some "
                 "images are already done" if timing else "Up to 6 hours, plus download and scoring", "Computer"])
    rows.append(["Add the Phase 8 results to the documents and this PDF, and check them", "15 to 30 min", "Claude"])
rows += [
    ["Check the 72 labelled examples", "1 to 2 hours", "You and your supervisor"],
    ["Check the DISC21 licence. If it cannot be confirmed, delete the images and results",
     "Depends on the reply. Deleting them takes about 15 min", "You and your supervisor"],
    ["Find the 43 + 172 own images, add the code to use them and repeat the test",
     "2 to 4 hours after the images are found", "You, then Claude"],
    ["Turn Windows updates back on if you paused them", "5 min, after all the work is finished", "You"],
]
table(rows, [4, 2.6, 1.3])
if finished:
    total = "none. All required steps have been run"
else:
    low_min, high_min = 10 + 30 + 5, wait_high + 20 + 45 + 10
    if waiting:
        low_min += max(0, len(waiting) - 1) * per_run
    total = f"about {low_min / 60:.1f} to {high_min / 60:.1f} hours"
box(f"<b>Estimated time left for the required project work:</b> {total}. This does not "
    "include your own checks"
    + (". The optional Phase 8 has also finished." if new_edits else
       f" or Phase 8. <b>Phase 8 is optional</b>: creating its images should take about {hours8:.1f} hours in "
       "total, plus scoring and the final update. The estimates assume no failures and that the "
       "computer stays on." if timing else
       " or Phase 8, which is optional. The estimates assume no failures and that the computer stays on."))
h2("Possible future work (not started)")
bullets("Train with several seeds to check whether the ablation differences are reliable.",
        "Add more small edits and more kinds of image generators to the training data.",
        "Use a higher input size or a finer grid for small edits. A GPU may be needed.",
        "Use more kinds of harmless regeneration, and labels checked by people.",
        "Train against attacks and test stronger attacks, including Variant B.",
        "Tune on validation data and make new claims only on new, unused test photos.")

# ---------- 14 ----------
h1("14. Time taken and how to run the project")
h2("Measured time")
names = [("Stage 1: build the final pair list", mins1, "final_manifest"),
         ("Stage 1: DINOv2 features (20,330 new images)", mins1, "final_features"),
         ("Stage 1: CLIP scores (8,962 new edits and harmless copies)", mins1, "final_clip"),
         ("Stage 1: labels", mins1, "final_labels"),
         ("Stage 1: size and sharpness check", mins1, "final_shortcuts"),
         ("Stage 1: baseline scores (24,315 pairs)", mins1, "final_baselines"),
         ("Stage 2: train the main model (includes loading)", mins2, "train_main"),
         ("Stage 2: train MADPHash-lite", mins2, "madphash_train"),
         ("Stage 2: score MADPHash-lite", mins2, "madphash_score"),
         ("Stage 2: test the main model", mins2, "eval_main"),
         ("Stage 2: robustness test", mins2, "eval_robustness"),
         ("Stage 2: unrelated images", mins2, "eval_distractors"),
         ("Stage 2: white-box attack", mins2, "eval_whitebox")]
table([["Step", "Minutes"]] + [[n, f"{m[k]:.1f}"] for n, m, k in names if k in m], [5, 1])
caption("Features and CLIP scores saved by earlier runs were reused, so these times do not cover all images. "
        "Downloads and making the harmless copies are not included.")
h2("Commands (Windows PowerShell, in the project folder)")
code(r".\run.ps1 test       # run all tests",
     r".\run.ps1 stage1     # final data, features, labels and baseline scores",
     r".\run.ps1 stage2     # train, test, ablations, figures and summary")
p("<b>Do not start stage 1 or stage 2 while another project job is running.</b> The full setup and download "
  "steps are in README.md.")
table([
    ["File or folder", "What it contains"],
    ["RESULTS.md", "Measured results. Stage 2 adds the final tables at the end"],
    ["DECISIONS.md", "Choices, changes from the plan and the reasons"],
    ["README.md, TASKS.md", "How to run the project, limitations and progress"],
    ["data/DATASETS.md", "Data sources, licences, counts and limits"],
    ["configs/", "Main settings (default.yaml), with one file for each ablation and other hash size"],
    ["is_mlph/", "Code for the data, model, losses, baselines, tests and attack"],
    ["scripts/", "Code that runs each step"],
    ["outputs/eval/main/", "Saved results used in section 8"],
    ["outputs/figures/", "The 8 final figures. localization_examples.png shows a child's face, so do not "
     "put it in a report without checking with your supervisor"],
    ["outputs/diffusion/", "Phase 8 timing and results"],
    ["outputs/checks/", "Data checks and label sheets"],
    ["logs/", "Logs from each step"],
], [1.8, 5], bold_first_col=True)

# ---------- 15 ----------
h1("15. Questions you may be asked")
qa = [
    ("Why not use only a whole-image hash?",
     "A small edit changes only a small part of the image, so a whole-image code can hide it. IS-MLPH also "
     "keeps 8 bits for each of 64 cells and scores the most different cells."),
    ("Why is DINOv2 frozen?",
     "It already gives useful image features, and training it would be too slow on this CPU. With frozen "
     "features, only about 0.44 million parameters needed to be trained."),
    ("How can you train with bits?",
     "A sign function has almost no gradient. The straight-through estimator uses real bits going forward "
     "and the gradient of tanh going backward."),
    ("Why compare 3×3 neighbouring cells?",
     "A crop or resize can move content slightly. Comparing nearby cells avoids counting a small shift as "
     "an edit. It can also hide a small real change."),
    ("Does the decision head see the images?",
     "No. It sees only the distances calculated from the two stored hashes. It never sees pixels or DINOv2 features."),
    ("How did you avoid data leakage?",
     "Splits are based on source photos, and each photo has one ID across the datasets. 23 edits were removed "
     "because of overlap, and the final check passed. External sets are used only for testing. "
     "TGIF2 images also helped set the rule for failed edits, before any model was tested on them."),
    ("How did you choose the threshold?",
     "Each method's threshold allows at most 1% false alarms on SAGI-D validation benign pairs. It then "
     "stays the same for every test set."),
    ("Why are the external results lower?",
     "Those edits come from other datasets, and many are smaller. Small edits are harder to detect, "
     "but size does not explain the whole difference. The exact reasons were not tested separately."),
    ("Why does MADPHash-lite do better?",
     "We did not test why. Its backbone was also trained, and it stores 2,048 bits, so both could "
     "matter. It is our reduced version, so we cannot compare IS-MLPH with the published method."),
    ("Then what does IS-MLPH contribute?",
     "It combines a compact multi-level binary hash, three types of change and an edit map from stored "
     "hashes. The tests show both its strengths on SAGI-D and its limits elsewhere."),
    ("Could the model be using sharpness or image size?",
     "That risk is reduced but not removed. The model does not receive the original size, and the size_match "
     "variant makes size a less useful clue. Sharpness alone catches far fewer edits in the main test. "
     "IS-MLPH's AUC is also clearly better in every paired comparison with sharpness. Other shortcuts are still "
     "possible."),
    ("Why are some edits ambiguous?",
     "Their CLIP scores overlap with those of harmless copies, so CLIP cannot separate them reliably. Many are still "
     "real edits, so their results are also reported."),
    ("Is the method safe against attackers?",
     "No. In the white-box test, most edits that were caught before the attack were missed after it."),
    ("Did you reproduce the mid-sem result?",
     "No. Those images were not found. A similar test used other photos, and it does not confirm "
     "the mid-sem number."),
]
for q, a in qa:
    story.append(KeepTogether([Paragraph(f"<b>Q: {q}</b>", S["p"]), Paragraph(a, S["li"]), Spacer(1, 3)]))

# ---------- 16 ----------
h1("16. Short glossary")
table([
    ["Term", "Meaning"],
    ["Inpainting", "Using AI to replace part of an image"],
    ["Hamming distance", "Number or share of bits that differ between two codes"],
    ["Token", "A list of values that a transformer uses for an image or one of its patches"],
    ["Embedding", "A list of numbers that describes an image"],
    ["VAE round trip", "Encoding an image and decoding it again. Details can change without a planned edit"],
    ["Ablation", "A test that changes one part of the method"],
    ["Threshold", "A score above it is flagged as an edit"],
    ["Bootstrap interval", "A range found by repeatedly resampling the test photos"],
    ["PGD", "Projected gradient descent: an attack that makes small pixel changes using model gradients"],
    ["White-box", "An attacker who has full access to the model"],
    ["Post-hoc", "Decided after seeing the test results"],
], [1.6, 5], bold_first_col=True)
h1("17. Main references")
bullets("M. Steinebach and Y. Yannikos, “Robust Hashing Meets Inpainting,” ARES 2025 Workshops, LNCS 15996, "
        "pp. 255-270, Springer, 2025. <b>Base paper.</b>",
        "J. De Geest et al., “Perceptual Hashing Using Pretrained Vision Transformers,” IEEE GEM, 2024.",
        "M. Steinebach, T. Berwanger and H. Liu, “Image Hashing Robust Against Cropping and Rotation,” "
        "Journal of Cyber Security and Mobility, 12(2), 2023.",
        "M. Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” arXiv:2304.07193, 2023.",
        "The full mid-sem reference list is in mid_sem.pdf. Data sources are in data/DATASETS.md. Add the formal "
        "citations for the datasets, CLIP, PDQ and the VAE before submitting the report.")

# ---------- appendix ----------
story.append(PageBreak())
h1("Appendix: detection results with 95% intervals")
p("All methods on all five test sets, with normal variants as negatives and the fixed validation thresholds.")
for s, name in SETS.items():
    h2(f"{name}: {int(d(s, ours, 'edits'))} semantic edits and {int(d(s, ours, 'n_negatives')):,} normal variants")
    table([["Method", "TPR", "FPR", "AUC"]]
          + [[SHORT[m], *(ci(det.loc[(s, B, m)], c) for c in ("tpr", "fpr", "auc"))] for m in order],
          [1.6, 2, 2, 2], bold_first_col=True)


class Report(BaseDocTemplate):
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and flowable.style.name == "h1":
            text = flowable.getPlainText()
            key = re.sub(r"\W+", "_", text)
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, 0)
            self.notify("TOCEntry", (0, text, self.page, key))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.8 * cm, 1.05 * cm, f"IS-MLPH v2 project summary, snapshot {now:%d %b %Y %H:%M}")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.05 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = Report(str(OUT), pagesize=A4, title="IS-MLPH v2: complete project summary", author="Ananya Anindita",
             leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm)
frame = Frame(doc.leftMargin, doc.bottomMargin, WIDTH, A4[1] - doc.topMargin - doc.bottomMargin,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
doc.addPageTemplates([PageTemplate(id="page", frames=[frame], onPage=footer)])
doc.multiBuild(story)
print(f"wrote {OUT.name}, {doc.page} pages, {len(ready)} models ready, not finished: {waiting or 'none'}")
