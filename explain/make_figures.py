"""Charts and example pictures for the beginner's guide to the results (explain/RESULTS_EXPLAINED.md).

python explain/make_figures.py      # -> explain/figures/*.png

It only reads saved results: outputs/v3/final_new/*.csv, outputs/v3/final_new/scores.parquet,
outputs/v3/whitebox/final_new.csv and configs_v3/frozen.json. No model is trained, scored or changed, and no
threshold is chosen here. The example pictures (ex_*.png) show dataset photos, so they stay on this PC
(.gitignore). The examples were picked by hand so that no child is shown.
"""
from pathlib import Path
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from is_mlph.data.masks import mask_grid  # noqa: E402
from is_mlph_v3.recipes import Job, Maker, TinyRoundTrip  # noqa: E402
from is_mlph_v3.results import edited_cells, image_iou, maps  # noqa: E402

OUT = ROOT / "explain" / "figures"
NEW = ROOT / "outputs" / "v3" / "final_new"
FROZEN = json.loads((ROOT / "configs_v3" / "frozen.json").read_text(encoding="utf-8"))
CUT = FROZEN["cuts"]["all_benign"]
LARGE, SMALL = "g16_2048+v2_score_weights_s2522", "g8_640+v2_score_weights_s2522"   # first seed of each model
TAESD_REVISION = "614f76814bbe30edbe2e627ace1c2234c81a2c0e"                          # as in scripts_v3/extract.py

# validated default categorical palette (dataviz skill): slot 1 blue, 2 orange, 3 aqua; other methods grey
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#a8a8a8", "#191919", "#666666"
MODEL_COLOR = {"v3 large": BLUE, "v3 small": ORANGE, "v2": AQUA}
CLASS = {0: "benign", 1: "harmless AI copy", 2: "semantic edit"}

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / name, dpi=170)
    plt.close(fig)
    print("written", name)


def all_sets(name, **query):
    t = pd.read_csv(NEW / f"{name}.csv")
    t = t[(t["data"] == "all_sets") & (t["edits_counted"] == "labelled")]
    for k, v in query.items():
        t = t[t[k] == v]
    return t


# ----------------------------------------------------------------------------------------------- charts
METHODS = [("v3_large_head", "v3 large (2,048 bits)", BLUE), ("v3_small_head", "v3 small (640 bits)", ORANGE),
           ("v2_head", "v2 head (640 bits)", AQUA), ("v2_hash", "v2 hash only", AQUA),
           ("v3_small_hash", "v3 small hash only", ORANGE), ("dino_cls_sign", "DINOv2 CLS signs", GREY),
           ("photodna_approx", "PhotoDNA (approximation)", GREY), ("madphash_lite", "MADPHash-lite (ours, reduced)", GREY),
           ("iscc", "ISCC", GREY), ("blockhash", "Blockhash", GREY), ("rhash", "rHash", GREY), ("pdq", "PDQ", GREY),
           ("sharpness", "sharpness only (shortcut check)", GREY)]


def bars_methods(metric, title, xlabel, name, line=None, xmax=None):
    t = all_sets("detection", point="all_benign", negatives="benign").set_index("method")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ys = np.arange(len(METHODS))[::-1]
    for y, (m, label, color) in zip(ys, METHODS):
        v, lo, hi = t.loc[m, metric], t.loc[m, f"{metric}_low"], t.loc[m, f"{metric}_high"]
        hatch = "////" if "hash only" in label else None
        ax.barh(y, v, height=0.62, color="white" if hatch else color, edgecolor=color, hatch=hatch, linewidth=1.2)
        ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
        ax.text(hi + (xmax or 1) * 0.012, y, f"{v:.3f}", va="center", fontsize=8, color=INK)
    if line is not None:
        ax.axvline(line, color=INK2, linestyle="--", linewidth=0.9)
    ax.set_yticks(ys, [label for _, label, _ in METHODS])
    ax.set_xlim(0, xmax or 1.05)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="y", visible=False)
    save(fig, name)


def grouped(table, groups, group_label, rows, title, ylabel, name, ylim=1.05):
    """rows: [(label, column or callable)] for v3 large, v3 small, v2."""
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x, w = np.arange(len(groups)), 0.26
    for k, (label, get) in enumerate(rows):
        vals = [get(g) for g in groups]
        ax.bar(x + (k - 1) * w, [v[0] for v in vals], width=w - 0.03, color=MODEL_COLOR[label], label=label)
        for xi, (v, lo, hi) in zip(x + (k - 1) * w, vals):
            if lo is not None:
                ax.errorbar(xi, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
            ax.text(xi, (hi if hi is not None else v) + ylim * 0.015, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, group_label)
    ax.set_ylim(0, ylim)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=20)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, borderaxespad=0.2)
    ax.grid(axis="x", visible=False)
    save(fig, name)


def charts():
    bars_methods("tpr", "Share of real edits caught (new tests, all three sets)", "TPR (higher is better)",
                 "chart_tpr_methods.png")
    bars_methods("fpr", "Share of unedited copies wrongly flagged (same thresholds)", "FPR (lower is better)",
                 "chart_fpr_methods.png", line=0.01, xmax=0.05)

    sizes = ["small (under 3%)", "medium (3-15%)", "large (over 15%)"]
    t = all_sets("tpr_by_size", point="all_benign").set_index("size")
    grouped(t, sizes, ["small edit\n(under 3% of the image)", "medium edit\n(3-15%)", "large edit\n(over 15%)"],
            [("v3 large", lambda g: (t.loc[g, "v3_large_head"], None, None)),
             ("v3 small", lambda g: (t.loc[g, "v3_small_head"], None, None)),
             ("v2", lambda g: (t.loc[g, "v2_head"], None, None))],
            "Edits caught, by size of the edited area", "TPR", "chart_tpr_by_size.png")

    loc = all_sets("localization", grid=8)
    pick = {"v3 large": "v3_large", "v3 small": "v3_small", "v2": "v2"}

    def iou(label):
        def get(size):
            r = loc[(loc["method"] == pick[label]) & (loc["size"] == size)].iloc[0]
            return r["iou"], r["iou_low"], r["iou_high"]
        return get
    grouped(loc, ["all", *sizes], ["all edits", "small", "medium", "large"],
            [(k, iou(k)) for k in pick], "How well the edited area is found (IoU on an 8x8 grid)", "mean IoU",
            "chart_iou_by_size.png", ylim=0.9)

    d = pd.read_csv(NEW / "detection.csv")
    d = d[(d["point"] == "all_benign") & (d["negatives"] == "benign") & (d["edits_counted"] == "labelled")]
    sets = ["fragfake", "humanedit", "sagid_fresh", "all_sets"]

    def per_set(method):
        def get(s):
            r = d[(d["data"] == s) & (d["method"] == method)].iloc[0]
            return r["tpr"], r["tpr_low"], r["tpr_high"]
        return get
    grouped(d, sets, ["FragFake", "HumanEdit", "SAGI-D (unused photos)", "all three"],
            [("v3 large", per_set("v3_large_head")), ("v3 small", per_set("v3_small_head")),
             ("v2", per_set("v2_head"))], "Edits caught in each test set", "TPR", "chart_tpr_by_set.png")

    c = all_sets("classes").set_index("method")
    grouped(c, ["correct_benign", "correct_harmless_regen", "correct_semantic_edit", "macro_f1"],
            ["unedited copies\nnamed 'benign'", "harmless AI copies\nnamed 'harmless'", "real edits\nnamed 'edit'",
             "macro-F1\n(all three)"],
            [("v3 large", lambda g: (c.loc["v3_large", g], None, None)),
             ("v3 small", lambda g: (c.loc["v3_small", g], None, None)),
             ("v2", lambda g: (c.loc["v2", g], None, None))],
            "The three-way answer: share named correctly", "share", "chart_classes.png")

    f = all_sets("fpr_by_change", point="all_benign")
    names = {"v2:jpeg90": "JPEG 90", "v2:jpeg50": "JPEG 50", "hard:jpeg40": "JPEG 40", "v2:webp75": "WebP 75",
             "v2:resize_half": "half size", "v2:size_match": "resize to edit size", "hard:resize25": "quarter size",
             "v2:crop10": "crop 10 px", "v2:crop30": "crop 30 px", "hard:crop25": "crop 25 lines",
             "hard:crop50": "crop 50 lines", "hard:blur2": "blur", "hard:noise8": "noise"}
    f = f.set_index("kind").loc[list(names)]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ys, h = np.arange(len(names))[::-1], 0.26
    for k, (label, col) in enumerate([("v3 large", "v3_large_head"), ("v3 small", "v3_small_head"), ("v2", "v2_head")]):
        ax.barh(ys + (1 - k) * h, f[col], height=h - 0.03, color=MODEL_COLOR[label], label=label)
    ax.axvline(0.01, color=INK2, linestyle="--", linewidth=0.9)
    ax.text(0.0105, ys[0] + 0.55, "1% target", fontsize=7, color=INK2)
    ax.set_yticks(ys, list(names.values()))
    ax.set_xlabel("share of unedited copies wrongly flagged as edits")
    ax.set_title("False alarms for each harmless change (1,592 copies each)", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "chart_fpr_by_change.png")

    hm = all_sets("fpr_by_harmless", point="all_benign").set_index("kind")
    kinds = {"ai:sdxl:full": "SDXL VAE copy,\nwhole image", "ai:sdxl:spliced": "SDXL VAE copy,\none area",
             "ai:taesd:full": "TAESD copy,\nwhole image", "ai:taesd:spliced": "TAESD copy,\none area"}
    grouped(hm, list(kinds), list(kinds.values()),
            [("v3 large", lambda g: (hm.loc[g, "v3_large_head"], None, None)),
             ("v3 small", lambda g: (hm.loc[g, "v3_small_head"], None, None)),
             ("v2", lambda g: (hm.loc[g, "v2_head"], None, None))],
            "Harmless AI copies wrongly flagged as edits", "share flagged (lower is better)",
            "chart_harmless.png", ylim=0.2)

    # score distributions: why one threshold separates the groups
    s = pd.read_parquet(NEW / "scores.parquet", columns=["label", f"{LARGE}__head", "v2_head"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, col, title in [(axes[0], "v2_head", "v2 head score"), (axes[1], f"{LARGE}__head", "v3 large head score")]:
        bins = np.linspace(s[col].min(), s[col].max(), 50)
        for label, color, name in [("benign", GREY, "unedited copies"), ("harmless_regen", AQUA, "harmless AI copies"),
                                   ("semantic_edit", "#ec4647", "real edits")]:
            v = s.loc[s["label"] == label, col]
            ax.hist(v, bins=bins, color=color, alpha=0.65, density=True, label=name)
        ax.axvline(CUT[col], color=INK, linestyle="--", linewidth=1)
        ax.text(CUT[col], ax.get_ylim()[1] * 0.55, " threshold", fontsize=7, color=INK)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_yticks([])
        ax.grid(False)
    axes[0].set_xlabel("v2 score (0 to 1)")
    axes[1].set_xlabel("v3 score (log-odds of 'semantic edit')")
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.16))
    save(fig, "chart_scores.png")

    wb = pd.read_csv(ROOT / "outputs" / "v3" / "whitebox" / "final_new.csv")
    wb = wb[wb["score"] == "head"]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    labels = {"v2": "v2", SMALL: "v3 small", LARGE: "v3 large"}
    x, w = np.arange(3), 0.26
    for k, (model, label) in enumerate(labels.items()):
        r = wb[wb["model"] == model].set_index("eps")
        vals = [r["caught_before"].iloc[0], r.loc[2, "caught_after"], r.loc[8, "caught_after"]]
        ax.bar(x + (k - 1) * w, vals, width=w - 0.03, color=MODEL_COLOR[label], label=label)
        for xi, v in zip(x + (k - 1) * w, vals):
            ax.text(xi, v + 0.4, str(int(v)), ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, ["before the attack", "after a 2/255 pixel change", "after an 8/255 pixel change"])
    ax.set_ylabel("edits caught (out of 30)")
    ax.set_ylim(0, 30)
    ax.set_title("White-box attack: an attacker who knows the model hides the edits", loc="left", fontsize=10,
                 color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "chart_whitebox.png")


# ----------------------------------------------------------------------------------------------- examples
EDITS = {  # image_id -> short story; all checked by eye: no children
    "humanedit/6b2xPLPN6ag~e": "ex_car_removed.png",
    "humanedit/uSPjZzYwXO4~e": "ex_apple.png",
    "humanedit/_PC1w9Wu7RY~e": "ex_boat_small.png",
    "sagid_fresh/test__openimages__inpaintanything__image__openimages_a980da083a59dba7_inpaintanything_sd2_1_None~e":
        "ex_bus_large.png",
    "humanedit/1-nx1QR5dTE~e": "ex_glasses_missed.png",
    "humanedit/_tBeFVZPlPY~e": "ex_road_missed.png",
}
VARIANTS = {"humanedit/6b2xPLPN6ag~e": "ex_car_variants.png", "humanedit/1-nx1QR5dTE~e": "ex_glasses_variants.png"}
RECIPE_NAME = {"ref": "original", "v2:jpeg50": "JPEG quality 50", "v2:resize_half": "half size", "hard:blur2": "blurred",
               "hard:crop25": "25 lines cropped", "v2:crop30": "30 px cropped", "hard:noise8": "noise added",
               "ai:taesd:full": "harmless AI copy\n(whole image)", "ai:taesd:spliced": "harmless AI copy\n(edit area only)",
               "file": "the real edit"}


def decide(row, run):
    col = "v2_head" if run == "v2" else f"{run}__head"
    cls = row["v2_class"] if run == "v2" else row[f"{run}__cls"]
    return float(row[col]), float(CUT[col]), bool(row[col] > CUT[col]), CLASS[int(cls)]


def show(ax, image, title):
    ax.imshow(image)
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def map_col(run):
    return "v2_map" if run == "v2" else f"{run}__map"


def iou_of(row, run, target8):
    """The same IoU as the evaluation (results.localization, 8x8 grid, frozen map cut-off), for one image."""
    col = map_col(run)
    pred8 = maps(pd.DataFrame({col: [row[col]]}), col, 8) >= FROZEN["map_cuts"]["8"][col]
    return float(image_iou(pred8, target8[None])[0])


def overlay(ax, image, row, run):
    """The saved edit map on a grey copy of the query. Outlined cells are above the frozen cut-off."""
    col = map_col(run)
    raw = np.frombuffer(row[col], np.uint8)
    side = int(round(len(raw) ** 0.5))
    prob = raw.reshape(side, side) / 255
    w, h = image.size
    show(ax, np.asarray(image.convert("L").convert("RGB")) // 2 + 64, "")
    ax.imshow(prob, cmap="Reds", vmin=0, vmax=1, alpha=0.6, extent=(0, w, h, 0), interpolation="nearest")
    for i, j in zip(*np.nonzero(prob >= FROZEN["map_cuts"][str(side)][col])):
        ax.add_patch(Rectangle((j * w / side, i * h / side), w / side, h / side, fill=False, edgecolor="#b00000",
                               linewidth=1.1))


def edit_panel(row, maker, name):
    made = maker.make(Job(row["image_id"], "file", row["query_path"], row["mask_path"], row["mask_kind"]))
    target8 = edited_cells(mask_grid(made.mask, 16), 8)
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 6.8))
    axes = axes.ravel()
    show(axes[0], maker.ref, "original")
    show(axes[1], made.image, "edited (query)")
    show(axes[2], np.where(made.mask[..., None], 255, 0).astype(np.uint8).repeat(3, 2), "true edited area")
    fact = {"image_id": row["image_id"], "file": name, "size": row["size"], "area": row["area"],
            "edit_type": row["edit_type"], "generator": row["generator"]}
    for ax, (run, label) in zip(axes[3:], [("v2", "v2"), (SMALL, "v3 small"), (LARGE, "v3 large")]):
        score, cut, hit, cls = decide(row, run)
        iou = iou_of(row, run, target8)
        overlay(ax, made.image, row, run)
        ax.set_title(f"{label} map", fontsize=10, color=INK)
        ax.set_xlabel(f"score {score:.2f} (threshold {cut:.2f})\n{'EDIT FOUND' if hit else 'missed'}\n"
                      f"class: {cls}\nIoU {iou:.2f}", fontsize=9, color="#b00000" if hit else INK2)
        fact.update({f"{label}_score": score, f"{label}_cut": cut, f"{label}_found": hit, f"{label}_class": cls,
                     f"{label}_iou": iou})
    for ax in axes[:3]:
        ax.title.set_fontsize(10)
    fig.subplots_adjust(wspace=0.06, hspace=0.12)
    save(fig, name)
    return fact


def variant_panel(frame, edit_row, maker, name, recipes):
    fig, axes = plt.subplots(2, 4, figsize=(8.4, 5.8))
    axes = axes.ravel()
    axes[-1].axis("off")
    rows = []
    for ax, recipe in zip(axes, recipes):
        if recipe == "ref":
            show(ax, maker.ref, "original")
            ax.set_xlabel("(stored hash comes\nfrom this image)", fontsize=8.5, color=INK2)
            ax.title.set_fontsize(9.5)
            continue
        r = edit_row if recipe == "file" else frame[(frame["source_id"] == edit_row["source_id"])
                                                    & (frame["recipe"] == recipe)].iloc[0]
        made = maker.make(Job(r["image_id"], r["recipe"], r["query_path"], r["mask_path"], r["mask_kind"]))
        show(ax, made.image, RECIPE_NAME[recipe])
        ax.title.set_fontsize(9.5)
        lines = []
        for run, label in [("v2", "v2"), (LARGE, "v3 large")]:
            score, cut, hit, cls = decide(r, run)
            lines.append(f"{label}: {score:.2f} {'FLAG' if hit else 'ok'}")
            rows.append({"recipe": recipe, "label": r["label"], "model": label, "score": score, "cut": cut,
                         "flagged": hit, "class": cls})
        ax.set_xlabel("\n".join(lines), fontsize=8.5, color=INK)
    fig.subplots_adjust(wspace=0.08, hspace=0.38)
    save(fig, name)
    return rows


def examples():
    s = pd.read_parquet(NEW / "scores.parquet")
    models = {"taesd": TinyRoundTrip(revision=TAESD_REVISION)}
    facts, variants = [], []
    for image_id, name in EDITS.items():
        row = s[s["image_id"] == image_id].iloc[0]
        maker = Maker(row["ref_path"], models)
        facts.append(edit_panel(row, maker, name))
        plt.close("all")
        if image_id in VARIANTS:
            harmless = s[(s["source_id"] == row["source_id"]) & (s["label"] == "harmless_regen")]["recipe"].iloc[0]
            crop = "v2:crop30" if "1-nx1" in image_id else "hard:crop25"
            for v in variant_panel(s, row, maker, VARIANTS[image_id],
                                   ["ref", "v2:jpeg50", "v2:resize_half", "hard:blur2", crop, harmless, "file"]):
                variants.append({"photo": VARIANTS[image_id], **v})
    pd.DataFrame(facts).to_csv(OUT / "examples.csv", index=False)
    pd.DataFrame(variants).to_csv(OUT / "variants.csv", index=False)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    charts()
    if "--charts-only" not in sys.argv:
        examples()
