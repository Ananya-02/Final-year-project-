"""Report figures (matplotlib, light surface). Every chart also gets a CSV with its numbers.

Colours are the documented default palette: blue and orange for the two IS-MLPH scores, grey for every
baseline. Panels and rows carry names, so colour is never the only cue.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLOURS = {"hash_score": "#257de0", "head_score": "#f47230"}
BASELINE, INK, INK_2, GRID, AXIS = "#8c8c8c", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
NAMES = {"hash_score": "IS-MLPH hash", "head_score": "IS-MLPH decision head", "blockhash": "Blockhash",
         "rhash": "rHash", "iscc": "ISCC", "photodna_approx": "PhotoDNA approximation", "pdq": "PDQ",
         "dino_cls_sign": "DINOv2 CLS signs (untrained)",
         "dino_patch_sign": "DINOv2 patch signs (untrained)",
         "madphash_lite": "MADPHash-lite (reduced)", "sharpness": "Sharpness only"}
ORDER = list(NAMES)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "grid.linestyle": "-", "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "savefig.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight"})


def colour(method: str) -> str:
    return COLOURS.get(method, BASELINE)


def finish(fig, data: pd.DataFrame, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / f"{name}.csv", index=False)
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def rate_axis(ax, label: str) -> None:
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel(label)
    ax.grid(axis="y", visible=False)


def rates_with_intervals(data: pd.DataFrame, value: str, low: str, high: str, title: str, label: str,
                         out: Path, name: str) -> Path:
    """One row per method, with its 95% interval and its value written at the right."""
    d = data.set_index("method").reindex([m for m in ORDER if m in set(data["method"])]).reset_index()
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(d) + 1.1))
    y = np.arange(len(d))[::-1]
    for yi, row in zip(y, d.itertuples()):
        v, lo, hi = getattr(row, value), getattr(row, low), getattr(row, high)
        ax.plot([lo, hi], [yi, yi], color=colour(row.method), lw=2, solid_capstyle="round")
        ax.plot(v, yi, "o", ms=8, color=colour(row.method), mec="white", mew=1.5)
        ax.annotate(f"{v:.2f}", (1.0, yi), xycoords=("axes fraction", "data"), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_yticks(y, [NAMES[m] for m in d["method"]])
    rate_axis(ax, label)
    ax.set_title(title)
    return finish(fig, d, out, name)


def area_panels(data: pd.DataFrame, value: str, title: str, label: str, out: Path, name: str) -> Path:
    """One panel per method. The hash line is repeated in each panel as a thin blue reference."""
    methods = [m for m in ORDER if m in set(data["method"])]
    areas = list(dict.fromkeys(data["area"]))
    columns = 5
    lines = -(-len(methods) // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(12, 2.5 * lines + 0.9), sharex=True, sharey=True,
                             squeeze=False)
    x = np.arange(len(areas))
    wide = data.pivot(index="area", columns="method", values=value).reindex(areas)
    for ax, m in zip(axes.flat, methods):
        if m != "hash_score" and "hash_score" in wide:
            ax.plot(x, wide["hash_score"], color=COLOURS["hash_score"], lw=1, alpha=0.6)
        ax.plot(x, wide[m], color=colour(m), lw=2, marker="o", ms=5, mec="white", mew=1)
        ax.set_title(NAMES[m], fontsize=8.5)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(x, areas, rotation=45, ha="right")
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(methods):]:
        ax.set_visible(False)
    for column in range(min(columns, len(methods))):   # the last visible panel of each column
        used = [ax for i, ax in enumerate(axes.flat) if i % columns == column and i < len(methods)]
        used[-1].tick_params(axis="x", labelbottom=True)
    for row in axes:
        row[0].set_ylabel(label)
    fig.suptitle(f"{title}\nThin blue line: IS-MLPH hash, for comparison. "
                 f"Horizontal axis: edited share of the image.", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return finish(fig, data, out, name)


def robustness_panels(data: pd.DataFrame, title: str, out: Path, name: str) -> Path:
    """One panel per operation. Every line ends with its method name, except the grey baselines."""
    ops = list(dict.fromkeys(data["op"]))
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True, squeeze=False)
    words = {"jpeg": "JPEG quality", "crop": "Crop (lines at 1024 px)", "resize": "Resize factor, then back",
             "webp": "WebP quality", "blur": "Blur radius", "noise": "Noise sigma"}
    for ax, op in zip(axes.flat, ops):
        part = data[data["op"] == op]
        levels = list(dict.fromkeys(part["level"]))
        x = np.arange(len(levels))
        wide = part.pivot(index="level", columns="method", values="rate").reindex(levels)
        for m in [m for m in ORDER[::-1] if m in wide]:   # IS-MLPH is drawn last, on top
            ours = m in COLOURS
            ax.plot(x, wide[m], color=colour(m), lw=2 if ours else 1, marker="o", ms=6 if ours else 3,
                    mec="white", mew=1 if ours else 0.5, alpha=1 if ours else 0.8,
                    label=NAMES[m] if ours else "Baselines (names in the CSV)")
        ax.set_xticks(x, [f"{v:g}" for v in levels])
        ax.set_title(words.get(op, op))
        ax.set_ylim(-0.03, 1.03)
        ax.grid(axis="x", visible=False)
    for ax in list(axes.flat)[len(ops):]:
        ax.set_visible(False)
    for row in axes:
        row[0].set_ylabel("False-alarm rate")
    found = dict(zip(*reversed(axes[0, 0].get_legend_handles_labels())))
    fig.legend(found.values(), found.keys(), loc="lower center", ncol=3, frameon=False, labelcolor=INK_2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return finish(fig, data, out, name)


def bits_chart(data: pd.DataFrame, title: str, out: Path, name: str) -> Path:
    """data: bits, method, tpr, tpr_low, tpr_high. Sizes are evenly spaced, not drawn to scale."""
    sizes = sorted(data["bits"].unique())
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m, shift in (("hash_score", -0.06), ("head_score", 0.06)):
        d = data[data["method"] == m].sort_values("bits")
        x = np.array([sizes.index(b) for b in d["bits"]]) + shift
        ax.plot(x, d["tpr"], color=colour(m), lw=1, alpha=0.6)
        ax.errorbar(x, d["tpr"], yerr=[d["tpr"] - d["tpr_low"], d["tpr_high"] - d["tpr"]], color=colour(m),
                    fmt="o", ms=4, lw=1.5, capsize=3, label=NAMES[m])
    ax.set_xticks(range(len(sizes)), [str(int(b)) for b in sizes])
    ax.set_xlabel("Hash size (bits, evenly spaced)")
    ax.set_ylabel("TPR")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title(title)
    return finish(fig, data, out, name)


def evasion_chart(data: pd.DataFrame, title: str, out: Path, name: str) -> Path:
    """Hollow: all edits. Filled: the attacker's best pick per reference. Lower is better."""
    d = data.set_index("method").reindex([m for m in ORDER if m in set(data["method"])]).reset_index()
    fig, ax = plt.subplots(figsize=(6.8, 0.42 * len(d) + 1.5))
    y = np.arange(len(d))[::-1]
    for yi, row in zip(y, d.itertuples()):
        c = colour(row.method)
        ax.plot([row.evasion_all_edits, row.evasion_hardest], [yi, yi], color=c, lw=2)
        ax.plot(row.evasion_all_edits, yi, "o", ms=8, color="white", mec=c, mew=1.8)
        ax.plot(row.evasion_hardest, yi, "o", ms=8, color=c, mec="white", mew=1.5)
        ax.annotate(f"{row.evasion_hardest:.2f}", (1.0, yi), xycoords=("axes fraction", "data"),
                    xytext=(6, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(y, [NAMES[m] for m in d["method"]])
    rate_axis(ax, "Evasion rate. Hollow: all edits. Filled, with its value: hardest of N per reference.")
    ax.set_title(title)
    return finish(fig, d, out, name)


def confusion_chart(matrix, names: list[str], title: str, out: Path, name: str) -> Path:
    """Colour is the share of each true class. Every cell shows its share and its count."""
    counts = np.asarray(matrix, dtype=float)
    share = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(counts)):
        for j in range(len(counts)):
            ax.text(j, i, f"{share[i, j]:.2f}\n({int(counts[i, j])})", ha="center", va="center",
                    color="white" if share[i, j] > 0.6 else INK)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (each row adds up to 1)")
    ax.grid(False)
    ax.set_title(title)
    table = pd.DataFrame(counts.astype(int), index=names, columns=names).rename_axis("true").reset_index()
    return finish(fig, table, out, name)


def localization_grid(examples: list[dict], title: str, out: Path, name: str) -> Path:
    """examples: dicts with ref, query (arrays), target and predicted (8x8), and a short label."""
    fig, axes = plt.subplots(len(examples), 4, figsize=(8.4, 2.2 * len(examples) + 0.5), squeeze=False)
    heads = ("Reference", "Query (edited)", "Edited area", "Predicted probability")
    for i, (row, ex) in enumerate(zip(axes, examples)):
        for ax, key, head in zip(row, ("ref", "query", "target", "predicted"), heads):
            if key in ("target", "predicted"):
                ax.imshow(ex[key], cmap=BLUES, vmin=0, vmax=1)
            else:
                ax.imshow(ex[key])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(head)
        row[0].set_ylabel(ex["label"], fontsize=8)
    fig.suptitle(f"{title}\nMaps: white is 0, dark blue is 1.", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return finish(fig, pd.DataFrame({"label": [e["label"] for e in examples]}), out, name)
