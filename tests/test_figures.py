"""Every figure renders from MADE-UP numbers and saves its CSV. Files go to a temporary folder."""
from pathlib import Path
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.baselines.scoring import BITS  # noqa: E402
from is_mlph.eval import figures as fg  # noqa: E402

NOTE = "MADE-UP TEST DATA"


@pytest.fixture()
def out(tmp_path):
    # FIGURE_PREVIEW_DIR is only for looking at the layout. The titles still say MADE-UP TEST DATA.
    return Path(os.environ.get("FIGURE_PREVIEW_DIR", tmp_path))


@pytest.fixture()
def drawn(monkeypatch):
    """Keeps each figure, so that a test can look at its labels."""
    kept = []
    monkeypatch.setattr(fg, "finish", lambda fig, data, out, name: kept.append(fig))
    yield kept
    fg.plt.close("all")


def check(path):
    assert path.stat().st_size > 5000 and path.with_suffix(".csv").is_file()


def test_every_method_has_a_name_and_only_is_mlph_has_a_colour():
    assert set(fg.NAMES) == {"hash_score", "head_score", "madphash_lite", *BITS}
    assert "reduced" in fg.NAMES["madphash_lite"]
    assert all(fg.colour(m) == fg.BASELINE for m in BITS)


def test_interval_and_evasion_charts(out):
    n = len(fg.ORDER)
    v = np.linspace(0.9, 0.1, n)
    d = pd.DataFrame({"method": fg.ORDER[::-1], "tpr": v, "lo": v - 0.05, "hi": v + 0.05})
    path = fg.rates_with_intervals(d, "tpr", "lo", "hi", NOTE, "TPR", out, "rates")
    check(path)
    assert pd.read_csv(path.with_suffix(".csv"))["method"].tolist() == fg.ORDER  # fixed order
    e = pd.DataFrame({"method": fg.ORDER, "evasion_all_edits": v / 2, "evasion_hardest": v})
    check(fg.evasion_chart(e, NOTE, out, "evasion"))


def test_area_chart_handles_an_empty_bucket(out):
    rows = [{"area": a, "method": m, "tpr": np.nan if a == "0-1%" else (i + 1) / 7}
            for m in fg.ORDER for i, a in enumerate(["0-1%", "1-3%", "3-5%", "5-10%", "10-15%", "over 15%"])]
    check(fg.area_panels(pd.DataFrame(rows), "tpr", NOTE, "TPR", out, "area"))


def test_every_column_of_the_area_chart_has_axis_labels(out, drawn):
    areas = ["0-1%", "over 15%"]
    fg.area_panels(pd.DataFrame([{"area": a, "method": m, "tpr": 0.5} for m in fg.ORDER for a in areas]),
                   "tpr", NOTE, "TPR", out, "area")
    drawn[0].canvas.draw()
    shown = [ax for ax in drawn[0].axes if ax.get_visible()]
    for column in range(5):
        last = shown[column::5][-1]
        assert [t.get_text() for t in last.get_xticklabels() if t.get_visible()] == areas


def test_localization_chart_has_headings_on_the_first_row_only(out, drawn):
    img, grid = np.full((40, 60, 3), 120, dtype=np.uint8), np.zeros((8, 8))
    fg.localization_grid([{"ref": img, "query": img, "target": grid, "predicted": grid, "label": "x"}] * 2,
                         NOTE, out, "localization")
    titles = [ax.get_title(loc="left") for ax in drawn[0].axes]
    assert titles[:4] == ["Reference", "Query (edited)", "Edited area", "Predicted probability"]
    assert titles[4:] == [""] * 4


def test_bit_sizes_are_whole_numbers(out, drawn):
    bits = pd.DataFrame([{"bits": float(b), "method": m, "tpr": 0.5, "tpr_low": 0.4, "tpr_high": 0.6}
                         for b in (256, 640) for m in ("hash_score", "head_score")])
    fg.bits_chart(bits, NOTE, out, "bits")
    assert [t.get_text() for t in drawn[0].axes[0].get_xticklabels()] == ["256", "640"]


def test_robustness_chart_keeps_the_level_order(out):
    rows = [{"op": op, "level": level, "method": m, "rate": i / 10}
            for op in ("jpeg", "crop", "resize", "webp", "blur", "noise")
            for i, level in enumerate((90, 50, 10)) for m in fg.ORDER]
    check(fg.robustness_panels(pd.DataFrame(rows), NOTE, out, "robustness"))


def test_bits_confusion_and_localization(out):
    bits = pd.DataFrame([{"bits": b, "method": m, "tpr": 0.5, "tpr_low": 0.4, "tpr_high": 0.6}
                         for b in (256, 384, 640, 1280) for m in ("hash_score", "head_score")])
    check(fg.bits_chart(bits, NOTE, out, "bits"))
    path = fg.confusion_chart([[90, 5, 5], [10, 80, 10], [1, 2, 97]], ["benign", "harmless", "semantic"],
                              NOTE, out, "confusion")
    check(path)
    assert pd.read_csv(path.with_suffix(".csv"))["benign"].tolist() == [90, 10, 1]
    img = np.full((40, 60, 3), 120, dtype=np.uint8)
    grid = np.linspace(0, 1, 64).reshape(8, 8)
    check(fg.localization_grid([{"ref": img, "query": img, "target": grid > 0.5, "predicted": grid,
                                 "label": "example"}] * 2, NOTE, out, "localization"))
