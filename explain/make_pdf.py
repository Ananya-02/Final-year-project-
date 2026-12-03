"""explain/RESULTS_EXPLAINED.md -> IS-MLPH_Results_Explained.pdf (uses the Markdown converter of scripts_v3/make_pdf.py).

python explain/make_figures.py
python explain/make_pdf.py

The PDF contains dataset photos, so it stays on this PC (*.pdf is ignored by git unless allowed by name).
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402

from scripts_v3 import make_pdf as mp  # noqa: E402


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"IS-MLPH results explained, page {doc.page}")
    canvas.restoreState()


if __name__ == "__main__":
    mp.footer = footer
    out = ROOT / "IS-MLPH_Results_Explained.pdf"
    pages = mp.build([ROOT / "explain" / "RESULTS_EXPLAINED.md"], out)
    print(f"written {out} ({pages} pages)")
