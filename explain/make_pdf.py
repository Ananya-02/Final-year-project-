"""The explanation PDFs, built with the Markdown converter of scripts_v3/make_pdf.py.

python explain/make_figures.py
python explain/make_pdf.py            # both PDFs
python explain/make_pdf.py results    # only IS-MLPH_Results_Explained.pdf
python explain/make_pdf.py novelty    # only IS-MLPH_Novelty_and_Related_Work.pdf

The results PDF contains dataset photos, so it stays on this PC (*.pdf is ignored by git unless allowed by name).
The novelty PDF has no photos.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402

from scripts_v3 import make_pdf as mp  # noqa: E402

DOCS = {"results": ("RESULTS_EXPLAINED.md", "IS-MLPH_Results_Explained.pdf", "IS-MLPH results explained"),
        "novelty": ("NOVELTY_AND_RELATED_WORK.md", "IS-MLPH_Novelty_and_Related_Work.pdf",
                    "IS-MLPH novelty and related work")}


def footer_for(text):
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Body", 7.5)
        canvas.setFillColor(colors.HexColor("#666666"))
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{text}, page {doc.page}")
        canvas.restoreState()
    return footer


if __name__ == "__main__":
    for key in sys.argv[1:] or list(DOCS):
        source, name, text = DOCS[key]
        mp.footer = footer_for(text)
        out = ROOT / name
        pages = mp.build([ROOT / "explain" / source], out)
        print(f"written {out} ({pages} pages)")
