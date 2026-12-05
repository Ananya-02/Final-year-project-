"""Turn docs_v4/RESULTS_FOR_TEACHER.md into a PDF (headings, paragraphs, lists, tables, bold).

python scripts_v4/teacher_pdf.py      # writes outputs/v4/RESULTS_FOR_TEACHER.pdf
python scripts_v4/teacher_pdf.py SRC.md OUT.pdf "Title"
"""
from pathlib import Path
import re
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402

SRC = ROOT / "docs_v4" / "RESULTS_FOR_TEACHER.md"
OUT = ROOT / "outputs" / "v4" / "RESULTS_FOR_TEACHER.pdf"
WIDTH = A4[0] - 3 * cm
NAVY, LIGHT, LINE = colors.HexColor("#0e3d7e"), colors.HexColor("#eef4fc"), colors.HexColor("#c2c2c2")
BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9.5, leading=13, spaceAfter=4)
CELL = ParagraphStyle("c", parent=BODY, fontSize=8.5, leading=11, spaceAfter=0)
HEAD = ParagraphStyle("hc", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold")
H = {1: ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=NAVY,
                       spaceAfter=8),
     2: ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=NAVY,
                       spaceBefore=10, spaceAfter=5),
     3: ParagraphStyle("h3", parent=BODY, fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=6)}


def inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<i>\1</i>", text)
    return re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", text)


def table(rows: list[str]):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [c for c in cells if not all(re.fullmatch(r":?-+:?", x) for x in c)]
    data = [[Paragraph(inline(x), HEAD if i == 0 else CELL) for x in r] for i, r in enumerate(cells)]
    n = len(cells[0])
    lengths = [max(len(r[k]) for r in cells) for k in range(n)]
    widths = [WIDTH * max(l, 6) / sum(max(x, 6) for x in lengths) for l in lengths]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [t, Spacer(1, 6)]


def main(src: Path = SRC, out: Path = OUT, title: str = "IS-MLPH results in plain words") -> None:
    story, lines, i = [], src.read_text(encoding="utf-8").splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i]); i += 1
            story += table(block)
            continue
        m = re.match(r"(#+) (.*)", line)
        if m:
            story.append(Paragraph(inline(m.group(2)), H[len(m.group(1))]))
        elif re.match(r"\s*(-|\d+\.) ", line):
            text = re.sub(r"^\s*(-|\d+\.) ", "", line)
            while i + 1 < len(lines) and lines[i + 1].startswith("  ") and lines[i + 1].strip():
                i += 1; text += " " + lines[i].strip()
            bullet = "•" if line.lstrip().startswith("-") else line.split(".")[0].strip() + "."
            story.append(Paragraph(inline(text), BODY, bulletText=bullet))
        elif line.strip():
            text = line
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"(#|\||\s*-|\d+\.)", lines[i + 1]):
                i += 1; text += " " + lines[i].strip()
            story.append(Paragraph(inline(text), BODY))
        i += 1
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm,
                            bottomMargin=1.5 * cm, title=title)
    doc.build(story)
    print("wrote", out)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        main(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:4])
    else:
        main()
