"""The v3 summary PDF, built from Markdown files only. v2's PDF and its script are never touched.

python scripts_v3/make_pdf.py                       # -> IS-MLPH_v3_Summary.pdf
python scripts_v3/make_pdf.py --parts a.md b.md --out x.pdf

The default parts are the hand-written text (docs_v3/SUMMARY.md) and the generated result tables
(outputs/v3/report_new.md, outputs/v3/report_old.md). Every result number therefore comes from a file that
report.py wrote from the measured CSVs. A part that does not exist is named in the PDF as missing.
Supported Markdown: # to ### headings, paragraphs, '- ' lists, '|' tables, **bold**, `code`, ![caption](image).
"""
from pathlib import Path
import argparse
import re
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from is_mlph.utils.config import ROOT  # noqa: E402

NAVY, LIGHT, LINE = colors.HexColor("#1f3b63"), colors.HexColor("#eef3f9"), colors.HexColor("#9aaabb")
WIDTH = A4[0] - 3.6 * cm
PARTS = ["docs_v3/SUMMARY.md", "outputs/v3/report_new.md", "outputs/v3/report_old.md"]

for name, file in (("Body", "arial.ttf"), ("Body-Bold", "arialbd.ttf"), ("Body-Italic", "ariali.ttf"),
                   ("Body-BoldItalic", "arialbi.ttf"), ("Mono", "consola.ttf")):
    pdfmetrics.registerFont(TTFont(name, rf"C:\Windows\Fonts\{file}"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body-Italic",
                              boldItalic="Body-BoldItalic")

S = {"h1": ParagraphStyle("h1", fontName="Body-Bold", fontSize=15.5, leading=20, textColor=NAVY, spaceBefore=12,
                          spaceAfter=6, keepWithNext=1),
     "h2": ParagraphStyle("h2", fontName="Body-Bold", fontSize=12, leading=15, textColor=NAVY, spaceBefore=9,
                          spaceAfter=3, keepWithNext=1),
     "h3": ParagraphStyle("h3", fontName="Body-Bold", fontSize=10.3, leading=13, spaceBefore=6, spaceAfter=2,
                          keepWithNext=1),
     "p": ParagraphStyle("p", fontName="Body", fontSize=9.4, leading=13.2, spaceAfter=5),
     "li": ParagraphStyle("li", fontName="Body", fontSize=9.4, leading=13, leftIndent=13, bulletIndent=3,
                          spaceAfter=2),
     "cap": ParagraphStyle("cap", fontName="Body-Italic", fontSize=8.2, leading=11, alignment=TA_CENTER,
                           textColor=colors.HexColor("#555555"), spaceAfter=7)}


def cell_style(columns: int) -> tuple[ParagraphStyle, ParagraphStyle]:
    size = 8 if columns <= 4 else 7 if columns <= 6 else 6.2
    return (ParagraphStyle(f"c{columns}", fontName="Body", fontSize=size, leading=size * 1.25),
            ParagraphStyle(f"h{columns}", fontName="Body-Bold", fontSize=size, leading=size * 1.25,
                           textColor=colors.white))


def inline(text: str) -> str:
    """Markdown inline marks to ReportLab tags. Everything else is escaped."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r"<font face='Mono'>\1</font>", text)
    return re.sub(r"(?<![*\w])\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


MAX_COLUMNS = 9


def parse(lines: list[str]) -> list[list[str]]:
    rows = [split_row(x) for x in lines if not re.fullmatch(r"\|?(\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?", x.strip())]
    n = max(len(r) for r in rows)
    return [r + [""] * (n - len(r)) for r in rows]


def tables(lines: list[str]) -> list[Table]:
    """A table with more than MAX_COLUMNS columns is split into several, each repeating the first column."""
    rows = parse(lines)
    n = len(rows[0])
    if n <= MAX_COLUMNS:
        return [table(rows)]
    step = MAX_COLUMNS - 1
    return [table([[r[0], *r[k:k + step]] for r in rows]) for k in range(1, n, step)]


def table(rows: list[list[str]]) -> Table:
    n = len(rows[0])
    cell, head = cell_style(n)
    longest_word = [max((len(w) for w in rows[0][i].split()), default=0) for i in range(n)]
    lengths = [max(len(r[i]) for r in rows[1:]) if len(rows) > 1 else 0 for i in range(n)]
    shares = [min(max(v + 3, w + 1, 9), 40) for v, w in zip(lengths, longest_word)]
    body = [[Paragraph(inline(c), head) for c in rows[0]]] + [[Paragraph(inline(c), cell) for c in r] for r in rows[1:]]
    t = Table(body, colWidths=[WIDTH * s / sum(shares) for s in shares], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def convert(text: str, base: Path) -> list:
    """Flowables of one Markdown text. Images are read relative to `base`."""
    out, lines, i, para = [], text.splitlines(), 0, []

    def end_paragraph():
        if para:
            out.append(Paragraph(inline(" ".join(para)), S["p"]))
            para.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        heading = re.match(r"^(#{1,3})\s+(.*)", stripped)
        picture = re.match(r"^!\[(.*)\]\((.+)\)$", stripped)
        if not stripped:
            end_paragraph()
        elif heading:
            end_paragraph()
            out.append(Paragraph(inline(heading.group(2)), S[f"h{len(heading.group(1))}"]))
        elif stripped.startswith("|"):
            end_paragraph()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            for part in tables(block):
                out += [part, Spacer(1, 6)]
            continue
        elif re.match(r"^\s*[-*] ", line):
            end_paragraph()
            indent = len(line) - len(line.lstrip())
            item = [stripped[2:]]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^\s*([-*] |#|\|)", lines[i + 1]):
                i += 1
                item.append(lines[i].strip())
            style = ParagraphStyle("li2", parent=S["li"], leftIndent=13 + indent * 5, bulletIndent=3 + indent * 5)
            out.append(Paragraph(inline(" ".join(item)), style, bulletText="•" if not indent else "–"))
        elif picture:
            end_paragraph()
            from PIL import Image as Pil
            path = (base / picture.group(2)).resolve()
            with Pil.open(path) as im:
                w, h = im.size
            out.append(KeepTogether([Image(str(path), width=WIDTH, height=WIDTH * h / w),
                                     Paragraph(inline(picture.group(1)), S["cap"])]))
        elif stripped == "---":
            end_paragraph()
            out.append(PageBreak())
        else:
            para.append(stripped)
        i += 1
    end_paragraph()
    return out


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Body", 7.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"IS-MLPH v3 summary, page {doc.page}")
    canvas.restoreState()


def build(parts: list[Path], out: Path) -> int:
    story = []
    for k, part in enumerate(parts):
        if k:
            story.append(PageBreak())
        if part.is_file():
            story += convert(part.read_text(encoding="utf-8"), part.parent)
        else:
            story.append(Paragraph(inline(f"Missing part: {part.name} (not made yet)."), S["h2"]))
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.7 * cm, title="IS-MLPH v3 summary")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return doc.page


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=PARTS)
    ap.add_argument("--out", default="IS-MLPH_v3_Summary.pdf")
    args = ap.parse_args()
    out = ROOT / args.out
    if out.resolve() == (ROOT / "IS-MLPH_Project_Summary.pdf").resolve():
        raise SystemExit("this would replace v2's PDF")
    pages = build([ROOT / p for p in args.parts], out)
    print(f"written {out} ({pages} pages)")


if __name__ == "__main__":
    main()
