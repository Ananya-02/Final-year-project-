import pytest
from reportlab.platypus import Paragraph, Table

from scripts_v3 import make_pdf as mp


def test_markdown_becomes_headings_lists_and_tables():
    text = ("# Title\n\nSome **bold** and `code` text\nthat continues.\n\n- one item\n  still one\n- two\n\n"
            "| a | b |\n|---|---|\n| 1 | 0.5 [0.4, 0.6] |\n")
    flow = mp.convert(text, mp.ROOT)
    paragraphs = [f for f in flow if isinstance(f, Paragraph)]
    assert paragraphs[0].style.name == "h1"
    assert "<b>bold</b>" in paragraphs[1].text and "that continues." in paragraphs[1].text
    assert [p.text for p in paragraphs[2:4]] == ["one item still one", "two"]
    tables = [f for f in flow if isinstance(f, Table)]
    assert len(tables) == 1 and len(tables[0]._cellvalues) == 2      # the --- line is not a row


def test_text_is_escaped():
    assert mp.inline("a < b & c") == "a &lt; b &amp; c"


def test_a_missing_part_is_named_and_the_pdf_is_built(tmp_path):
    part = tmp_path / "a.md"
    part.write_text("# A\n\ntext\n", encoding="utf-8")
    pages = mp.build([part, tmp_path / "missing.md"], tmp_path / "out.pdf")
    assert pages == 2 and (tmp_path / "out.pdf").stat().st_size > 1000


def test_v2_pdf_is_never_replaced(monkeypatch):
    monkeypatch.setattr("sys.argv", ["make_pdf.py", "--out", "IS-MLPH_Project_Summary.pdf"])
    with pytest.raises(SystemExit, match="v2's PDF"):
        mp.main()


def test_wide_tables_are_split_and_keep_the_first_column():
    header = "| name | " + " | ".join(f"c{i}" for i in range(14)) + " |"
    row = "| x | " + " | ".join(str(i) for i in range(14)) + " |"
    parts = mp.tables([header, "|" + "---|" * 15, row])
    assert len(parts) == 2
    cells = [[p.text for p in r] for t in parts for r in t._cellvalues]
    assert cells[0][0] == "name" and cells[2][0] == "name"
    assert [c for r in cells[1::2] for c in r[1:]] == [str(i) for i in range(14)]
