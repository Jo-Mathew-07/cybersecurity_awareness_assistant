import pytest
from reportlab.pdfgen import canvas

from src.ingest import clean_text, load_document
from src.sources import Source


def _pdf(path, pages):
    c = canvas.Canvas(str(path))
    for text in pages:
        c.drawString(72, 750, text)
        c.showPage()
    c.save()


def test_pdf_pages_are_numbered(tmp_path):
    p = tmp_path / "a.pdf"
    _pdf(p, ["First page about phishing.", "Second page about passwords."])
    pages = load_document(p, Source("a", "A", "X", "http://u", "pdf"))
    assert [x.page for x in pages] == [1, 2]
    assert "phishing" in pages[0].text and "passwords" in pages[1].text


def test_html_boilerplate_removed(tmp_path):
    p = tmp_path / "a.html"
    p.write_text("<html><body><nav>MENU</nav><main><h1>Title</h1><p>Real  content here.</p></main>"
                 "<footer>FOOTER</footer><script>var x=1</script></body></html>", encoding="utf-8")
    pages = load_document(p, Source("a", "A", "X", "http://u", "html"))
    assert len(pages) == 1 and pages[0].page is None
    assert "Real content here." in pages[0].text
    assert "MENU" not in pages[0].text and "FOOTER" not in pages[0].text and "var x" not in pages[0].text


def test_missing_and_empty_documents(tmp_path):
    src = Source("a", "A", "X", "http://u", "html")
    with pytest.raises(FileNotFoundError):
        load_document(tmp_path / "nope.html", src)
    empty = tmp_path / "e.html"
    empty.write_text("<html><body><script>1</script></body></html>", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(empty, src)


def test_clean_text():
    assert clean_text("a \u00a0  b\n\n\n\nc") == "a b\n\nc"
