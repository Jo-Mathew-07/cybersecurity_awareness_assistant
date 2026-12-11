import functools
import http.server
import threading

import pytest
from reportlab.pdfgen import canvas

from src.sources import Source, fetch_sources, raw_path, read_manifest


def test_manifest_valid_and_repo_manifest_loads():
    sources = read_manifest()
    assert len(sources) >= 8
    assert all(s.url.startswith("https://") for s in sources)
    assert len({s.doc_id for s in sources}) == len(sources)


def test_manifest_errors(tmp_path):
    bad = tmp_path / "s.csv"
    bad.write_text("doc_id,title,publisher,url,type\na,T,P,http://x,docx\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(bad)
    bad.write_text("doc_id,title\na,T\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(bad)
    bad.write_text("doc_id,title,publisher,url,type\na,T,P,http://x,pdf\na,T,P,http://y,pdf\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_manifest(bad)
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path / "missing.csv")


@pytest.fixture()
def server(tmp_path):
    web = tmp_path / "web"
    web.mkdir()
    c = canvas.Canvas(str(web / "good.pdf")); c.drawString(72, 750, "hello"); c.save()
    (web / "fake.pdf").write_text("<html>blocked</html>")
    (web / "page.html").write_text("<html><body>ok</body></html>")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_fetch_success_cache_and_failures(tmp_path, server):
    raw = tmp_path / "raw"
    srcs = [Source("good", "G", "P", f"{server}/good.pdf", "pdf"), Source("page", "H", "P", f"{server}/page.html", "html"),
            Source("fake", "F", "P", f"{server}/fake.pdf", "pdf"), Source("gone", "X", "P", f"{server}/404.pdf", "pdf")]
    log = {r["doc_id"]: r for r in fetch_sources(srcs, raw, timeout=5)}
    assert log["good"]["status"] == "downloaded" and raw_path(srcs[0], raw).exists()
    assert log["page"]["status"] == "downloaded"
    assert log["fake"]["status"] == "failed" and "not a PDF" in log["fake"]["error"]
    assert log["gone"]["status"] == "failed"
    again = {r["doc_id"]: r for r in fetch_sources(srcs[:2], raw, timeout=5)}
    assert again["good"]["status"] == "cached"
