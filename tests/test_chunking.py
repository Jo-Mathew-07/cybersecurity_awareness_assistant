import pytest

from src.chunking import chunk_pages, split_text
from src.ingest import PageText


def test_split_respects_max_chars():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    parts = split_text(text, max_chars=300, overlap=60)
    assert len(parts) > 3
    assert all(len(p) <= 300 for p in parts)


def test_overlap_carries_text_forward():
    text = " ".join(f"Sentence {i} ends here." for i in range(60))
    parts = split_text(text, max_chars=200, overlap=60)
    first_tail = parts[0].split(". ")[-1]
    assert first_tail.rstrip(".") in parts[1]


def test_very_long_word_run_is_hard_split():
    parts = split_text("word " * 500, max_chars=100, overlap=10)
    assert all(len(p) <= 100 for p in parts) and len(parts) > 10


def test_empty_and_invalid_arguments():
    assert split_text("   ", 100, 10) == []
    with pytest.raises(ValueError):
        split_text("abc", 0, 0)
    with pytest.raises(ValueError):
        split_text("abc", 100, 100)


def test_chunk_pages_keep_metadata_and_ids():
    pages = [PageText("d1", "Doc One", "u", 1, "A. " * 100), PageText("d1", "Doc One", "u", 2, "B. " * 100)]
    chunks = chunk_pages(pages, max_chars=120, overlap=20)
    assert {c.page for c in chunks} == {1, 2}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert chunks[0].locator == "p. 1"
