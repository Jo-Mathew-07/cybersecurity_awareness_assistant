import pytest

from src.index import IndexError_, VectorIndex


def test_search_returns_most_relevant_chunk(index, embedder):
    hits = index.search(embedder.embed_query("how do I make a strong password"), k=3)
    assert hits[0][0].doc_id == "pw"
    assert hits[0][1] >= hits[1][1]


def test_save_load_roundtrip(index, embedder, tmp_path):
    index.save(tmp_path)
    loaded = VectorIndex.load(tmp_path)
    assert len(loaded.chunks) == len(index.chunks) and loaded.meta["embed_model"] == embedder.name
    q = embedder.embed_query("turn on multifactor authentication")
    assert loaded.search(q, 1)[0][0].chunk_id == index.search(q, 1)[0][0].chunk_id


def test_missing_index_and_bad_inputs(index, tmp_path):
    with pytest.raises(IndexError_):
        VectorIndex.load(tmp_path / "nothing")
    with pytest.raises(ValueError):
        index.search([0.0] * index.index.d, k=0)
    with pytest.raises(IndexError_):
        index.search([0.0] * 7, k=1)
    with pytest.raises(ValueError):
        VectorIndex.build([], None)
