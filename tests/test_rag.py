import pytest

from src.index import IndexError_
from src.rag import RAGPipeline


def test_answer_with_valid_citation(index, embedder, fake_llm):
    llm = fake_llm("Use long, random, unique passwords [1].")
    res = RAGPipeline(index, embedder, llm, top_k=3, min_score=0.1).answer("how do I make a strong password")
    assert not res.abstained and res.citations and res.citations[0].number == 1
    assert res.citations[0].doc_id == res.retrieved[0][0].doc_id
    assert "Context passages" in llm.calls[0][1] and "Question:" in llm.calls[0][1]


def test_invalid_citation_numbers_flagged(index, embedder, fake_llm):
    res = RAGPipeline(index, embedder, fake_llm("Do this [1] and that [9]."), top_k=3, min_score=0.1).answer("strong password")
    assert res.invalid_citations == [9] and [c.number for c in res.citations] == [1]


def test_low_retrieval_score_abstains_without_calling_llm(index, embedder, fake_llm):
    llm = fake_llm()
    res = RAGPipeline(index, embedder, llm, min_score=0.99).answer("what is the capital of australia")
    assert res.abstained and res.abstain_reason == "low_retrieval_score" and llm.calls == []


def test_llm_sentinel_abstains(index, embedder, fake_llm):
    res = RAGPipeline(index, embedder, fake_llm("INSUFFICIENT_EVIDENCE"), min_score=0.1).answer("strong password")
    assert res.abstained and res.abstain_reason == "llm_insufficient_evidence" and not res.citations


def test_retrieval_only_never_calls_llm(index, embedder, fake_llm):
    llm = fake_llm()
    res = RAGPipeline(index, embedder, llm, min_score=0.1).answer("strong password", use_llm=False)
    assert llm.calls == [] and res.retrieved and not res.abstained


def test_empty_question_rejected_and_model_mismatch_detected(index, embedder, fake_llm):
    with pytest.raises(ValueError):
        RAGPipeline(index, embedder, fake_llm()).answer("   ")
    class Other:
        name, dim = "other-model", 512
    with pytest.raises(IndexError_):
        RAGPipeline(index, Other(), fake_llm())
