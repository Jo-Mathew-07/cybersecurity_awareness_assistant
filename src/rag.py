"""RAG pipeline: retrieve, decide whether to abstain, generate a grounded answer, validate citations."""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from src import config
from src.chunking import Chunk
from src.embeddings import Embedder
from src.index import IndexError_, VectorIndex
from src.llm import LLMClient
from src.prompts import SYSTEM_PROMPT, build_user_prompt

_CITE = re.compile(r"\[(\d+)\]")
ABSTAIN_MESSAGE = ("I could not find enough evidence in the knowledge base to answer this question. "
                   "It may be outside the indexed CISA and NIST guidance.")


@dataclass
class Citation:
    number: int
    doc_id: str
    title: str
    page: int | None
    url: str
    score: float

    @property
    def locator(self) -> str:
        return f"p. {self.page}" if self.page is not None else "web page"


@dataclass
class RAGResult:
    question: str
    answer: str
    abstained: bool
    abstain_reason: str | None = None  # "low_retrieval_score" | "llm_insufficient_evidence" | None
    retrieved: list[tuple[Chunk, float]] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)  # valid citations used in the answer
    invalid_citations: list[int] = field(default_factory=list)
    top_score: float = 0.0
    latency_s: float = 0.0
    model: str = ""
    error: str | None = None

    @property
    def cited_doc_ids(self) -> list[str]:
        return sorted({c.doc_id for c in self.citations})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["retrieved"] = [{"chunk": c.to_dict(), "score": s} for c, s in self.retrieved]
        return d


class RAGPipeline:
    def __init__(self, index: VectorIndex, embedder: Embedder, llm: LLMClient | None = None,
                 top_k: int = config.TOP_K, min_score: float = config.MIN_SCORE):
        if index.meta.get("embed_model") not in (None, embedder.name):
            raise IndexError_(f"Index was built with '{index.meta.get('embed_model')}' but the embedder is "
                              f"'{embedder.name}'. Rebuild: python -m src.build_index")
        self.index, self.embedder, self.llm = index, embedder, llm
        self.top_k, self.min_score = top_k, min_score

    def retrieve(self, question: str, k: int | None = None) -> list[tuple[Chunk, float]]:
        if not question or not question.strip():
            raise ValueError("Question must not be empty")
        return self.index.search(self.embedder.embed_query(question.strip()), k or self.top_k)

    def answer(self, question: str, use_llm: bool = True) -> RAGResult:
        t0 = time.perf_counter()
        retrieved = self.retrieve(question)
        top = retrieved[0][1] if retrieved else 0.0
        res = RAGResult(question=question, answer="", abstained=False, retrieved=retrieved, top_score=top,
                        model=getattr(self.llm, "model", "") if use_llm else "")

        if not retrieved or top < self.min_score:  # stage 1: retrieval evidence too weak
            res.abstained, res.abstain_reason, res.answer = True, "low_retrieval_score", ABSTAIN_MESSAGE
            res.latency_s = time.perf_counter() - t0
            return res
        if not use_llm:  # retrieval-only mode
            res.answer = ""
            res.latency_s = time.perf_counter() - t0
            return res
        if self.llm is None:
            raise ValueError("No LLM configured")

        passages = [(f"{c.title} ({c.locator})", c.text) for c, _ in retrieved]
        raw = self.llm.generate(SYSTEM_PROMPT, build_user_prompt(question, passages))

        if config.ABSTAIN_TOKEN in raw:  # stage 2: the model itself says the evidence is insufficient
            res.abstained, res.abstain_reason, res.answer = True, "llm_insufficient_evidence", ABSTAIN_MESSAGE
        else:
            res.answer = raw.strip()
            seen = []
            for m in _CITE.finditer(raw):
                n = int(m.group(1))
                if n not in seen:
                    seen.append(n)
            for n in seen:
                if 1 <= n <= len(retrieved):
                    c, s = retrieved[n - 1]
                    res.citations.append(Citation(n, c.doc_id, c.title, c.page, c.url, s))
                else:
                    res.invalid_citations.append(n)
        res.latency_s = time.perf_counter() - t0
        return res
