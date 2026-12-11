"""Streamlit demo: ask cybersecurity-awareness questions answered from CISA / NIST guidance.

Run:  streamlit run app.py   (after `python -m src.fetch_sources` and `python -m src.build_index`)
"""
import streamlit as st

from src import config
from src.embeddings import FastEmbedder
from src.index import IndexError_, VectorIndex
from src.llm import GeminiLLM, LLMConfigError, LLMError
from src.rag import RAGPipeline

st.set_page_config(page_title="Cybersecurity Awareness Assistant", page_icon="🛡️", layout="wide")
st.title("🛡️ Cybersecurity Awareness Assistant")
st.caption("Answers come only from indexed CISA and NIST guidance, with citations. Educational demo, not professional "
           "security advice. Do not type private or confidential information: questions are sent to Google Gemini.")


@st.cache_resource(show_spinner="Loading index and embedding model...")
def load_pipeline_parts():
    return VectorIndex.load(), FastEmbedder()


try:
    index, embedder = load_pipeline_parts()
except IndexError_ as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the embedding model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages to retrieve (top-k)", 1, 8, config.TOP_K)
    min_score = st.slider("Minimum similarity (abstain below)", 0.0, 1.0, float(config.MIN_SCORE), 0.01)
    retrieval_only = st.checkbox("Retrieval only (no LLM call)", value=False)
    st.markdown("---")
    st.write(f"**Embedding model:** {embedder.name}")
    st.write(f"**LLM:** {config.GEMINI_MODEL}")
    st.write(f"**Indexed documents:** {len(index.doc_ids)}  |  **Chunks:** {len(index.chunks)}")
    with st.expander("Sources"):
        for d in index.doc_ids:
            c = next(c for c in index.chunks if c.doc_id == d)
            st.markdown(f"- [{c.title}]({c.url})")

llm = None
if not retrieval_only:
    try:
        llm = GeminiLLM()
    except LLMConfigError as exc:
        st.warning(f"{exc}\n\nYou can still try **Retrieval only** mode from the sidebar.")
        st.stop()

question = st.text_input("Ask a security-awareness question", placeholder="How do I recognise a phishing email?")
if st.button("Ask", type="primary") and question.strip():
    pipe = RAGPipeline(index, embedder, llm, top_k=top_k, min_score=min_score)
    try:
        with st.spinner("Searching and answering..."):
            res = pipe.answer(question, use_llm=not retrieval_only)
    except (LLMError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    if res.abstained:
        st.warning(res.answer)
        st.caption(f"Reason: {res.abstain_reason} (best passage similarity {res.top_score:.2f})")
    elif retrieval_only:
        st.info("Retrieval-only mode: showing the passages the assistant would use.")
    else:
        st.markdown(res.answer)
        if res.invalid_citations:
            st.caption(f"Note: the model cited passage numbers that were not provided: {res.invalid_citations}")
        if not res.citations:
            st.caption("Note: the answer contains no citation markers.")

    if res.citations:
        st.subheader("Cited sources")
        for c in res.citations:
            st.markdown(f"**[{c.number}]** [{c.title}]({c.url}) ({c.locator}), similarity {c.score:.2f}")
    with st.expander(f"Retrieved passages (top {len(res.retrieved)}, latency {res.latency_s:.1f}s)"):
        for i, (chunk, score) in enumerate(res.retrieved, 1):
            st.markdown(f"**[{i}] {chunk.title}** ({chunk.locator}), similarity {score:.2f}")
            st.write(chunk.text)
