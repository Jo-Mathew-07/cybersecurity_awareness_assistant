import pytest

from src.chunking import chunk_pages
from src.embeddings import HashingEmbedder
from src.index import VectorIndex
from src.ingest import PageText


class FakeLLM:
    """Scripted LLM for tests. `reply` may be a string or a callable(prompt) -> str."""

    model = "fake-llm"

    def __init__(self, reply="Use long, random, unique passwords [1]."):
        self.reply, self.calls = reply, []

    def generate(self, system, prompt):
        self.calls.append((system, prompt))
        return self.reply(prompt) if callable(self.reply) else self.reply


DOCS = {
    "pw": ("Strong passwords guide", "Strong passwords are long, random and unique. Use a password manager to store them. "
           "Never reuse a password across accounts. Longer passwords are harder to guess."),
    "phish": ("Phishing guide", "Phishing messages pretend to come from trusted sources. Do not click links or open attachments "
              "in suspicious messages. Report the phishing message and then delete it."),
    "mfa": ("MFA guide", "Multifactor authentication adds a second proof of identity such as a code or a security key. "
            "Turn on MFA for email and banking accounts."),
}


@pytest.fixture()
def embedder():
    return HashingEmbedder()


@pytest.fixture()
def chunks():
    pages = [PageText(doc_id, title, f"https://example.org/{doc_id}", None, text) for doc_id, (title, text) in DOCS.items()]
    return chunk_pages(pages, max_chars=400, overlap=50)


@pytest.fixture()
def index(chunks, embedder):
    return VectorIndex.build(chunks, embedder)


@pytest.fixture()
def fake_llm():
    return FakeLLM
