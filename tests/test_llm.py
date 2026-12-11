import pytest

from src.llm import GeminiLLM, LLMConfigError, LLMError


class Resp:
    def __init__(self, text):
        self.text = text


class StubClient:
    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return Resp(item)


class RateLimit(Exception):
    code = 429


def make(script, **kw):
    sleeps = []
    llm = GeminiLLM(client=StubClient(script), min_interval=0, sleep=sleeps.append, **kw)
    return llm, sleeps


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.setattr("src.config.GEMINI_API_KEY", "")
    with pytest.raises(LLMConfigError) as e:
        GeminiLLM()
    assert "aistudio.google.com" in str(e.value)


def test_success_returns_text():
    llm, _ = make(["  hello [1]  "])
    assert llm.generate("sys", "prompt") == "hello [1]"


def test_retries_on_rate_limit_then_succeeds():
    llm, sleeps = make([RateLimit("RESOURCE_EXHAUSTED"), "ok"], max_retries=2)
    assert llm.generate("s", "p") == "ok" and sleeps and llm._client.calls == 2


def test_gives_up_after_retries_with_hint():
    llm, _ = make([RateLimit("429")] * 3, max_retries=2)
    with pytest.raises(LLMError) as e:
        llm.generate("s", "p")
    assert "rate limit" in str(e.value).lower()


def test_empty_answer_is_an_error_and_not_retried():
    llm, _ = make(["", "later"], max_retries=2)
    with pytest.raises(LLMError):
        llm.generate("s", "p")
    assert llm._client.calls == 1


def test_non_transient_error_not_retried():
    llm, _ = make([ValueError("bad request"), "never"], max_retries=3)
    with pytest.raises(LLMError):
        llm.generate("s", "p")
    assert llm._client.calls == 1


def test_throttle_waits_between_calls():
    sleeps, now = [], [0.0]
    llm = GeminiLLM(client=StubClient(["a", "b"]), min_interval=5, sleep=lambda s: (sleeps.append(s), now.__setitem__(0, now[0] + s)),
                    clock=lambda: now[0])
    llm.generate("s", "p")
    llm.generate("s", "p")
    assert sleeps and abs(sleeps[0] - 5) < 1e-6
