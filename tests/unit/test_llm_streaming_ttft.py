from types import SimpleNamespace

from src.core.trace import TraceContext
from scripts import query
from src.libs.llm.deepseek_llm import DeepSeekLLM, _iter_sse_content
from src.libs.llm.base_llm import Message


def test_sse_parser_yields_nonempty_content_deltas():
    lines = [
        ": keep-alive",
        'data: {"choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"choices":[{"delta":{"content":" world"}}]}',
        "data: [DONE]",
        'data: {"choices":[{"delta":{"content":"ignored"}}]}',
    ]

    assert list(_iter_sse_content(lines)) == ["Hello", " world"]


def test_deepseek_stream_chat_requests_streaming(monkeypatch):
    import httpx

    captured = {}

    class FakeResponse:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self):
            return iter([
                'data: {"choices":[{"delta":{"content":"token"}}]}',
                "data: [DONE]",
            ])

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def stream(self, method, url, **kwargs):
            captured.update(method=method, url=url, **kwargs)
            return FakeResponse()

    monkeypatch.setattr(httpx, "Client", lambda **kwargs: FakeClient())
    settings = SimpleNamespace(
        llm=SimpleNamespace(
            model="deepseek-chat",
            temperature=0.0,
            max_tokens=100,
            api_key=None,
        )
    )
    llm = DeepSeekLLM(settings, api_key="test-key")

    assert list(llm.stream_chat([Message(role="user", content="Hi")])) == ["token"]
    assert captured["json"]["stream"] is True
    assert captured["headers"]["Accept"] == "text/event-stream"


def test_generate_answer_records_ttft_and_emits_tokens(monkeypatch):
    class FakeStreamingLLM:
        supports_streaming = True

        def stream_chat(self, messages, trace=None):
            yield "First"
            yield " token"

    monkeypatch.setattr(query.LLMFactory, "create", lambda settings: FakeStreamingLLM())
    trace = TraceContext(trace_type="query")
    output = []
    results = [SimpleNamespace(text="Context", metadata={})]

    answer = query._generate_answer(
        settings=object(),
        query="Question",
        results=results,
        trace=trace,
        on_token=output.append,
    )

    assert answer == "First token"
    assert output == ["First", " token"]
    assert trace.metadata["first_token_latency_ms"] >= 0


def test_generate_answer_does_not_label_sync_completion_as_ttft(monkeypatch):
    class FakeSyncLLM:
        supports_streaming = False

        def chat(self, messages, trace=None):
            return SimpleNamespace(content="Complete answer")

    monkeypatch.setattr(query.LLMFactory, "create", lambda settings: FakeSyncLLM())
    trace = TraceContext(trace_type="query")

    answer = query._generate_answer(
        settings=object(),
        query="Question",
        results=[SimpleNamespace(text="Context", metadata={})],
        trace=trace,
    )

    assert answer == "Complete answer"
    assert "first_token_latency_ms" not in trace.metadata
