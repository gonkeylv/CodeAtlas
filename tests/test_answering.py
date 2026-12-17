from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from codeatlas import service
from codeatlas.answering import (
    NO_EVIDENCE_ANSWER,
    UNVERIFIED_ANSWER,
    AnswerStreamEvent,
    ConversationTurn,
    RepositoryAnswerer,
    normalize_citation_markers,
)
from codeatlas.models import CodeChunk, SearchHit
from codeatlas.settings import Settings


class _Retriever:
    def __init__(self, hits: list[SearchHit]) -> None:
        self.hits = hits
        self.query: str | None = None

    def search(self, repository: Path, query: str, *, top_k: int):
        self.query = query
        return self.hits[:top_k]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        state_dir=tmp_path,
        vector_backend="exact",
        embedding_provider="hashing",
        embedding_model="hashing",
        embedding_base_url="",
        embedding_api_key="",
        chat_provider="ollama",
        chat_model="qwen2.5:7b-instruct",
        chat_base_url="http://localhost:11434/v1",
        chat_api_key="ollama",
    )


def _hit() -> SearchHit:
    return SearchHit(
        chunk=CodeChunk(
            id="chunk-1",
            relative_path="src/auth.py",
            language="python",
            symbol="refresh_token",
            kind="function",
            start_line=10,
            end_line=20,
            content="def refresh_token():\n    return retry_login()",
            content_hash="hash",
        ),
        score=1.0,
        lexical_rank=1,
        vector_rank=1,
    )


def _chat_response(answer: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": answer}}]},
        request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions"),
    )


def test_multiturn_answer_uses_history_for_retrieval_and_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = _Retriever([_hit()])
    answerer = RepositoryAnswerer(retriever, _settings(tmp_path))
    request: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        request.update(url=url, **kwargs)
        return _chat_response("It retries login [[src/auth.py:10-20]].")

    monkeypatch.setattr(httpx, "post", fake_post)
    history = (
        ConversationTurn("user", "How is the access token refreshed?"),
        ConversationTurn("assistant", "The refresh_token function handles it."),
    )

    result = answerer.ask(Path("repo"), "What does it call?", history=history, top_k=3)

    assert retriever.query is not None
    assert "refresh_token" in retriever.query
    assert "What does it call?" in retriever.query
    messages = request["json"]["messages"]
    assert request["json"]["max_tokens"] == 2048
    assert request["json"]["temperature"] == 0.1
    assert request["timeout"] == 180.0
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert messages[-1]["content"].rfind("Current question:") > messages[-1]["content"].rfind(
        "Current repository excerpts:"
    )
    assert "exact [[path:start-end]] marker" in messages[-1]["content"]
    assert result.grounded is True
    assert result.refusal_reason is None
    assert result.citation_audit is not None
    assert result.citation_audit.valid == ("src/auth.py:10-20",)


def test_answerer_accepts_explicit_completions_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = replace(
        _settings(tmp_path),
        chat_completions_url="http://127.0.0.1:8730/api/chat",
    )
    answerer = RepositoryAnswerer(_Retriever([_hit()]), settings)
    requested: list[str] = []

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        del kwargs
        requested.append(url)
        return _chat_response("It retries login [[src/auth.py:10-20]].")

    monkeypatch.setattr(httpx, "post", fake_post)
    result = answerer.answer_from_hits("What does it call?", [_hit()])

    assert result.grounded is True
    assert requested == ["http://127.0.0.1:8730/api/chat"]


def test_citation_map_prompt_lists_only_supplied_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = replace(_settings(tmp_path), answer_prompt_style="citation_map")
    answerer = RepositoryAnswerer(_Retriever([_hit()]), settings)
    request: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        request.update(kwargs)
        return _chat_response("It retries [[src/auth.py:10-20]].")

    monkeypatch.setattr(httpx, "post", fake_post)
    assert answerer.answer_from_hits("What happens?", [_hit()]).grounded
    content = request["json"]["messages"][-1]["content"]
    assert "Available citation markers:" in content
    assert "[[src/auth.py:10-20]]" in content
    assert "Place an exact citation marker immediately" in content


def test_compact_answer_limits_context_and_keeps_exact_citations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _hit()
    later = replace(first, chunk=replace(first.chunk, id="other", relative_path="src/other.py"))
    settings = replace(
        _settings(tmp_path), answer_prompt_style="compact", answer_context_max_chars=90
    )
    answerer = RepositoryAnswerer(_Retriever([first, later]), settings)
    request: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        request.update(kwargs)
        return _chat_response("It retries [[src/auth.py:10-20]].")

    monkeypatch.setattr(httpx, "post", fake_post)
    result = answerer.answer_from_hits("What happens?", [first, later])

    assert result.grounded is True
    assert result.hits == (first,)
    content = request["json"]["messages"][-1]["content"]
    assert "[[src/auth.py:10-20]]" in content
    assert "src/other.py" not in content
    assert "copy the exact condition" in content


@pytest.mark.parametrize(
    ("generated", "reason"),
    [
        ("It retries login.", "missing_citations"),
        ("It retries [[missing.py:1-3]].", "invalid_citations"),
    ],
)
def test_sync_answer_blocks_unverifiable_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    generated: str,
    reason: str,
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _chat_response(generated))

    result = answerer.answer_from_hits("How does refresh work?", [_hit()])

    assert result.answer == UNVERIFIED_ANSWER
    assert result.grounded is False
    assert result.refusal_reason == reason
    assert result.generated_answer == generated


def test_no_evidence_refuses_without_calling_chat_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answerer = RepositoryAnswerer(_Retriever([]), _settings(tmp_path))

    def unexpected_call(*args, **kwargs):
        raise AssertionError("chat provider should not be called without evidence")

    monkeypatch.setattr(httpx, "post", unexpected_call)
    result = answerer.ask(Path("repo"), "Where is the missing subsystem?")

    assert result.answer == NO_EVIDENCE_ANSWER
    assert result.grounded is False
    assert result.refusal_reason == "no_evidence"


def test_citation_to_retrieved_but_truncated_chunk_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _hit()
    large = replace(first, chunk=replace(first.chunk, content="x" * 40_000))
    second = replace(
        first,
        chunk=replace(
            first.chunk,
            id="chunk-2",
            relative_path="src/other.py",
            start_line=30,
            end_line=40,
            content="def other(): pass",
        ),
    )
    answerer = RepositoryAnswerer(_Retriever([large, second]), _settings(tmp_path))
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: _chat_response("It uses other [[src/other.py:30-40]]."),
    )

    result = answerer.answer_from_hits("What does it use?", [large, second])

    assert [hit.chunk.citation for hit in result.hits] == ["src/auth.py:10-20"]
    assert result.grounded is False
    assert result.refusal_reason == "invalid_citations"


def test_repairs_only_known_single_bracket_citations_outside_code() -> None:
    generated = (
        "A claim [src/auth.py:10-20]. Unknown [missing.py:1-2].\n```text\n[src/auth.py:10-20]\n```"
    )
    repaired = normalize_citation_markers(generated, [_hit()])
    assert "A claim [[src/auth.py:10-20]]." in repaired
    assert "Unknown [missing.py:1-2]." in repaired
    assert "```text\n[src/auth.py:10-20]\n```" in repaired


def test_single_bracket_marker_is_diagnosed_without_releasing_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: _chat_response("It retries [src/auth.py:10-20]."),
    )
    result = answerer.answer_from_hits("What happens?", [_hit()])
    assert result.grounded is False
    assert result.answer == UNVERIFIED_ANSWER
    assert result.generated_answer == "It retries [src/auth.py:10-20]."
    assert result.format_repairable is True


class _StreamResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_lines(self):
        chunks = (
            "It calls ",
            "retry_login ",
            "[[src/auth.py:10-20]].",
        )
        for chunk in chunks:
            yield "data: " + json.dumps({"choices": [{"delta": {"content": chunk}}]})
        yield "data: [DONE]"


def test_stream_marks_deltas_provisional_and_finishes_with_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))
    request: dict[str, object] = {}

    def fake_stream(method: str, url: str, **kwargs: object):
        request.update(method=method, url=url, **kwargs)
        return _StreamResponse()

    monkeypatch.setattr(httpx, "stream", fake_stream)
    events = list(answerer.stream_from_hits("What does it call?", [_hit()]))

    assert [event.event for event in events] == [
        "evidence",
        "delta",
        "delta",
        "delta",
        "done",
    ]
    assert all(event.data["provisional"] is True for event in events[1:4])
    assert request["json"]["stream"] is True
    assert events[-1].data["grounded"] is True
    assert events[-1].data["citation_audit"]["valid"] == ("src/auth.py:10-20",)


class _UncitedStreamResponse(_StreamResponse):
    def iter_lines(self):
        yield "data: " + json.dumps({"choices": [{"delta": {"content": "It retries login."}}]})
        yield "data: [DONE]"


def test_stream_done_replaces_uncited_generation_with_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))
    monkeypatch.setattr(
        httpx,
        "stream",
        lambda *args, **kwargs: _UncitedStreamResponse(),
    )

    events = list(answerer.stream_from_hits("What does it call?", [_hit()]))

    assert events[1].event == "delta"
    assert events[1].data["provisional"] is True
    assert events[-1].event == "done"
    assert events[-1].data["answer"] == UNVERIFIED_ANSWER
    assert events[-1].data["grounded"] is False
    assert events[-1].data["refusal_reason"] == "missing_citations"


def test_stream_preserves_evidence_when_chat_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))

    def time_out(*args, **kwargs):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx, "stream", time_out)
    evidence, error = service._stream_events(
        answerer.stream_from_hits("How does refresh work?", [_hit()]),
        started=service.perf_counter(),
        retrieval_ms=12.5,
    )

    assert evidence.startswith("event: evidence\n")
    assert "src/auth.py:10-20" in evidence
    assert '"retrieval_ms":12.5' in evidence
    assert error.startswith("event: error\n")
    assert '"code":"chat_timeout"' in error
    assert '"retryable":true' in error
    assert '"total_ms":' in error


def test_stream_reports_first_token_once_and_total_on_completion(monkeypatch) -> None:
    clock = iter((1.25, 1.75, 2.0))
    monkeypatch.setattr(service, "perf_counter", lambda: next(clock))
    events = (
        AnswerStreamEvent("evidence", {}),
        AnswerStreamEvent("delta", {"text": "first"}),
        AnswerStreamEvent("delta", {"text": "second"}),
        AnswerStreamEvent("done", {}),
    )

    evidence, first, later, done = service._stream_events(events, started=1.0, retrieval_ms=15.0)

    assert '"retrieval_ms":15.0' in evidence
    assert '"first_token_ms":250.0' in first
    assert '"first_token_ms"' not in later
    assert '"total_ms":750.0' in done
    evidence, done = service._stream_events((events[0], events[-1]), started=1.0, retrieval_ms=2)
    assert '"first_token_ms"' not in evidence + done
    assert '"total_ms":1000.0' in done


def test_service_serializes_sse_and_exposes_stream_route() -> None:
    rendered = service._sse(
        (
            AnswerStreamEvent("delta", {"text": "代码", "provisional": True}),
            AnswerStreamEvent("done", {"grounded": True}),
        )
    )

    assert "event: delta\n" in rendered
    assert 'data: {"text":"代码","provisional":true}' in rendered
    assert rendered.endswith("\n\n")
    assert "/ask/stream" in {route.path for route in service.app.routes}


@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_citation_inside_fenced_code_cannot_authorize_an_answer(
    tmp_path: Path,
    fence: str,
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))
    citation = _hit().chunk.citation
    code = f"{fence}python\n[[{citation}]]\n{fence}\n"
    assert answerer._guard_answer(code, [_hit()]).refusal_reason == "missing_citations"
    result = answerer._guard_answer(code + f"Source [[{citation}]]", [_hit()])
    assert result.grounded
    assert result.citation_audit.valid == (citation,)
    unclosed = f"{fence}python\n[[{citation}]]"
    assert answerer._guard_answer(unclosed, [_hit()]).refusal_reason == "missing_citations"


def test_direct_call_reproduces_receiver_and_streams_the_same_evidence(tmp_path: Path) -> None:
    settings = replace(_settings(tmp_path), direct_call_sites=True, chat_model="")
    source = _hit()
    hit = replace(
        source,
        scoped_call_rank=1,
        chunk=replace(
            source.chunk,
            symbol="CallbackContext.save_artifact",
            content=(
                "    async def save_artifact(self):\n"
                "        async def callback():\n"
                "            await self.save_artifact()\n"
                "        return await self._invocation_context.artifact_service.save_artifact()"
            ),
        ),
    )
    answerer = RepositoryAnswerer(_Retriever([hit]), settings)
    question = "Where does CallbackContext call save_artifact to store an artifact version?"
    answer = answerer.ask(tmp_path, question)
    assert answer.grounded and answer.method == "direct_call"
    assert "self._invocation_context.artifact_service.save_artifact" in answer.answer
    assert "self.save_artifact" not in answer.answer
    assert answer.citation_audit.valid == (hit.chunk.citation,)
    streamed = list(answerer.stream_from_hits(question, [hit]))
    assert [event.event for event in streamed] == ["evidence", "done"]
    assert streamed[-1].data["answer"] == answer.answer
    assert streamed[-1].data["method"] == "direct_call"


def test_direct_call_falls_back_for_missing_receiver_or_qualified_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = replace(_settings(tmp_path), direct_call_sites=True)
    source = _hit()
    hit = replace(source, scoped_call_rank=1)
    reply = f"Available excerpt [[{hit.chunk.citation}]]."
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _chat_response(reply))
    answerer = RepositoryAnswerer(_Retriever([hit]), settings)
    for question in (
        "Where does refresh_token call retry_login while rewinding all sessions?",
        "Where does refresh_token call other.retry_login?",
    ):
        assert answerer.ask(tmp_path, question).method == "model"


def test_citation_audit_allows_subrange_inside_supplied_chunk_and_rejects_out_of_bounds(
    tmp_path: Path,
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))
    contained = answerer._guard_answer(
        "It retries [[src/auth.py:12-18]] on line [[src/auth.py:15]].", [_hit()]
    )
    assert contained.grounded is True
    assert contained.citation_audit is not None
    assert contained.citation_audit.valid == ("src/auth.py:12-18", "src/auth.py:15")
    assert contained.citation_audit.invalid == ()

    out_of_bounds = answerer._guard_answer("See [[src/auth.py:8-18]].", [_hit()])
    assert out_of_bounds.grounded is False
    assert out_of_bounds.refusal_reason == "invalid_citations"


def test_stream_skips_empty_choices_usage_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))

    class _FakeStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"content":"Retries [[src/auth.py:10-20]]."}}]}'
            yield 'data: {"choices":[],"usage":{"total_tokens":12}}'
            yield "data: [DONE]"

    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: _FakeStream())
    events = list(answerer.stream_from_hits("How does it retry?", [_hit()]))
    assert events[-1].event == "done"
    assert events[-1].data["grounded"] is True


def test_stream_reports_reasoning_token_exhaustion_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from codeatlas.answering import ChatProviderError

    answerer = RepositoryAnswerer(_Retriever([_hit()]), _settings(tmp_path))

    class _TruncatedReasoningStream:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield 'data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}'
            yield 'data: {"choices":[{"delta":{},"finish_reason":"length"}]}'
            yield "data: [DONE]"

    monkeypatch.setattr(httpx, "stream", lambda *args, **kwargs: _TruncatedReasoningStream())
    with pytest.raises(ChatProviderError, match="exhausted max_tokens during reasoning"):
        list(answerer.stream_from_hits("How does it retry?", [_hit()]))


def test_topic_shift_does_not_pollute_retrieval_query_with_prior_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    retriever = _Retriever([_hit()])
    answerer = RepositoryAnswerer(retriever, _settings(tmp_path))
    monkeypatch.setattr(
        httpx,
        "post",
        lambda *args, **kwargs: _chat_response("MessagesEngine orchestrates [[src/auth.py:10-20]]."),
    )
    history = (
        ConversationTurn("user", "agent-runtime 的安全黑名单审计默认拦截哪些危险操作？"),
        ConversationTurn("assistant", "agent-runtime defaultSecurityBlacklist " * 120),
    )
    new_question = "context-engine 里的 MessagesEngine 是如何编排多个 Provider 和 Processor 的？"
    answerer.ask(Path("repo"), new_question, history=history, top_k=3)

    assert retriever.query == new_question
