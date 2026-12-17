from __future__ import annotations

import atexit
import json
import re
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import httpx

from codeatlas.direct_calls import direct_call_evidence
from codeatlas.grounding import CitationAudit, audit_citations, markdown_lines
from codeatlas.models import SearchHit
from codeatlas.query_rewrite import Retriever
from codeatlas.settings import DEFAULT_ANSWER_CONTEXT_MAX_CHARS, Settings

_ORIGINAL_HTTPX_POST = httpx.post
_ORIGINAL_HTTPX_STREAM = httpx.stream
_loopback_chat_client: httpx.Client | None = None
_remote_chat_client: httpx.Client | None = None
_chat_client_lock = Lock()


def _get_chat_client(url: str) -> httpx.Client:
    global _loopback_chat_client, _remote_chat_client
    loopback = _is_loopback(url)
    with _chat_client_lock:
        if loopback:
            if _loopback_chat_client is None:
                _loopback_chat_client = httpx.Client(
                    trust_env=False,
                    cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
                )
                atexit.register(_loopback_chat_client.close)
            return _loopback_chat_client
        if _remote_chat_client is None:
            _remote_chat_client = httpx.Client(
                cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
            )
            atexit.register(_remote_chat_client.close)
        return _remote_chat_client


def _is_loopback(url: str) -> bool:
    return urlsplit(url).hostname in {"127.0.0.1", "::1", "localhost"}

NO_EVIDENCE_ANSWER = (
    "无法基于当前检索证据给出可靠回答。请确认仓库已经完成索引，并提供更具体的问题。"
)
UNVERIFIED_ANSWER = "模型生成的回答未通过代码引用校验，因此本次结果已被拦截。请缩小问题范围后重试。"


@dataclass(slots=True, frozen=True)
class ConversationTurn:
    role: str
    content: str


@dataclass(slots=True, frozen=True)
class AnswerResult:
    answer: str
    hits: tuple[SearchHit, ...]
    generated_answer: str = ""
    format_repairable: bool = False
    citation_audit: CitationAudit | None = None
    grounded: bool = True
    refusal_reason: str | None = None
    method: str = "model"


@dataclass(slots=True, frozen=True)
class AnswerStreamEvent:
    event: str
    data: dict[str, object]


class ChatProviderError(RuntimeError):
    pass


class ChatProviderTimeout(ChatProviderError):
    pass


SYSTEM_PROMPT = """You answer questions about a code repository using only the supplied excerpts.
Every factual claim about the code must cite one or more excerpt markers exactly as written.
For example: [[src/auth.py:10-42]]. If evidence is insufficient, say what is missing instead
of guessing. Explain behavior, data flow and failure cases precisely. For conditional logic
(if/else/return), verify which exact body executes under each condition—especially negated
checks such as `is False`, `is None`, or `not`—and state each exact condition paired inline
with its resulting setting or return value before summarizing. Do not invent files, symbols
or APIs. Conversation history may resolve references such as 'it' or 'that function', but it
is not evidence; only the current repository excerpts are evidence."""

_ONE_CALL_QUESTION = re.compile(
    r"^where (?:does|do) [`]?[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*[`]? "
    r"(?:call|invoke)\b[^?\n]+\??$",
    re.IGNORECASE,
)
_MULTIPLE_REQUESTS = re.compile(r"\b(?:and|or|then|also)\b|[;；]", re.IGNORECASE)
_SINGLE_CITATION = re.compile(r"(?<!\[)\[([^\[\]\n]+:\d+-\d+)\](?!\])")
_FOLLOWUP_REFERENCE = re.compile(
    r"(?:\b(?:it|its|they|them|their|this|that|these|those|above|previous|former|latter|same)\b"
    r"|(?:它|它们|这[个些段里次处]|那[个些段里次处]|上面|上述|前面|刚才|上一个|该函数|这个方法|这个类|该类|该模块))",
    re.IGNORECASE,
)
_EXPLICIT_CODE_ANCHOR = re.compile(
    r"(?:[A-Za-z_]\w*\.[A-Za-z_]\w*|[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+|"
    r"[a-z]+-[a-z0-9-]+|[A-Z][a-z]+[A-Z]\w*|[a-z]+_[a-z0-9_]+)"
)


def normalize_citation_markers(generated: str, hits: Sequence[SearchHit]) -> str:
    """Repair single-bracket syntax only for citations present in the LLM context."""
    allowed = {hit.chunk.citation for hit in hits}
    return "".join(
        _SINGLE_CITATION.sub(
            lambda match: f"[[{match.group(1)}]]" if match.group(1) in allowed else match.group(0),
            line,
        )
        if is_prose
        else line
        for line, is_prose in markdown_lines(generated)
    )


class RepositoryAnswerer:
    def __init__(self, retriever: Retriever, settings: Settings) -> None:
        self.retriever = retriever
        self.settings = settings

    def ask(
        self,
        repository: Path,
        question: str,
        *,
        history: Sequence[ConversationTurn] = (),
        top_k: int = 8,
    ) -> AnswerResult:
        normalized_history = self._history(history)
        hits = self.retrieve(
            repository,
            question,
            history=normalized_history,
            top_k=top_k,
        )
        return self.answer_from_hits(question, hits, history=normalized_history)

    def retrieve(
        self,
        repository: Path,
        question: str,
        *,
        history: Sequence[ConversationTurn] = (),
        top_k: int = 8,
    ) -> list[SearchHit]:
        normalized_history = self._history(history)
        retrieval_query = self._retrieval_query(question, normalized_history)
        return self.retriever.search(repository, retrieval_query, top_k=top_k)

    def answer_from_hits(
        self,
        question: str,
        hits: list[SearchHit],
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> AnswerResult:
        if not hits:
            return self._guard_answer("", hits, forced_reason="no_evidence")
        direct = self._direct_call_answer(question, hits)
        if direct is not None:
            return direct
        context_hits = self.select_context(question, hits)
        self._validate_provider()
        messages = self._messages(question, context_hits, self._history(history))
        try:
            post_fn = (
                _get_chat_client(self.settings.resolved_chat_completions_url).post
                if httpx.post is _ORIGINAL_HTTPX_POST
                else httpx.post
            )
            response = post_fn(
                self.settings.resolved_chat_completions_url,
                headers={"Authorization": f"Bearer {self.settings.chat_api_key}"},
                json={
                    "model": self.settings.chat_model,
                    "temperature": self.settings.chat_temperature,
                    "max_tokens": self.settings.chat_max_tokens,
                    "messages": messages,
                },
                timeout=self.settings.chat_timeout_seconds,
            )
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
        except httpx.HTTPError as error:
            raise ChatProviderError(f"Chat provider request failed: {error}") from error
        except (KeyError, TypeError, ValueError) as error:
            raise ChatProviderError("Chat provider returned an invalid response") from error
        return self._guard_answer(str(answer), context_hits)

    def stream_from_hits(
        self,
        question: str,
        hits: list[SearchHit],
        *,
        history: Sequence[ConversationTurn] = (),
    ) -> Iterator[AnswerStreamEvent]:
        direct = self._direct_call_answer(question, hits)
        context_hits = list(direct.hits) if direct else self.select_context(question, hits)
        evidence = [hit.chunk.citation for hit in context_hits]
        yield AnswerStreamEvent("evidence", {"citations": evidence})
        if direct is not None:
            yield AnswerStreamEvent("done", self._result_data(direct))
            return
        if not hits:
            result = self._guard_answer("", hits, forced_reason="no_evidence")
            yield AnswerStreamEvent("done", self._result_data(result))
            return

        self._validate_provider()
        messages = self._messages(question, context_hits, self._history(history))
        parts: list[str] = []
        saw_reasoning = False
        finish_reason: str | None = None
        try:
            stream_fn = (
                _get_chat_client(self.settings.resolved_chat_completions_url).stream
                if httpx.stream is _ORIGINAL_HTTPX_STREAM
                else httpx.stream
            )
            with stream_fn(
                "POST",
                self.settings.resolved_chat_completions_url,
                headers={"Authorization": f"Bearer {self.settings.chat_api_key}"},
                json={
                    "model": self.settings.chat_model,
                    "temperature": self.settings.chat_temperature,
                    "max_tokens": self.settings.chat_max_tokens,
                    "messages": messages,
                    "stream": True,
                },
                timeout=self.settings.chat_timeout_seconds,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    payload = json.loads(data)
                    choices = payload.get("choices") or []
                    if not choices:
                        continue
                    if choices[0].get("finish_reason"):
                        finish_reason = str(choices[0]["finish_reason"])
                    delta_obj = choices[0].get("delta") or {}
                    if delta_obj.get("reasoning_content"):
                        saw_reasoning = True
                    delta = delta_obj.get("content")
                    if delta:
                        text = str(delta)
                        parts.append(text)
                        yield AnswerStreamEvent(
                            "delta",
                            {"text": text, "provisional": True},
                        )
        except httpx.TimeoutException as error:
            raise ChatProviderTimeout("The chat model timed out during generation.") from error
        except httpx.HTTPError as error:
            raise ChatProviderError(f"Chat provider stream failed: {error}") from error
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            raise ChatProviderError("Chat provider returned an invalid stream") from error

        if not parts and saw_reasoning and finish_reason == "length":
            raise ChatProviderError(
                "Chat model exhausted max_tokens during reasoning before emitting an answer; "
                "increase CODEATLAS_CHAT_MAX_TOKENS."
            )

        result = self._guard_answer("".join(parts), context_hits)
        yield AnswerStreamEvent("done", self._result_data(result))

    def _direct_call_answer(self, question: str, hits: list[SearchHit]) -> AnswerResult | None:
        evidence = self._direct_evidence(question, hits)
        if not evidence:
            return None
        lines = [
            f"- `{caller}` calls `{callee}` [[{hit.chunk.citation}]]."
            for hit, caller, callee in evidence
        ]
        cited_hits = list(dict.fromkeys(hit for hit, _, _ in evidence))
        return self._guard_answer("\n".join(lines), cited_hits, method="direct_call")

    def _direct_evidence(
        self, question: str, hits: Sequence[SearchHit]
    ) -> list[tuple[SearchHit, str, str]]:
        if not getattr(self.settings, "direct_call_sites", False):
            return []
        return direct_call_evidence(question, hits)

    def _validate_provider(self) -> None:
        if self.settings.chat_provider not in {"openai", "ollama"}:
            raise ValueError(f"Unsupported chat provider: {self.settings.chat_provider}")
        if not self.settings.chat_model or not self.settings.chat_api_key:
            raise ValueError(
                "Configure CODEATLAS_CHAT_MODEL and CODEATLAS_CHAT_API_KEY before using ask, "
                "or set CODEATLAS_CHAT_PROVIDER=ollama"
            )
        if not 0 <= self.settings.chat_temperature <= 2:
            raise ValueError("CODEATLAS_CHAT_TEMPERATURE must be between 0 and 2")
        if self.settings.answer_prompt_style not in {"baseline", "citation_map", "compact"}:
            raise ValueError(
                "CODEATLAS_ANSWER_PROMPT_STYLE must be baseline, citation_map or compact"
            )

    def _guard_answer(
        self,
        generated: str,
        hits: Sequence[SearchHit],
        *,
        forced_reason: str | None = None,
        method: str = "model",
    ) -> AnswerResult:
        audit = audit_citations(generated, hits)
        repaired = normalize_citation_markers(generated, hits)
        repairable = (
            not audit.grounded
            and repaired != generated
            and audit_citations(repaired, hits).grounded
        )
        reason = forced_reason
        if reason is None and not audit.cited:
            reason = "missing_citations"
        if reason is None and audit.invalid:
            reason = "invalid_citations"
        grounded = reason is None and audit.grounded
        return AnswerResult(
            answer=(
                generated
                if grounded
                else (NO_EVIDENCE_ANSWER if reason == "no_evidence" else UNVERIFIED_ANSWER)
            ),
            hits=tuple(hits),
            generated_answer=generated,
            format_repairable=repairable,
            citation_audit=audit,
            grounded=grounded,
            refusal_reason=reason,
            method=method,
        )

    def _messages(
        self,
        question: str,
        hits: list[SearchHit],
        history: Sequence[ConversationTurn],
    ) -> list[dict[str, str]]:
        if self.settings.answer_prompt_style == "citation_map":
            markers = ", ".join(f"[[{hit.chunk.citation}]]" for hit in hits)
            instruction = (
                f"Available citation markers:\n{markers}\n\n"
                "Answer only the current question. Keep the answer concise. "
                "Place an exact citation marker immediately after every code claim. "
                "If the excerpts do not support an answer, say what evidence is missing."
            )
        elif self.settings.answer_prompt_style == "compact":
            instruction = (
                "Answer in the question's language, in at most four short bullets. "
                "Use the exact [[path:start-end]] markers after the claims they support. "
                "For repository overviews, summarize the runtime implementation. "
                "Examples and tests may illustrate one case, never establish the default flow. "
                "For conditional behavior, copy the exact condition and pair it inline with "
                "the exact action executed in its body (for example: `if <cond>` -> `<action>`; "
                "`else` -> `<action>`), without flipping negated flags like `is False` or `not`. "
                "If only a test or example is shown, say which behavior still lacks "
                "implementation evidence. Say what is missing when excerpts are insufficient. "
                "Avoid multi-line fenced code blocks; keep inline code expressions exact."
            )
        else:
            instruction = (
                "Answer only the current question. Cite every code claim with the exact "
                "[[path:start-end]] marker shown above."
            )
        focused = self._uses_focused_context(question, hits)
        if focused:
            instruction += (
                " Identify the caller method and the direct call visible in the excerpt."
                " Keep the response to the call site. If the requested call is unclear,"
                " state what is missing instead of substituting a different method."
            )
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend({"role": turn.role, "content": turn.content} for turn in history)
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Current repository excerpts:\n{self._context(hits, show_symbols=focused)}\n\n"
                    f"Current question:\n{question}\n\n"
                    f"{instruction}"
                ),
            }
        )
        return messages

    @staticmethod
    def _history(
        history: Sequence[ConversationTurn],
        *,
        max_turns: int = 12,
        max_chars: int = 12_000,
    ) -> tuple[ConversationTurn, ...]:
        selected: list[ConversationTurn] = []
        used = 0
        for turn in reversed(history[-max_turns:]):
            if turn.role not in {"user", "assistant"}:
                raise ValueError(f"Unsupported conversation role: {turn.role}")
            content = turn.content.strip()
            if not content:
                continue
            remaining = max_chars - used
            if remaining <= 0:
                break
            content = content[-remaining:]
            selected.append(ConversationTurn(role=turn.role, content=content))
            used += len(content)
        return tuple(reversed(selected))

    @staticmethod
    def _retrieval_query(
        question: str,
        history: Sequence[ConversationTurn],
        *,
        max_chars: int = 800,
    ) -> str:
        cleaned = question.strip()
        if not history:
            return cleaned[-max_chars:]
        has_followup_ref = bool(_FOLLOWUP_REFERENCE.search(cleaned))
        has_explicit_anchor = bool(_EXPLICIT_CODE_ANCHOR.search(cleaned))
        # Self-contained topic shifts (e.g. asking about a new module/symbol without
        # pronouns/deictic references) should not be drowned out by long prior answers.
        if not has_followup_ref and (has_explicit_anchor or len(cleaned) >= 18):
            return cleaned[-max_chars:]
        # Genuine follow-up: include concise recent turns without letting a multi-KB
        # assistant answer overwhelm the current question in BM25 / embedding search.
        snippets: list[str] = []
        for turn in history[-2:]:
            limit = 240 if turn.role == "user" else 320
            snippets.append(f"{turn.role}: {turn.content[:limit]}")
        context = "\n".join(snippets)
        query = f"{context}\nuser: {cleaned}" if context else cleaned
        return query[-max_chars:]

    @staticmethod
    def _result_data(result: AnswerResult) -> dict[str, object]:
        return {
            "answer": result.answer,
            "grounded": result.grounded,
            "refusal_reason": result.refusal_reason,
            "method": result.method,
            "citation_audit": (
                asdict(result.citation_audit) if result.citation_audit is not None else None
            ),
        }

    def select_context(self, question: str, hits: Sequence[SearchHit]) -> list[SearchHit]:
        evidence = self._direct_evidence(question, hits)
        if evidence:
            return list(dict.fromkeys(hit for hit, _, _ in evidence))
        if self._uses_focused_context(question, hits):
            scoped = [hit for hit in hits if hit.scoped_call_rank is not None]
            scoped.sort(key=lambda hit: hit.scoped_call_rank)
            hits = scoped[:3]
        budget = getattr(
            self.settings, "answer_context_max_chars", DEFAULT_ANSWER_CONTEXT_MAX_CHARS
        )
        if budget == DEFAULT_ANSWER_CONTEXT_MAX_CHARS:
            return self.context_hits(hits)
        return self.context_hits(hits, max_chars=budget)

    def _uses_focused_context(self, question: str, hits: Sequence[SearchHit]) -> bool:
        question = question.strip()
        return (
            getattr(self.settings, "focus_call_sites", False)
            and len(question) <= 240
            and bool(_ONE_CALL_QUESTION.fullmatch(question))
            and not _MULTIPLE_REQUESTS.search(question)
            and any(hit.scoped_call_rank == 1 for hit in hits)
        )

    @staticmethod
    def context_hits(
        hits: Sequence[SearchHit], *, max_chars: int = DEFAULT_ANSWER_CONTEXT_MAX_CHARS
    ) -> list[SearchHit]:
        selected: list[SearchHit] = []
        used = 0
        for hit in hits:
            marker = f"[[{hit.chunk.citation}]]"
            section = f"{marker}\n{hit.chunk.content}\n"
            if selected and used + len(section) > max_chars:
                break
            selected.append(hit)
            used += len(section)
        return selected

    @staticmethod
    def _context(hits: Sequence[SearchHit], *, show_symbols: bool = False) -> str:
        excerpts = []
        for hit in hits:
            symbol = f"Indexed symbol: {hit.chunk.symbol}\n" if show_symbols else ""
            excerpts.append(f"[[{hit.chunk.citation}]]\n{symbol}{hit.chunk.content}\n")
        return "\n".join(excerpts)
