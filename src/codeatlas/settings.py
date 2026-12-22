from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ANSWER_CONTEXT_MAX_CHARS = 40_000


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


@dataclass(slots=True, frozen=True)
class Settings:
    state_dir: Path
    vector_backend: str
    embedding_provider: str
    embedding_model: str
    embedding_base_url: str
    embedding_api_key: str
    chat_provider: str
    chat_model: str
    chat_base_url: str
    chat_api_key: str
    embedding_query_prefix: str = ""
    embedding_document_prefix: str = ""
    chat_completions_url: str = ""
    chat_timeout_seconds: float = 180.0
    chat_max_tokens: int = 2048
    chat_temperature: float = 0.1
    answer_prompt_style: str = "baseline"
    focus_call_sites: bool = False
    direct_call_sites: bool = False
    query_rewrite_enabled: bool = False
    query_rewrite_max_queries: int = 4
    query_rewrite_timeout_seconds: float = 60.0
    query_rewrite_max_tokens: int = 256
    query_rewrite_rrf_k: int = 60
    query_rewrite_candidate_multiplier: int = 2
    retrieval_max_chunks_per_file: int = 2
    retrieval_graph_enabled: bool = True
    adaptive_retrieval_enabled: bool = False
    exact_navigation_enabled: bool = False
    call_source_rerank_enabled: bool = False
    scoped_calls_enabled: bool = False
    focused_evidence_enabled: bool = False
    lexical_module_anchor_enabled: bool = False
    answer_context_max_chars: int = DEFAULT_ANSWER_CONTEXT_MAX_CHARS

    def __post_init__(self) -> None:
        if self.answer_context_max_chars < 1:
            raise ValueError("CODEATLAS_ANSWER_CONTEXT_MAX_CHARS must be positive")

    @property
    def database_path(self) -> Path:
        return self.state_dir / "codeatlas.db"

    @property
    def resolved_chat_completions_url(self) -> str:
        if self.chat_completions_url:
            return self.chat_completions_url
        return f"{self.chat_base_url.rstrip('/')}/chat/completions"

    @classmethod
    def from_env(cls) -> Settings:
        embedding_provider = os.getenv("CODEATLAS_EMBEDDING_PROVIDER", "hashing").lower()
        chat_provider = os.getenv("CODEATLAS_CHAT_PROVIDER", "openai").lower()
        local_embeddings = embedding_provider == "ollama"
        local_chat = chat_provider == "ollama"
        return cls(
            state_dir=Path(os.getenv("CODEATLAS_STATE_DIR", ".codeatlas")).resolve(),
            vector_backend=os.getenv("CODEATLAS_VECTOR_BACKEND", "usearch").lower(),
            embedding_provider=embedding_provider,
            embedding_model=os.getenv(
                "CODEATLAS_EMBEDDING_MODEL",
                "bge-m3" if local_embeddings else "text-embedding-3-small",
            ),
            embedding_base_url=os.getenv(
                "CODEATLAS_EMBEDDING_BASE_URL",
                "http://localhost:11434" if local_embeddings else "https://api.openai.com/v1",
            ),
            embedding_api_key=os.getenv("CODEATLAS_EMBEDDING_API_KEY", ""),
            embedding_query_prefix=os.getenv("CODEATLAS_EMBEDDING_QUERY_PREFIX", ""),
            embedding_document_prefix=os.getenv("CODEATLAS_EMBEDDING_DOCUMENT_PREFIX", ""),
            chat_provider=chat_provider,
            chat_model=os.getenv(
                "CODEATLAS_CHAT_MODEL", "qwen2.5:7b-instruct" if local_chat else ""
            ),
            chat_base_url=os.getenv(
                "CODEATLAS_CHAT_BASE_URL",
                "http://localhost:11434/v1" if local_chat else "https://api.openai.com/v1",
            ),
            chat_api_key=os.getenv(
                "CODEATLAS_CHAT_API_KEY", "ollama" if local_chat else ""
            ),
            chat_completions_url=os.getenv("CODEATLAS_CHAT_COMPLETIONS_URL", ""),
            chat_timeout_seconds=float(
                os.getenv("CODEATLAS_CHAT_TIMEOUT_SECONDS", "180")
            ),
            chat_max_tokens=int(os.getenv("CODEATLAS_CHAT_MAX_TOKENS", "2048")),
            chat_temperature=float(os.getenv("CODEATLAS_CHAT_TEMPERATURE", "0.1")),
            answer_prompt_style=os.getenv("CODEATLAS_ANSWER_PROMPT_STYLE", "baseline").lower(),
            focus_call_sites=_env_bool("CODEATLAS_FOCUS_CALL_SITES"),
            direct_call_sites=_env_bool("CODEATLAS_DIRECT_CALL_SITES"),
            query_rewrite_enabled=_env_bool("CODEATLAS_QUERY_REWRITE_ENABLED"),
            query_rewrite_max_queries=int(
                os.getenv("CODEATLAS_QUERY_REWRITE_MAX_QUERIES", "4")
            ),
            query_rewrite_timeout_seconds=float(
                os.getenv("CODEATLAS_QUERY_REWRITE_TIMEOUT_SECONDS", "60")
            ),
            query_rewrite_max_tokens=int(
                os.getenv("CODEATLAS_QUERY_REWRITE_MAX_TOKENS", "256")
            ),
            query_rewrite_rrf_k=int(
                os.getenv("CODEATLAS_QUERY_REWRITE_RRF_K", "60")
            ),
            query_rewrite_candidate_multiplier=int(
                os.getenv("CODEATLAS_QUERY_REWRITE_CANDIDATE_MULTIPLIER", "2")
            ),
            retrieval_max_chunks_per_file=int(
                os.getenv("CODEATLAS_RETRIEVAL_MAX_CHUNKS_PER_FILE", "2")
            ),
            retrieval_graph_enabled=_env_bool("CODEATLAS_RETRIEVAL_GRAPH_ENABLED", True),
            adaptive_retrieval_enabled=_env_bool("CODEATLAS_ADAPTIVE_RETRIEVAL_ENABLED"),
            exact_navigation_enabled=_env_bool("CODEATLAS_EXACT_NAVIGATION_ENABLED"),
            call_source_rerank_enabled=_env_bool("CODEATLAS_CALL_SOURCE_RERANK_ENABLED"),
            scoped_calls_enabled=_env_bool("CODEATLAS_SCOPED_CALLS_ENABLED"),
            focused_evidence_enabled=_env_bool("CODEATLAS_FOCUSED_EVIDENCE_ENABLED"),
            lexical_module_anchor_enabled=_env_bool("CODEATLAS_LEXICAL_MODULE_ANCHOR_ENABLED"),
            answer_context_max_chars=int(
                os.getenv(
                    "CODEATLAS_ANSWER_CONTEXT_MAX_CHARS", str(DEFAULT_ANSWER_CONTEXT_MAX_CHARS)
                )
            ),
        )

