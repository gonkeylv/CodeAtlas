from __future__ import annotations

import atexit
import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from http.cookiejar import CookieJar, DefaultCookiePolicy
from threading import Lock
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from codeatlas.settings import Settings
from codeatlas.text import code_tokens

_loopback_client: httpx.Client | None = None
_loopback_lock = Lock()


def _post_embedding(url: str, **kwargs: object) -> httpx.Response:
    if urlsplit(url).hostname not in {"127.0.0.1", "::1", "localhost"}:
        return httpx.post(url, **kwargs)

    # Web handlers build their own runtime. Local requests share a process-owned
    # pool so repeated HTTP calls also reuse connections across those runtimes.
    global _loopback_client
    with _loopback_lock:
        if _loopback_client is None:
            _loopback_client = httpx.Client(
                trust_env=False,
                cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
            )
            atexit.register(_loopback_client.close)
        client = _loopback_client
    return client.post(url, **kwargs)


class Embedder(Protocol):
    @property
    def identity(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]: ...


def embed_documents(embedder: Embedder, texts: Sequence[str]) -> list[tuple[float, ...]]:
    fn = getattr(embedder, "embed_documents", None)
    if callable(fn):
        return fn(texts)
    return embedder.embed(texts)


def embed_queries(embedder: Embedder, texts: Sequence[str]) -> list[tuple[float, ...]]:
    fn = getattr(embedder, "embed_queries", None)
    if callable(fn):
        return fn(texts)
    return embedder.embed(texts)


def normalize(vector: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return tuple(float(value) for value in vector)
    return tuple(float(value) / norm for value in vector)


class HashingEmbedder:
    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    @property
    def identity(self) -> str:
        return f"hashing-v1-{self.dimensions}"

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        output: list[tuple[float, ...]] = []
        for text in texts:
            counts = Counter(code_tokens(text))
            vector = [0.0] * self.dimensions
            for token, count in counts.items():
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
                index = int.from_bytes(digest[:8], "little") % self.dimensions
                sign = 1.0 if digest[8] & 1 else -1.0
                vector[index] += sign * (1.0 + math.log(count))
            output.append(normalize(vector))
        return output


class OpenAICompatibleEmbedder:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        query_prefix: str = "",
        document_prefix: str = "",
    ) -> None:
        if not api_key:
            raise ValueError("CODEATLAS_EMBEDDING_API_KEY is required for openai embeddings")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix

    @property
    def identity(self) -> str:
        base = f"openai:{self.base_url}:{self.model}"
        if self.query_prefix or self.document_prefix:
            return f"{base}:q={self.query_prefix}:d={self.document_prefix}"
        return base

    def embed_documents(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if self.document_prefix:
            return self.embed([self.document_prefix + text for text in texts])
        return self.embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if self.query_prefix:
            return self.embed([self.query_prefix + text for text in texts])
        return self.embed(texts)

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        response = _post_embedding(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": list(texts)},
            timeout=120,
        )
        response.raise_for_status()
        payload = response.json()
        ordered = sorted(payload["data"], key=lambda item: item["index"])
        return [normalize(item["embedding"]) for item in ordered]


class OllamaEmbedder:
    def __init__(self, *, base_url: str, model: str) -> None:
        if not model:
            raise ValueError("CODEATLAS_EMBEDDING_MODEL is required for ollama embeddings")
        self.base_url = base_url.rstrip("/")
        self.model = model

    @property
    def identity(self) -> str:
        return f"ollama:{self.base_url}:{self.model}"

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        if not texts:
            return []
        try:
            response = _post_embedding(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": list(texts)},
                timeout=300,
            )
            response.raise_for_status()
        except httpx.RequestError as error:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base_url}. Start Ollama and run "
                f"`ollama pull {self.model}` first."
            ) from error
        except httpx.HTTPStatusError as error:
            detail = error.response.text.strip()
            raise RuntimeError(
                f"Ollama embedding request failed ({error.response.status_code}): {detail}"
            ) from error

        payload = response.json()
        vectors = payload.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise RuntimeError(
                "Ollama returned an invalid embedding response: expected "
                f"{len(texts)} vectors"
            )
        if any(not isinstance(vector, list) or not vector for vector in vectors):
            raise RuntimeError("Ollama returned an empty or invalid embedding vector")
        return [normalize(vector) for vector in vectors]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hashing":
        return HashingEmbedder()
    if settings.embedding_provider == "openai":
        return OpenAICompatibleEmbedder(
            base_url=settings.embedding_base_url,
            api_key=settings.embedding_api_key,
            model=settings.embedding_model,
            query_prefix=settings.embedding_query_prefix,
            document_prefix=settings.embedding_document_prefix,
        )
    if settings.embedding_provider == "ollama":
        return OllamaEmbedder(
            base_url=settings.embedding_base_url,
            model=settings.embedding_model,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")

