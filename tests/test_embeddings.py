from __future__ import annotations

import math

import httpx
import pytest

from codeatlas import embeddings
from codeatlas.embeddings import (
    HashingEmbedder,
    OllamaEmbedder,
    OpenAICompatibleEmbedder,
    build_embedder,
)
from codeatlas.settings import Settings


def test_ollama_embedder_uses_native_batch_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    request: dict[str, object] = {}

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        request.update(url=url, **kwargs)
        return httpx.Response(
            200,
            json={"embeddings": [[3.0, 4.0], [0.0, 2.0]]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(embeddings, "_post_embedding", fake_post)
    embedder = OllamaEmbedder(base_url="http://localhost:11434/", model="bge-m3")

    vectors = embedder.embed(["登录认证", "refresh token"])

    assert request["url"] == "http://localhost:11434/api/embed"
    assert request["json"] == {
        "model": "bge-m3",
        "input": ["登录认证", "refresh token"],
    }
    assert vectors == [(0.6, 0.8), (0.0, 1.0)]
    assert embedder.identity == "ollama:http://localhost:11434:bge-m3"


def test_ollama_embedder_validates_response_count(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, **_: object) -> httpx.Response:
        return httpx.Response(
            200,
            json={"embeddings": [[1.0, 0.0]]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(embeddings, "_post_embedding", fake_post)
    embedder = OllamaEmbedder(base_url="http://localhost:11434", model="bge-m3")

    with pytest.raises(RuntimeError, match="expected 2 vectors"):
        embedder.embed(["one", "two"])


def test_ollama_embedder_reports_connection_remedy(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, **_: object) -> httpx.Response:
        raise httpx.ConnectError("offline", request=httpx.Request("POST", url))

    monkeypatch.setattr(embeddings, "_post_embedding", fake_post)
    embedder = OllamaEmbedder(base_url="http://localhost:11434", model="bge-m3")

    with pytest.raises(RuntimeError, match=r"ollama pull bge-m3"):
        embedder.embed(["hello"])


def test_loopback_embedders_reuse_the_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = []
    client_options = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[3, 4]]})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [3, 4]}]})

    client_class = httpx.Client

    def make_client(**kwargs):
        client_options.append(kwargs)
        return client_class(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(embeddings, "_loopback_client", None)
    monkeypatch.setattr(httpx, "Client", make_client)
    ollama = OllamaEmbedder(base_url="http://localhost:11434", model="bge-m3")
    cuda = OpenAICompatibleEmbedder(
        base_url="http://127.0.0.1:8765/v1", api_key="local", model="bge-m3"
    )
    assert ollama.embed(["one"]) == cuda.embed(["two"]) == [(0.6, 0.8)]
    assert len(client_options) == 1
    assert client_options[0]["trust_env"] is False
    assert "Authorization" not in requests[0].headers
    assert requests[1].headers["Authorization"] == "Bearer local"


def test_ollama_profile_has_local_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "CODEATLAS_EMBEDDING_MODEL",
        "CODEATLAS_EMBEDDING_BASE_URL",
        "CODEATLAS_EMBEDDING_API_KEY",
        "CODEATLAS_CHAT_MODEL",
        "CODEATLAS_CHAT_BASE_URL",
        "CODEATLAS_CHAT_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("CODEATLAS_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("CODEATLAS_CHAT_PROVIDER", "ollama")

    settings = Settings.from_env()
    embedder = build_embedder(settings)

    assert isinstance(embedder, OllamaEmbedder)
    assert settings.embedding_model == "bge-m3"
    assert settings.embedding_base_url == "http://localhost:11434"
    assert settings.chat_model == "qwen2.5:7b-instruct"
    assert settings.chat_base_url == "http://localhost:11434/v1"
    assert settings.chat_api_key == "ollama"


def test_hashing_embedder_still_remains_zero_configuration() -> None:
    vector = HashingEmbedder(dimensions=8).embed(["refresh token"])[0]
    assert len(vector) == 8
    assert math.isclose(sum(value * value for value in vector), 1.0)


def test_query_rewrite_settings_are_explicit_and_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CODEATLAS_QUERY_REWRITE_ENABLED", "true")
    monkeypatch.setenv("CODEATLAS_QUERY_REWRITE_MAX_QUERIES", "5")
    settings = Settings.from_env()

    assert settings.query_rewrite_enabled is True
    assert settings.query_rewrite_max_queries == 5

    monkeypatch.setenv("CODEATLAS_QUERY_REWRITE_ENABLED", "sometimes")
    with pytest.raises(ValueError, match="must be true or false"):
        Settings.from_env()


def test_retrieval_file_cap_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEATLAS_RETRIEVAL_MAX_CHUNKS_PER_FILE", "3")
    monkeypatch.setenv("CODEATLAS_RETRIEVAL_GRAPH_ENABLED", "false")
    assert Settings.from_env().retrieval_max_chunks_per_file == 3
    assert Settings.from_env().retrieval_graph_enabled is False


def test_chat_temperature_is_configurable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODEATLAS_CHAT_TEMPERATURE", "0")
    assert Settings.from_env().chat_temperature == 0.0


def test_openai_embedder_applies_optional_query_and_document_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from codeatlas.embeddings import OpenAICompatibleEmbedder, embed_documents, embed_queries

    seen: list[list[str]] = []

    def fake_post(url: str, **kwargs: object) -> httpx.Response:
        texts = kwargs["json"]["input"]
        seen.append(list(texts))
        return httpx.Response(
            200,
            json={"data": [{"index": i, "embedding": [1.0, 0.0]} for i in range(len(texts))]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr("codeatlas.embeddings._post_embedding", fake_post)
    emb = OpenAICompatibleEmbedder(
        base_url="http://127.0.0.1:8765/v1",
        api_key="local",
        model="multilingual-e5-small",
        query_prefix="query: ",
        document_prefix="passage: ",
    )
    embed_documents(emb, ["def foo(): pass"])
    embed_queries(emb, ["where is foo"])
    assert seen == [["passage: def foo(): pass"], ["query: where is foo"]]
    assert "q=query: " in emb.identity and "d=passage: " in emb.identity
