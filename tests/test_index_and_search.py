from collections.abc import Sequence
from pathlib import Path
from threading import Event

from codeatlas.ann import PersistentVectorIndex
from codeatlas.embeddings import HashingEmbedder
from codeatlas.indexer import RepositoryIndexer
from codeatlas.models import CodeChunk
from codeatlas.retrieval import HybridRetriever
from codeatlas.storage import Storage


class CountingEmbedder:
    def __init__(self) -> None:
        self.delegate = HashingEmbedder()
        self.calls = 0

    @property
    def identity(self) -> str:
        return self.delegate.identity

    def embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        self.calls += 1
        return self.delegate.embed(texts)


def test_index_search_and_incremental_update(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    auth = repository / "auth.py"
    auth.write_text(
        "def refresh_access_token(refresh_token: str):\n"
        "    \"\"\"Retry authentication using a refresh token.\"\"\"\n"
        "    return request_new_access_token(refresh_token)\n",
        encoding="utf-8",
    )
    (repository / "billing.py").write_text(
        "def calculate_invoice_total(items):\n    return sum(item.price for item in items)\n",
        encoding="utf-8",
    )

    storage = Storage(tmp_path / "state" / "index.db")
    embedder = HashingEmbedder()
    indexer = RepositoryIndexer(storage, embedder)
    retriever = HybridRetriever(storage, embedder)

    first = indexer.index(repository)
    assert first.added_files == 2
    assert first.indexed_chunks == 2
    hits = retriever.search(repository, "retry authentication refresh token", top_k=2)
    assert hits[0].chunk.relative_path == "auth.py"

    second = indexer.index(repository)
    assert second.unchanged_files == 2
    assert second.indexed_chunks == 0

    auth.write_text(
        "def rotate_session_secret(session_id: str):\n"
        "    \"\"\"Rotate the secret after a suspected credential leak.\"\"\"\n"
        "    return save_new_secret(session_id)\n",
        encoding="utf-8",
    )
    third = indexer.index(repository)
    assert third.changed_files == 1
    hits = retriever.search(repository, "rotate secret credential leak", top_k=2)
    assert hits[0].chunk.symbol == "rotate_session_secret"


def test_deleted_files_are_removed(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    obsolete = repository / "obsolete.py"
    obsolete.write_text("def legacy_parser():\n    return 'old format'\n", encoding="utf-8")
    storage = Storage(tmp_path / "index.db")
    embedder = HashingEmbedder()
    indexer = RepositoryIndexer(storage, embedder)
    retriever = HybridRetriever(storage, embedder)

    indexer.index(repository)
    obsolete.unlink()
    stats = indexer.index(repository)
    assert stats.deleted_files == 1
    assert retriever.search(repository, "legacy parser old format", top_k=5) == []


def test_symbol_graph_links_callers_and_callees(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "controller.py").write_text(
        "from auth import refresh_access_token\n\n"
        "def handle_login(request):\n"
        "    return refresh_access_token(request.refresh_token)\n",
        encoding="utf-8",
    )
    (repository / "auth.py").write_text(
        "def refresh_access_token(token):\n"
        "    return issue_new_credentials(token)\n\n"
        "def issue_new_credentials(token):\n"
        "    return {'access_token': token}\n",
        encoding="utf-8",
    )
    storage = Storage(tmp_path / "index.db")
    embedder = HashingEmbedder()
    indexer = RepositoryIndexer(storage, embedder)
    indexer.index(repository)

    repository_id = storage.repository_id(str(repository.resolve()))
    controller = next(
        chunk
        for chunk in storage.all_chunks(repository_id)
        if chunk.symbol == "handle_login"
    )
    neighbors = storage.graph_neighbors(repository_id, [controller.id], limit=10)
    assert any(chunk.symbol == "refresh_access_token" for chunk in neighbors)
    symbols, edges = storage.graph_counts(repository_id)
    assert symbols == 3
    assert edges >= 2
    assert storage.language_counts(repository_id) == {"python": 2}


def test_index_version_change_forces_rebuild(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "main.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    database = tmp_path / "index.db"
    embedder = HashingEmbedder()
    storage = Storage(database)
    indexer = RepositoryIndexer(storage, embedder)
    first = indexer.index(repository)
    assert first.added_files == 1

    with storage.connect() as connection:
        connection.execute("UPDATE repositories SET index_version = 1")

    reopened = Storage(database)
    rebuilt = RepositoryIndexer(reopened, embedder).index(repository)
    assert rebuilt.added_files == 1
    assert rebuilt.unchanged_files == 0


def test_indexer_persists_ann_and_retriever_uses_it(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "cache.py").write_text(
        "def invalidate_distributed_cache(key):\n    return publish_eviction(key)\n",
        encoding="utf-8",
    )
    storage = Storage(tmp_path / "index.db")
    embedder = HashingEmbedder()
    vectors = PersistentVectorIndex(tmp_path / "vectors")
    indexer = RepositoryIndexer(storage, embedder, vector_index=vectors)
    stats = indexer.index(repository)
    assert stats.vector_index_added == stats.indexed_chunks

    retriever = HybridRetriever(storage, embedder, vector_index=vectors)
    hits = retriever.search(repository, "distributed cache eviction", top_k=3)
    assert hits[0].chunk.relative_path == "cache.py"


def test_ablation_modes_skip_disabled_retrieval_work(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def refresh_token():\n    return retry_authentication()\n",
        encoding="utf-8",
    )
    storage = Storage(tmp_path / "index.db")
    RepositoryIndexer(storage, HashingEmbedder()).index(repository)
    embedder = CountingEmbedder()

    bm25 = HybridRetriever(
        storage,
        embedder,
        enable_vector=False,
        enable_graph=False,
    )
    lexical_hits = bm25.search(repository, "refresh token", top_k=1)
    assert embedder.calls == 0
    assert lexical_hits[0].lexical_rank == 1
    assert lexical_hits[0].vector_rank is None

    vector = HybridRetriever(
        storage,
        embedder,
        enable_lexical=False,
        enable_graph=False,
    )
    vector_hits = vector.search(repository, "refresh token", top_k=1)
    assert embedder.calls == 1
    assert vector_hits[0].lexical_rank is None
    assert vector_hits[0].vector_rank == 1


def test_multi_query_search_batches_embeddings(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "auth.py").write_text(
        "def refresh_token():\n    return retry_authentication()\n",
        encoding="utf-8",
    )
    storage = Storage(tmp_path / "index.db")
    RepositoryIndexer(storage, HashingEmbedder()).index(repository)
    embedder = CountingEmbedder()
    retriever = HybridRetriever(storage, embedder, enable_graph=False)

    results = retriever.search_many(
        repository,
        ("refresh token", "authentication retry"),
        top_k=1,
    )

    assert embedder.calls == 1
    assert len(results) == 2
    assert all(hits[0].chunk.relative_path == "auth.py" for hits in results)


def test_file_diversity_preserves_other_files_in_top_k(tmp_path: Path) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    storage = Storage(tmp_path / "index.db")
    repository_id = storage.ensure_repository(str(repository.resolve()), "hashing-v1-384")
    chunks = [
        CodeChunk(
            id=f"{number + 1:064x}",
            relative_path="one.py" if number < 4 else "two.py",
            language="python",
            symbol=f"match_{number}",
            kind="function",
            start_line=number + 1,
            end_line=number + 1,
            content="matching code",
            content_hash=str(number),
        )
        for number in range(5)
    ]
    storage.replace_file(
        repository_id=repository_id,
        relative_path="one.py",
        language="python",
        content_hash="one",
        size_bytes=100,
        chunks=chunks[:4],
    )
    storage.replace_file(
        repository_id=repository_id,
        relative_path="two.py",
        language="python",
        content_hash="two",
        size_bytes=100,
        chunks=chunks[4:],
    )
    retriever = HybridRetriever(
        storage,
        HashingEmbedder(),
        enable_vector=False,
        enable_graph=False,
        max_chunks_per_file=2,
    )

    hits = retriever.search(repository, "matching", top_k=3)

    assert [hit.chunk.relative_path for hit in hits] == [
        "one.py",
        "one.py",
        "two.py",
    ]


def test_lexical_search_overlaps_query_embedding(tmp_path: Path, monkeypatch) -> None:
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "a.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    storage = Storage(tmp_path / "index.db")
    RepositoryIndexer(storage, HashingEmbedder()).index(repository)
    lexical_started = Event()
    original_lexical = storage.lexical_search

    def lexical_search(*args, **kwargs):
        lexical_started.set()
        return original_lexical(*args, **kwargs)

    class ConcurrentEmbedder:
        def embed(self, texts):
            assert lexical_started.wait(timeout=2)
            return HashingEmbedder().embed(texts)

    monkeypatch.setattr(storage, "lexical_search", lexical_search)
    retriever = HybridRetriever(
        storage, ConcurrentEmbedder(), enable_graph=False
    )
    assert retriever.search(repository, "hello", top_k=1)


def test_empty_queries_skip_repository_lookup(tmp_path: Path) -> None:
    retriever = HybridRetriever(
        Storage(tmp_path / "index.db"), HashingEmbedder()
    )
    assert retriever.search_many(tmp_path / "missing", ("", "  ")) == [[], []]


def test_discover_files_excludes_build_and_env_cache_dirs(tmp_path: Path) -> None:
    from codeatlas.discovery import discover_files

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "app.ts").write_text("export const ok = 1;\n", encoding="utf-8")
    for skipped in (".next/static", ".conda/lib", ".turbo/cache"):
        target = repo / skipped
        target.mkdir(parents=True)
        (target / "bundle.js").write_text("console.log('compiled');\n", encoding="utf-8")

    discovered = [item.relative_path for item in discover_files(repo)]
    assert discovered == ["src/app.ts"]


def test_cross_file_batching_combines_small_files_and_respects_char_budget(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    for i in range(6):
        (repo / f"mod_{i}.py").write_text(
            f"def func_{i}(x):\n    return x + {i}\n",
            encoding="utf-8",
        )

    batch_sizes: list[int] = []
    delegate = HashingEmbedder()

    class RecordingEmbedder:
        @property
        def identity(self) -> str:
            return delegate.identity

        def embed(self, texts):
            batch_sizes.append(len(texts))
            return delegate.embed(texts)

    storage = Storage(tmp_path / "batched.db")
    indexer = RepositoryIndexer(
        storage,
        RecordingEmbedder(),
        embedding_batch_size=64,
        embedding_max_batch_chars=32_000,
        cross_file_batching=True,
    )
    stats = indexer.index(repo)
    assert stats.added_files == 6
    assert stats.indexed_chunks == 6
    assert batch_sizes == [6]

    # Respect tight character cap so GPU batches never grow unbounded
    batch_sizes.clear()
    storage_capped = Storage(tmp_path / "capped.db")
    capped_indexer = RepositoryIndexer(
        storage_capped,
        RecordingEmbedder(),
        embedding_batch_size=64,
        embedding_max_batch_chars=120,
        cross_file_batching=True,
    )
    capped_stats = capped_indexer.index(repo)
    assert capped_stats.added_files == 6
    assert capped_stats.indexed_chunks == 6
    assert len(batch_sizes) > 1
    assert sum(batch_sizes) == 6

