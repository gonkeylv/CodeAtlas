from __future__ import annotations

import json
import sqlite3
import threading
import weakref
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from codeatlas.ann import MAX_VECTOR_KEY, vector_key_for
from codeatlas.models import CodeChunk, RepositoryRecord, SymbolDefinition, SymbolEdge
from codeatlas.text import code_tokens, fts_query, lexical_document

CURRENT_INDEX_VERSION = 4

_CHUNK_COLUMNS = (
    "id, relative_path, language, symbol, kind, "
    "start_line, end_line, content, content_hash, vector_key"
)
_CHUNK_COLUMNS_C = (
    "c.id, c.relative_path, c.language, c.symbol, c.kind, "
    "c.start_line, c.end_line, c.content, c.content_hash, c.vector_key"
)
_TRIVIAL_CALL_TARGETS = frozenset(
    {
        "abs", "all", "any", "append", "assert", "bool", "bytes", "callable", "dict",
        "enumerate", "extend", "float", "format", "getattr", "hasattr", "int", "isinstance",
        "issubclass", "items", "iter", "join", "keys", "len", "list", "max", "min", "next",
        "open", "print", "range", "repr", "reversed", "set", "setattr", "sorted", "str",
        "sum", "super", "tuple", "type", "update", "values", "zip",
        "MagicMock", "Mock", "AsyncMock", "patch", "raises", "parametrize", "fixture",
    }
)


def _close_connections(connections: list[sqlite3.Connection]) -> None:
    while connections:
        conn = connections.pop()
        try:
            conn.close()
        except Exception:
            pass

SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS repositories (
    id INTEGER PRIMARY KEY,
    root_path TEXT NOT NULL UNIQUE,
    embedding_identity TEXT NOT NULL,
    index_version INTEGER NOT NULL DEFAULT 2,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    relative_path TEXT NOT NULL,
    language TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(repository_id, relative_path)
);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    relative_path TEXT NOT NULL,
    language TEXT NOT NULL,
    symbol TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    vector_key INTEGER NOT NULL,
    embedding_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_files_repository ON files(repository_id);
CREATE INDEX IF NOT EXISTS idx_chunks_repository ON chunks(repository_id);
CREATE INDEX IF NOT EXISTS idx_chunks_file_lines ON chunks(file_id, start_line, end_line, id);

CREATE TABLE IF NOT EXISTS symbols (
    id TEXT PRIMARY KEY,
    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    chunk_id TEXT REFERENCES chunks(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    id INTEGER PRIMARY KEY,
    repository_id INTEGER NOT NULL REFERENCES repositories(id) ON DELETE CASCADE,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    source_qualified_name TEXT NOT NULL,
    target_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    line INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_symbols_repository_name
ON symbols(repository_id, name);
CREATE INDEX IF NOT EXISTS idx_symbols_repository_qualified_name
ON symbols(repository_id, qualified_name);
CREATE INDEX IF NOT EXISTS idx_symbols_chunk ON symbols(chunk_id);
CREATE INDEX IF NOT EXISTS idx_edges_repository_target
ON edges(repository_id, target_name);
CREATE INDEX IF NOT EXISTS idx_edges_file_kind_line
ON edges(file_id, kind, line, id);
CREATE INDEX IF NOT EXISTS idx_edges_repository_source
ON edges(repository_id, source_qualified_name);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    repository_id UNINDEXED,
    path,
    symbol,
    content,
    tokenize='unicode61 remove_diacritics 2'
);
"""


class Storage:
    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conn_lock = threading.Lock()
        self._connections: list[sqlite3.Connection] = []
        self._finalizer = weakref.finalize(self, _close_connections, self._connections)
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            repository_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(repositories)")
            }
            if "index_version" not in repository_columns:
                connection.execute(
                    "ALTER TABLE repositories ADD COLUMN index_version INTEGER NOT NULL DEFAULT 1"
                )
            chunk_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(chunks)")
            }
            if "vector_key" not in chunk_columns:
                connection.execute("ALTER TABLE chunks ADD COLUMN vector_key INTEGER")
            connection.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_repository_vector_key
                ON chunks(repository_id, vector_key)
                """
            )

    def _thread_connection(self) -> sqlite3.Connection:
        connection: sqlite3.Connection | None = getattr(self._local, "connection", None)
        if connection is not None:
            return connection
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute("PRAGMA synchronous = NORMAL")
        connection.execute("PRAGMA temp_store = MEMORY")
        connection.execute("PRAGMA cache_size = -65536")
        connection.execute("PRAGMA mmap_size = 268435456")
        self._local.connection = connection
        with self._conn_lock:
            self._connections.append(connection)
        return connection

    def close(self) -> None:
        self._local = threading.local()
        with self._conn_lock:
            _close_connections(self._connections)

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        yield self._thread_connection()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = self._thread_connection()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    def ensure_repository(self, root_path: str, embedding_identity: str) -> int:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT id, embedding_identity, index_version
                FROM repositories
                WHERE root_path = ?
                """,
                (root_path,),
            ).fetchone()
            if row is None:
                cursor = connection.execute(
                    """
                    INSERT INTO repositories(root_path, embedding_identity, index_version)
                    VALUES (?, ?, ?)
                    """,
                    (root_path, embedding_identity, CURRENT_INDEX_VERSION),
                )
                return int(cursor.lastrowid)
            if row["embedding_identity"] != embedding_identity:
                raise ValueError(
                    "Embedding configuration changed. Rebuild the repository index or use "
                    "a separate "
                    "CODEATLAS_STATE_DIR."
                )
            if int(row["index_version"]) != CURRENT_INDEX_VERSION:
                connection.execute(
                    "DELETE FROM chunks_fts WHERE repository_id = ?", (row["id"],)
                )
                connection.execute("DELETE FROM files WHERE repository_id = ?", (row["id"],))
            connection.execute(
                """
                UPDATE repositories
                SET updated_at = CURRENT_TIMESTAMP, index_version = ?
                WHERE id = ?
                """,
                (CURRENT_INDEX_VERSION, row["id"]),
            )
            return int(row["id"])

    def repository_id(self, root_path: str) -> int:
        with self.read() as connection:
            row = connection.execute(
                "SELECT id FROM repositories WHERE root_path = ?", (root_path,)
            ).fetchone()
        if row is None:
            raise ValueError(f"Repository has not been indexed: {root_path}")
        return int(row["id"])

    def repository(self, repository_id: int) -> RepositoryRecord:
        with self.read() as connection:
            row = connection.execute(
                self._repository_summary_query("WHERE r.id = ?"),
                (repository_id,),
            ).fetchone()
        if row is None:
            raise KeyError(repository_id)
        return self._row_to_repository(row)

    def repositories(self) -> list[RepositoryRecord]:
        with self.read() as connection:
            rows = connection.execute(
                self._repository_summary_query("ORDER BY r.updated_at DESC, r.id DESC")
            ).fetchall()
        return [self._row_to_repository(row) for row in rows]

    def delete_repository(self, repository_id: int) -> RepositoryRecord:
        record = self.repository(repository_id)
        with self.connect() as connection:
            connection.execute(
                "DELETE FROM chunks_fts WHERE repository_id = ?", (repository_id,)
            )
            connection.execute("DELETE FROM repositories WHERE id = ?", (repository_id,))
        return record

    def indexed_files(self, repository_id: int) -> dict[str, str]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT relative_path, content_hash FROM files WHERE repository_id = ?",
                (repository_id,),
            ).fetchall()
        return {str(row["relative_path"]): str(row["content_hash"]) for row in rows}

    def delete_file(self, repository_id: int, relative_path: str) -> None:
        with self.connect() as connection:
            chunk_rows = connection.execute(
                "SELECT id FROM chunks WHERE repository_id = ? AND relative_path = ?",
                (repository_id, relative_path),
            ).fetchall()
            for row in chunk_rows:
                connection.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (row["id"],))
            connection.execute(
                "DELETE FROM files WHERE repository_id = ? AND relative_path = ?",
                (repository_id, relative_path),
            )

    def replace_file(
        self,
        *,
        repository_id: int,
        relative_path: str,
        language: str,
        content_hash: str,
        size_bytes: int,
        chunks: Sequence[CodeChunk],
        definitions: Sequence[SymbolDefinition] = (),
        edges: Sequence[SymbolEdge] = (),
    ) -> None:
        self.replace_files(
            repository_id=repository_id,
            entries=(
                (
                    relative_path,
                    language,
                    content_hash,
                    size_bytes,
                    chunks,
                    definitions,
                    edges,
                ),
            ),
        )

    def replace_files(
        self,
        *,
        repository_id: int,
        entries: Sequence[
            tuple[
                str,
                str,
                str,
                int,
                Sequence[CodeChunk],
                Sequence[SymbolDefinition],
                Sequence[SymbolEdge],
            ]
        ],
    ) -> None:
        if not entries:
            return
        for relative_path, _lang, _hash, _size, chunks, _defs, _edges in entries:
            chunk_ids = [chunk.id for chunk in chunks]
            if len(set(chunk_ids)) != len(chunk_ids):
                duplicates = sorted(
                    chunk_id
                    for chunk_id, count in Counter(chunk_ids).items()
                    if count > 1
                )
                raise ValueError(
                    f"Duplicate chunk IDs generated for {relative_path}: {duplicates[:3]}"
                )
        with self.connect() as connection:
            for (
                relative_path,
                language,
                content_hash,
                size_bytes,
                chunks,
                definitions,
                edges,
            ) in entries:
                self._replace_file_in_connection(
                    connection,
                    repository_id=repository_id,
                    relative_path=relative_path,
                    language=language,
                    content_hash=content_hash,
                    size_bytes=size_bytes,
                    chunks=chunks,
                    definitions=definitions,
                    edges=edges,
                )

    def _replace_file_in_connection(
        self,
        connection: sqlite3.Connection,
        *,
        repository_id: int,
        relative_path: str,
        language: str,
        content_hash: str,
        size_bytes: int,
        chunks: Sequence[CodeChunk],
        definitions: Sequence[SymbolDefinition] = (),
        edges: Sequence[SymbolEdge] = (),
    ) -> None:
        old_chunks = connection.execute(
            "SELECT id FROM chunks WHERE repository_id = ? AND relative_path = ?",
            (repository_id, relative_path),
        ).fetchall()
        for row in old_chunks:
            connection.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (row["id"],))
        connection.execute(
            "DELETE FROM files WHERE repository_id = ? AND relative_path = ?",
            (repository_id, relative_path),
        )
        cursor = connection.execute(
            """
            INSERT INTO files(repository_id, relative_path, language, content_hash, size_bytes)
            VALUES (?, ?, ?, ?, ?)
            """,
            (repository_id, relative_path, language, content_hash, size_bytes),
        )
        file_id = int(cursor.lastrowid)
        for chunk in chunks:
            vector_key = self._allocate_vector_key(
                connection,
                repository_id,
                chunk.id,
            )
            connection.execute(
                """
                INSERT INTO chunks(
                    id, file_id, repository_id, relative_path, language, symbol, kind,
                    start_line, end_line, content, content_hash, vector_key, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk.id,
                    file_id,
                    repository_id,
                    chunk.relative_path,
                    chunk.language,
                    chunk.symbol,
                    chunk.kind,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.content,
                    chunk.content_hash,
                    vector_key,
                    json.dumps(chunk.embedding, separators=(",", ":")),
                ),
            )
            connection.execute(
                "INSERT INTO chunks_fts(chunk_id, repository_id, path, symbol, content) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    chunk.id,
                    repository_id,
                    lexical_document(chunk.relative_path),
                    lexical_document(chunk.symbol),
                    lexical_document(chunk.content),
                ),
            )
        unique_definitions = {
            (definition.qualified_name, definition.start_line): definition
            for definition in definitions
        }
        for definition in unique_definitions.values():
            chunk_id = next(
                (
                    chunk.id
                    for chunk in chunks
                    if chunk.start_line <= definition.start_line <= chunk.end_line
                ),
                None,
            )
            symbol_id = (
                f"{repository_id}:{relative_path}:{definition.qualified_name}:"
                f"{definition.start_line}"
            )
            connection.execute(
                """
                INSERT INTO symbols(
                    id, repository_id, file_id, chunk_id, name, qualified_name,
                    kind, start_line, end_line
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    symbol_id,
                    repository_id,
                    file_id,
                    chunk_id,
                    definition.name,
                    definition.qualified_name,
                    definition.kind,
                    definition.start_line,
                    definition.end_line,
                ),
            )
        for edge in dict.fromkeys(edges):
            connection.execute(
                """
                INSERT INTO edges(
                    repository_id, file_id, source_qualified_name,
                    target_name, kind, line
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    repository_id,
                    file_id,
                    edge.source_qualified_name,
                    edge.target_name,
                    edge.kind,
                    edge.line,
                ),
            )

    def exact_symbol(self, repository_id: int, identifier: str) -> CodeChunk | None:
        # The left join keeps unindexed definitions in the ambiguity check.
        column = "qualified_name" if "." in identifier else "name"
        with self.read() as connection:
            rows = connection.execute(
                f"""
                SELECT {_CHUNK_COLUMNS_C}
                FROM symbols s LEFT JOIN chunks c ON c.id = s.chunk_id
                WHERE s.repository_id = ? AND s.{column} = ?
                LIMIT 2
                """,
                (repository_id, identifier),
            ).fetchall()
        return self._row_to_chunk_light(rows[0]) if len(rows) == 1 and rows[0]["id"] else None

    def exact_file(self, repository_id: int, path: str, limit: int) -> list[CodeChunk]:
        with self.read() as connection:
            if "/" in path:
                files = connection.execute(
                    "SELECT id FROM files WHERE repository_id = ? AND relative_path = ?",
                    (repository_id, path),
                ).fetchall()
            else:
                files = connection.execute(
                    """
                    SELECT id FROM files WHERE repository_id = ?
                    AND (relative_path = ? OR substr(relative_path, -?) = ?)
                    LIMIT 2
                    """,
                    (repository_id, path, len(path) + 1, "/" + path),
                ).fetchall()
            if len(files) != 1:
                return []
            rows = connection.execute(
                f"""
                SELECT {_CHUNK_COLUMNS} FROM chunks WHERE file_id = ?
                ORDER BY start_line, end_line, id LIMIT ?
                """,
                (files[0]["id"], limit),
            ).fetchall()
        return [self._row_to_chunk_light(row) for row in rows]

    def lexical_search(self, repository_id: int, query: str, limit: int) -> list[CodeChunk]:
        expression = fts_query(query)
        with self.read() as connection:
            rows = connection.execute(
                f"""
                SELECT {_CHUNK_COLUMNS_C}
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ? AND chunks_fts.repository_id = ?
                ORDER BY bm25(chunks_fts, 0.0, 0.0, 2.0, 1.5, 1.0)
                LIMIT ?
                """,
                (expression, repository_id, limit),
            ).fetchall()
        return [self._row_to_chunk_light(row) for row in rows]

    def source_chunks_in_files(
        self, repository_id: int, paths: Sequence[str], *, limit_per_file: int
    ) -> list[CodeChunk]:
        """Fetch source evidence from selected files without loading their vectors."""
        if not paths or limit_per_file < 1:
            return []
        chunks = []
        with self.read() as connection:
            for path in paths:
                rows = connection.execute(
                    f"""
                    SELECT {_CHUNK_COLUMNS_C}
                    FROM files f JOIN chunks c ON c.file_id = f.id
                    WHERE f.repository_id = ? AND f.relative_path = ?
                    ORDER BY c.start_line, c.end_line, c.id
                    LIMIT ?
                    """,
                    (repository_id, path, limit_per_file),
                )
                chunks.extend(self._row_to_chunk_light(row) for row in rows)
        return chunks

    def all_chunks(self, repository_id: int) -> list[CodeChunk]:
        with self.read() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks WHERE repository_id = ?", (repository_id,)
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def chunks_by_vector_keys(
        self, repository_id: int, vector_keys: Sequence[int]
    ) -> list[CodeChunk]:
        if not vector_keys:
            return []
        placeholders = ",".join("?" for _ in vector_keys)
        with self.read() as connection:
            rows = connection.execute(
                f"""
                SELECT {_CHUNK_COLUMNS} FROM chunks
                WHERE repository_id = ? AND vector_key IN ({placeholders})
                """,
                (repository_id, *vector_keys),
            ).fetchall()
        chunks_by_key = {int(row["vector_key"]): self._row_to_chunk_light(row) for row in rows}
        return [chunks_by_key[key] for key in vector_keys if key in chunks_by_key]

    def test_implementation_targets(
        self,
        repository_id: int,
        test_chunks: Sequence[CodeChunk],
        *,
        limit_per_test: int = 16,
    ) -> list[tuple[CodeChunk, str, str, CodeChunk]]:
        """Resolve runtime symbols directly invoked inside retrieved test chunks."""
        if not test_chunks or limit_per_test < 1:
            return []
        results: list[tuple[CodeChunk, str, str, CodeChunk]] = []
        with self.read() as connection:
            for test_chunk in test_chunks:
                file_row = connection.execute(
                    "SELECT id FROM files WHERE repository_id = ? AND relative_path = ?",
                    (repository_id, test_chunk.relative_path),
                ).fetchone()
                if file_row is None:
                    continue
                edge_rows = connection.execute(
                    """
                    SELECT DISTINCT target_name
                    FROM edges
                    WHERE file_id = ? AND kind = 'call' AND line BETWEEN ? AND ?
                    LIMIT 64
                    """,
                    (int(file_row["id"]), test_chunk.start_line, test_chunk.end_line),
                ).fetchall()
                targets = [
                    str(row["target_name"])
                    for row in edge_rows
                    if str(row["target_name"]) not in _TRIVIAL_CALL_TARGETS
                ]
                if not targets:
                    continue
                placeholders = ",".join("?" for _ in targets)
                rows = connection.execute(
                    f"""
                    SELECT s.name AS sym_name, s.qualified_name AS sym_qualified_name,
                           {_CHUNK_COLUMNS_C}
                    FROM symbols s
                    JOIN chunks c ON c.id = s.chunk_id
                    WHERE s.repository_id = ?
                      AND s.name IN ({placeholders})
                      AND s.chunk_id IS NOT NULL
                    LIMIT ?
                    """,
                    (repository_id, *targets, limit_per_test * 4),
                ).fetchall()
                for row in rows:
                    chunk = self._row_to_chunk_light(row)
                    if chunk.relative_path == test_chunk.relative_path:
                        continue
                    results.append(
                        (
                            test_chunk,
                            str(row["sym_name"]),
                            str(row["sym_qualified_name"]),
                            chunk,
                        )
                    )
        return results

    def scoped_call_sites(
        self, repository_id: int, caller: str, terms: set[str], *, limit: int = 3
    ) -> list[CodeChunk]:
        """Return indexed chunks covering relevant outgoing call lines within one definition."""
        if not terms or limit < 1:
            return []
        with self.read() as connection:
            column = "qualified_name" if "." in caller else "name"
            scopes = connection.execute(
                f"""
                SELECT file_id, start_line, end_line
                FROM symbols
                WHERE repository_id = ? AND {column} = ?
                LIMIT 2
                """,
                (repository_id, caller),
            ).fetchall()
            if len(scopes) != 1:
                return []
            scope = scopes[0]
            file_id = scope["file_id"]
            edges = connection.execute(
                """
                SELECT id, line, target_name FROM edges
                WHERE file_id = ? AND kind = 'call' AND line BETWEEN ? AND ?
                ORDER BY line, id LIMIT 256
                """,
                (file_id, scope["start_line"], scope["end_line"]),
            ).fetchall()
            matching = [
                (len(terms.intersection(code_tokens(edge["target_name"]))), edge["line"])
                for edge in edges
            ]
            lines = list(dict.fromkeys(
                line for count, line in sorted(matching, key=lambda item: (-item[0], item[1]))
                if count
            ))[:24]
            if not lines:
                return []
            placeholders = ",".join("(?, ?)" for _ in lines)
            values = tuple(value for index, line in enumerate(lines) for value in (index, line))
            rows = connection.execute(
                f"""
                WITH target_lines(priority, line) AS (VALUES {placeholders}),
                candidates AS (
                    SELECT chunks.id, min(target_lines.priority) AS priority
                    FROM target_lines JOIN chunks ON chunks.file_id = ?
                      AND chunks.start_line <= target_lines.line
                      AND chunks.end_line >= target_lines.line
                    GROUP BY chunks.id
                )
                SELECT {_CHUNK_COLUMNS_C} FROM candidates JOIN chunks c ON c.id = candidates.id
                ORDER BY candidates.priority, c.end_line - c.start_line, c.start_line, c.id
                LIMIT ?
                """,
                (*values, file_id, limit),
            ).fetchall()
        return [self._row_to_chunk_light(row) for row in rows]

    def graph_neighbors(
        self,
        repository_id: int,
        seed_chunk_ids: Sequence[str],
        *,
        limit: int,
    ) -> list[CodeChunk]:
        if not seed_chunk_ids:
            return []
        placeholders = ",".join("?" for _ in seed_chunk_ids)
        with self.read() as connection:
            seed_symbols = connection.execute(
                f"""
                SELECT name, qualified_name
                FROM symbols
                WHERE repository_id = ? AND chunk_id IN ({placeholders})
                """,
                (repository_id, *seed_chunk_ids),
            ).fetchall()
            if not seed_symbols:
                return []

            seed_names = sorted({str(row["name"]) for row in seed_symbols})
            seed_qualified = sorted({str(row["qualified_name"]) for row in seed_symbols})
            source_placeholders = ",".join("?" for _ in seed_qualified)
            outgoing = connection.execute(
                f"""
                SELECT DISTINCT target_name
                FROM edges
                WHERE repository_id = ?
                  AND kind = 'call'
                  AND source_qualified_name IN ({source_placeholders})
                """,
                (repository_id, *seed_qualified),
            ).fetchall()
            target_names = sorted({str(row["target_name"]) for row in outgoing})

            name_placeholders = ",".join("?" for _ in seed_names)
            incoming = connection.execute(
                f"""
                SELECT DISTINCT source_qualified_name
                FROM edges
                WHERE repository_id = ?
                  AND kind = 'call'
                  AND target_name IN ({name_placeholders})
                """,
                (repository_id, *seed_names),
            ).fetchall()
            source_names = sorted({str(row["source_qualified_name"]) for row in incoming})

            candidate_ids: list[str] = []
            if target_names:
                target_placeholders = ",".join("?" for _ in target_names)
                rows = connection.execute(
                    f"""
                    SELECT chunk_id
                    FROM symbols
                    WHERE repository_id = ?
                      AND name IN ({target_placeholders})
                      AND chunk_id IS NOT NULL
                    """,
                    (repository_id, *target_names),
                ).fetchall()
                candidate_ids.extend(str(row["chunk_id"]) for row in rows)
            if source_names:
                incoming_placeholders = ",".join("?" for _ in source_names)
                rows = connection.execute(
                    f"""
                    SELECT chunk_id
                    FROM symbols
                    WHERE repository_id = ?
                      AND qualified_name IN ({incoming_placeholders})
                      AND chunk_id IS NOT NULL
                    """,
                    (repository_id, *source_names),
                ).fetchall()
                candidate_ids.extend(str(row["chunk_id"]) for row in rows)

            seed_set = set(seed_chunk_ids)
            unique_ids = list(dict.fromkeys(item for item in candidate_ids if item not in seed_set))
            if not unique_ids:
                return []
            unique_ids = unique_ids[:limit]
            chunk_placeholders = ",".join("?" for _ in unique_ids)
            chunk_rows = connection.execute(
                f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE id IN ({chunk_placeholders})",
                unique_ids,
            ).fetchall()
            chunks_by_id = {str(row["id"]): self._row_to_chunk_light(row) for row in chunk_rows}
            return [chunks_by_id[item] for item in unique_ids if item in chunks_by_id]

    def graph_counts(self, repository_id: int) -> tuple[int, int]:
        with self.read() as connection:
            symbols = connection.execute(
                "SELECT COUNT(*) FROM symbols WHERE repository_id = ?", (repository_id,)
            ).fetchone()[0]
            edges = connection.execute(
                "SELECT COUNT(*) FROM edges WHERE repository_id = ?", (repository_id,)
            ).fetchone()[0]
        return int(symbols), int(edges)

    def language_counts(self, repository_id: int) -> dict[str, int]:
        with self.read() as connection:
            rows = connection.execute(
                """
                SELECT language, COUNT(*) AS file_count
                FROM files
                WHERE repository_id = ?
                GROUP BY language
                ORDER BY language
                """,
                (repository_id,),
            ).fetchall()
        return {str(row["language"]): int(row["file_count"]) for row in rows}

    @staticmethod
    def _repository_summary_query(suffix: str) -> str:
        return f"""
            SELECT
                r.id,
                r.root_path,
                r.embedding_identity,
                r.index_version,
                r.created_at,
                r.updated_at,
                (SELECT COUNT(*) FROM files f WHERE f.repository_id = r.id) AS file_count,
                (SELECT COUNT(*) FROM chunks c WHERE c.repository_id = r.id) AS chunk_count,
                (SELECT COUNT(*) FROM symbols s WHERE s.repository_id = r.id) AS symbol_count,
                (SELECT COUNT(*) FROM edges e WHERE e.repository_id = r.id) AS edge_count,
                COALESCE(
                    (SELECT SUM(f.size_bytes) FROM files f WHERE f.repository_id = r.id),
                    0
                ) AS total_bytes
            FROM repositories r
            {suffix}
        """

    def _row_to_repository(self, row: sqlite3.Row) -> RepositoryRecord:
        repository_id = int(row["id"])
        return RepositoryRecord(
            id=repository_id,
            root_path=str(row["root_path"]),
            embedding_identity=str(row["embedding_identity"]),
            index_version=int(row["index_version"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            file_count=int(row["file_count"]),
            chunk_count=int(row["chunk_count"]),
            symbol_count=int(row["symbol_count"]),
            edge_count=int(row["edge_count"]),
            total_bytes=int(row["total_bytes"]),
            languages=self.language_counts(repository_id),
        )

    @staticmethod
    def _allocate_vector_key(
        connection: sqlite3.Connection,
        repository_id: int,
        chunk_id: str,
    ) -> int:
        candidate = vector_key_for(chunk_id)
        start = candidate
        while True:
            row = connection.execute(
                """
                SELECT id
                FROM chunks
                WHERE repository_id = ? AND vector_key = ?
                """,
                (repository_id, candidate),
            ).fetchone()
            if row is None:
                return candidate
            candidate = candidate + 1 if candidate < MAX_VECTOR_KEY else 1
            if candidate == start:
                raise RuntimeError("No free vector keys remain for repository")

    @staticmethod
    def _row_to_chunk_light(row: sqlite3.Row) -> CodeChunk:
        return CodeChunk(
            id=str(row["id"]),
            relative_path=str(row["relative_path"]),
            language=str(row["language"]),
            symbol=str(row["symbol"]),
            kind=str(row["kind"]),
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            vector_key=int(row["vector_key"]),
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> CodeChunk:
        return CodeChunk(
            id=str(row["id"]),
            relative_path=str(row["relative_path"]),
            language=str(row["language"]),
            symbol=str(row["symbol"]),
            kind=str(row["kind"]),
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            content=str(row["content"]),
            content_hash=str(row["content_hash"]),
            embedding=tuple(json.loads(row["embedding_json"])),
            vector_key=int(row["vector_key"]),
        )

