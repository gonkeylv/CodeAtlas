from __future__ import annotations

from dataclasses import dataclass

from codeatlas.adaptive_retrieval import AdaptiveRetriever
from codeatlas.ann import PersistentVectorIndex
from codeatlas.answering import RepositoryAnswerer
from codeatlas.embeddings import Embedder, build_embedder
from codeatlas.exact_navigation import ExactNavigationRetriever
from codeatlas.indexer import RepositoryIndexer
from codeatlas.query_rewrite import LLMQueryRewriter, MultiQueryRetriever, Retriever
from codeatlas.retrieval import HybridRetriever
from codeatlas.settings import Settings
from codeatlas.storage import Storage


@dataclass(slots=True)
class Runtime:
    settings: Settings
    storage: Storage
    embedder: Embedder
    vector_index: PersistentVectorIndex | None
    indexer: RepositoryIndexer
    retriever: HybridRetriever
    query_rewriter: LLMQueryRewriter | None
    query_retriever: Retriever
    answerer: RepositoryAnswerer


def build_runtime(settings: Settings | None = None) -> Runtime:
    settings = settings or Settings.from_env()
    embedder = build_embedder(settings)
    storage = Storage(settings.database_path)
    if settings.vector_backend == "usearch":
        vector_index = PersistentVectorIndex(settings.state_dir / "vectors")
    elif settings.vector_backend == "exact":
        vector_index = None
    else:
        raise ValueError(f"Unsupported vector backend: {settings.vector_backend}")
    retriever = HybridRetriever(
        storage,
        embedder,
        vector_index=vector_index,
        enable_graph=settings.retrieval_graph_enabled,
        prefer_runtime_calls=settings.call_source_rerank_enabled,
        enable_scoped_calls=settings.scoped_calls_enabled,
        enable_call_evidence=settings.focused_evidence_enabled,
        enable_module_evidence=settings.focused_evidence_enabled,
        enable_lexical_module_anchor=settings.lexical_module_anchor_enabled,
        max_chunks_per_file=settings.retrieval_max_chunks_per_file,
    )
    query_rewriter = LLMQueryRewriter(settings) if settings.query_rewrite_enabled else None
    query_retriever: Retriever = retriever
    if settings.adaptive_retrieval_enabled:
        lexical = HybridRetriever(
            storage,
            embedder,
            vector_index=vector_index,
            enable_vector=False,
            enable_graph=False,
        )
        hybrid = HybridRetriever(
            storage,
            embedder,
            vector_index=vector_index,
            enable_graph=False,
            prefer_runtime_calls=settings.call_source_rerank_enabled,
            enable_scoped_calls=settings.scoped_calls_enabled,
            enable_call_evidence=settings.focused_evidence_enabled,
            enable_module_evidence=settings.focused_evidence_enabled,
            enable_lexical_module_anchor=settings.lexical_module_anchor_enabled,
            max_chunks_per_file=settings.retrieval_max_chunks_per_file,
        )
        graph = HybridRetriever(
            storage,
            embedder,
            vector_index=vector_index,
            prefer_runtime_calls=settings.call_source_rerank_enabled,
            enable_scoped_calls=settings.scoped_calls_enabled,
            enable_call_evidence=settings.focused_evidence_enabled,
            enable_module_evidence=settings.focused_evidence_enabled,
            enable_lexical_module_anchor=settings.lexical_module_anchor_enabled,
            max_chunks_per_file=settings.retrieval_max_chunks_per_file,
        )
        query_retriever = AdaptiveRetriever(lexical, hybrid, graph)
    if query_rewriter is not None:
        query_retriever = MultiQueryRetriever(
            query_retriever,
            query_rewriter,
            rrf_k=settings.query_rewrite_rrf_k,
            candidate_multiplier=settings.query_rewrite_candidate_multiplier,
        )
    if settings.exact_navigation_enabled:
        query_retriever = ExactNavigationRetriever(storage, query_retriever)
    return Runtime(
        settings=settings,
        storage=storage,
        embedder=embedder,
        vector_index=vector_index,
        indexer=RepositoryIndexer(
            storage,
            embedder,
            cross_file_batching=True,
            vector_index=vector_index,
        ),
        retriever=retriever,
        query_rewriter=query_rewriter,
        query_retriever=query_retriever,
        answerer=RepositoryAnswerer(query_retriever, settings),
    )
