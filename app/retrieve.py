import time

from app.db import keyword_search, vector_search
from app.fusion import reciprocal_rank_fusion
from app.models import Hit, RetrievalMode, SearchResult
from app.rerank import Reranker


class QueryEmbedder:
    def embed_query(self, text: str) -> list[float]: ...


def search(
    question: str,
    *,
    mode: RetrievalMode,
    embedder: QueryEmbedder,
    reranker: Reranker | None,
    candidate_k: int,
    rerank_k: int,
    answer_k: int,
) -> SearchResult:
    started = time.perf_counter()
    vector_hits = _vector_hits(question, embedder, candidate_k) if _uses_vector(mode) else []
    keyword_hits = _keyword_hits(question, candidate_k) if _uses_keyword(mode) else []
    retrieve_ms = (time.perf_counter() - started) * 1000

    by_id = {hit.chunk_id: hit for hit in vector_hits + keyword_hits}
    if mode is RetrievalMode.vector:
        pool = vector_hits
        final = vector_hits[:answer_k]
        return SearchResult(pool, final, retrieve_ms, 0.0)
    if mode is RetrievalMode.keyword:
        pool = keyword_hits
        final = keyword_hits[:answer_k]
        return SearchResult(pool, final, retrieve_ms, 0.0)

    fused_ids = [
        chunk_id
        for chunk_id, _score in reciprocal_rank_fusion(
            [[hit.chunk_id for hit in vector_hits], [hit.chunk_id for hit in keyword_hits]]
        )
    ]
    fused = [_with_score(by_id[chunk_id], rank) for rank, chunk_id in enumerate(fused_ids, start=1)]
    pool = fused[:rerank_k]
    if mode is RetrievalMode.hybrid:
        return SearchResult(pool, pool[:answer_k], retrieve_ms, 0.0)
    if reranker is None:
        raise ValueError("O modo hybrid_rerank precisa de um reranker.")

    rerank_started = time.perf_counter()
    order = reranker.rerank(question, [hit.content for hit in pool])
    rerank_ms = (time.perf_counter() - rerank_started) * 1000
    reranked = [_with_score(pool[index], score) for index, score in order]
    return SearchResult(pool, reranked[:answer_k], retrieve_ms, rerank_ms)


def _vector_hits(question: str, embedder: QueryEmbedder, limit: int) -> list[Hit]:
    embedding = embedder.embed_query(question)
    return [_hit_from_row(row) for row in vector_search(embedding, limit)]


def _keyword_hits(question: str, limit: int) -> list[Hit]:
    return [_hit_from_row(row) for row in keyword_search(question, limit)]


def _hit_from_row(row: dict) -> Hit:
    return Hit(
        chunk_id=row["chunk_id"],
        article_id=row["article_id"],
        section_path=row["section_path"],
        content=row["content"],
        score=float(row["score"]),
    )


def _with_score(hit: Hit, score: float) -> Hit:
    return Hit(hit.chunk_id, hit.article_id, hit.section_path, hit.content, float(score))


def _uses_vector(mode: RetrievalMode) -> bool:
    return mode is not RetrievalMode.keyword


def _uses_keyword(mode: RetrievalMode) -> bool:
    return mode is not RetrievalMode.vector
