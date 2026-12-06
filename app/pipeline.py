from functools import lru_cache

from app.answer import compose_answer
from app.chunking import chunk_markdown
from app.config import Settings, get_settings, validate_limits
from app.db import replace_document
from app.embeddings import FastEmbedEmbedder
from app.generate import generate_answer
from app.models import AnswerResult, RetrievalMode, SearchResult
from app.rerank import Reranker, build_reranker
from app.retrieve import search


class RagPipeline:
    def __init__(self, settings: Settings, embedder: FastEmbedEmbedder, reranker: Reranker | None) -> None:
        self.settings = settings
        self.embedder = embedder
        self._reranker = reranker

    def ingest_text(self, title: str, source_uri: str, text: str) -> dict:
        cleaned = text.replace("\x00", "")
        chunks = chunk_markdown(
            cleaned,
            embedder=self.embedder,
            max_chars=self.settings.chunk_max_chars,
            break_percentile=self.settings.chunk_break_percentile,
        )
        if not chunks:
            raise ValueError("O documento não produziu trechos.")
        embeddings = self.embedder.embed_passages([chunk.content for chunk in chunks])
        document_id = replace_document(title, source_uri, chunks, embeddings)
        return {
            "document_id": document_id,
            "chunks": len(chunks),
            "source_uri": source_uri,
        }

    def search(
        self,
        question: str,
        mode: RetrievalMode,
        *,
        candidate_k: int | None = None,
        rerank_k: int | None = None,
        answer_k: int | None = None,
    ) -> SearchResult:
        limits = self._limits(candidate_k, rerank_k, answer_k)
        reranker = self._reranker_for(mode)
        return search(
            question,
            mode=mode,
            embedder=self.embedder,
            reranker=reranker,
            **limits,
        )

    def answer(
        self,
        question: str,
        mode: RetrievalMode,
        *,
        candidate_k: int | None = None,
        rerank_k: int | None = None,
        answer_k: int | None = None,
    ) -> AnswerResult:
        found = self.search(
            question,
            mode,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            answer_k=answer_k,
        )

        def _generate(contexts):
            return generate_answer(
                question,
                contexts,
                base_url=self.settings.llm_base_url,
                model=self.settings.llm_model,
            )

        text, generate_ms = compose_answer(found.final, _generate)
        return AnswerResult(text, found, generate_ms)

    def _limits(self, candidate_k: int | None, rerank_k: int | None, answer_k: int | None) -> dict[str, int]:
        limits = {
            "candidate_k": self.settings.candidate_k if candidate_k is None else candidate_k,
            "rerank_k": self.settings.rerank_k if rerank_k is None else rerank_k,
            "answer_k": self.settings.answer_k if answer_k is None else answer_k,
        }
        validate_limits(limits["candidate_k"], limits["rerank_k"], limits["answer_k"])
        return limits

    def _reranker_for(self, mode: RetrievalMode) -> Reranker | None:
        if mode is not RetrievalMode.hybrid_rerank:
            return None
        if self._reranker is None:
            self._reranker = build_reranker(self.settings)
        return self._reranker


@lru_cache
def get_pipeline() -> RagPipeline:
    settings = get_settings()
    embedder = FastEmbedEmbedder(settings)
    # O cross-encoder só carrega na primeira pergunta com rerank.
    return RagPipeline(settings, embedder, reranker=None)


def clear_pipeline_cache() -> None:
    get_pipeline.cache_clear()
