import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.config import get_settings, validate_limits
from app.generate import GenerationError
from app.models import Hit, RetrievalMode
from app.pipeline import RagPipeline, get_pipeline

logger = logging.getLogger("rag")

app = FastAPI(title="RAG Editais", version="0.1.0")


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    source_uri: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=1_500_000)


class QueryIn(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    mode: RetrievalMode = RetrievalMode.hybrid_rerank
    candidate_k: int | None = Field(default=None, ge=1, le=50)
    rerank_k: int | None = Field(default=None, ge=1, le=30)
    answer_k: int | None = Field(default=None, ge=1, le=12)


class ContextOut(BaseModel):
    chunk_id: str
    article_id: str | None
    section_path: str
    score: float
    content: str


class LatencyOut(BaseModel):
    retrieve_ms: float
    rerank_ms: float
    generate_ms: float
    total_ms: float


class QueryOut(BaseModel):
    answer: str
    mode: RetrievalMode
    contexts: list[ContextOut]
    latency_ms: LatencyOut


@lru_cache
def cached_settings():
    return get_settings()


@app.exception_handler(Exception)
async def unhandled(request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    logger.exception("request failed")
    return JSONResponse(status_code=500, content={"detail": "Falha interna ao processar a consulta."})


@app.get("/v1/health")
def health() -> dict:
    settings = cached_settings()
    database = "ok"
    try:
        from app.db import connect

        with connect() as connection:
            connection.execute("SELECT 1")
    except Exception:
        logger.warning("database unavailable")
        database = "unavailable"
    body = {
        "status": "ok" if database == "ok" else "degraded",
        "database": database,
        "embed_model": settings.embed_model,
        "rerank_provider": settings.rerank_provider,
        "generation_model": settings.llm_model,
        "generation_configured": bool(settings.llm_base_url and settings.llm_model),
    }
    if database != "ok":
        return JSONResponse(status_code=503, content=body)
    return body


@app.post("/v1/documents")
def ingest(body: DocumentIn, pipeline: RagPipeline = Depends(get_pipeline)) -> dict:
    try:
        return pipeline.ingest_text(body.title, body.source_uri, body.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/v1/query", response_model=QueryOut)
def query(body: QueryIn, pipeline: RagPipeline = Depends(get_pipeline)) -> QueryOut:
    settings = cached_settings()
    try:
        validate_limits(
            body.candidate_k if body.candidate_k is not None else settings.candidate_k,
            body.rerank_k if body.rerank_k is not None else settings.rerank_k,
            body.answer_k if body.answer_k is not None else settings.answer_k,
        )
        result = pipeline.answer(
            body.question,
            body.mode,
            candidate_k=body.candidate_k,
            rerank_k=body.rerank_k,
            answer_k=body.answer_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except GenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    search = result.search
    total = search.retrieve_ms + search.rerank_ms + result.generate_ms
    return QueryOut(
        answer=result.answer,
        mode=body.mode,
        contexts=[_context_out(hit) for hit in search.final],
        latency_ms=LatencyOut(
            retrieve_ms=round(search.retrieve_ms, 1),
            rerank_ms=round(search.rerank_ms, 1),
            generate_ms=round(result.generate_ms, 1),
            total_ms=round(total, 1),
        ),
    )


def _context_out(hit: Hit) -> ContextOut:
    return ContextOut(
        chunk_id=hit.chunk_id,
        article_id=hit.article_id,
        section_path=hit.section_path,
        score=hit.score,
        content=hit.content,
    )
