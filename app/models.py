from dataclasses import dataclass
from enum import Enum


class RetrievalMode(str, Enum):
    vector = "vector"
    keyword = "keyword"
    hybrid = "hybrid"
    hybrid_rerank = "hybrid_rerank"


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    article_id: str | None
    section_path: str
    content: str
    score: float


@dataclass(frozen=True)
class SearchResult:
    pool: list[Hit]
    final: list[Hit]
    retrieve_ms: float
    rerank_ms: float


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    search: SearchResult
    generate_ms: float
