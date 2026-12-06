from typing import Protocol

import httpx

from app.config import Settings


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]: ...


class BgeReranker:
    def __init__(self, settings: Settings) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model_name = settings.rerank_model
        try:
            self._model = TextCrossEncoder(model_name=settings.rerank_model)
        except ValueError as exc:
            raise ValueError(
                f"Reranker {settings.rerank_model} não está disponível neste fastembed. "
                "Use BAAI/bge-reranker-base ou Xenova/ms-marco-MiniLM-L-6-v2."
            ) from exc

    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        if not documents:
            return []
        scores = [float(score) for score in self._model.rerank(query, documents)]
        if len(scores) != len(documents):
            raise RuntimeError(
                f"O reranker {self._model_name} devolveu {len(scores)} notas para {len(documents)} trechos."
            )
        ordered = list(enumerate(scores))
        ordered.sort(key=lambda item: (-item[1], item[0]))
        return ordered


class CohereReranker:
    def __init__(self, settings: Settings) -> None:
        if not settings.cohere_api_key:
            raise ValueError("RERANK_PROVIDER=cohere exige COHERE_API_KEY.")
        self._api_key = settings.cohere_api_key
        self._model = settings.cohere_rerank_model

    def rerank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        if not documents:
            return []
        response = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={"Authorization": f"Bearer {self._api_key}"},
            json={"model": self._model, "query": query, "documents": documents},
            timeout=30.0,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        ordered = [(int(item["index"]), float(item["relevance_score"])) for item in results]
        ordered.sort(key=lambda item: (-item[1], item[0]))
        return ordered


def build_reranker(settings: Settings) -> Reranker:
    if settings.rerank_provider == "cohere":
        return CohereReranker(settings)
    return BgeReranker(settings)
