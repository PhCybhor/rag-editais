from fastapi.testclient import TestClient

from app.main import app, get_pipeline
from app.models import AnswerResult, Hit, RetrievalMode, SearchResult


class FakePipeline:
    def answer(self, question, mode, **kwargs):
        hit = Hit("c1", "art-13", "Art. 13 — Garantia", "A garantia corresponde a R$ 47.460,00.", 0.9)
        found = SearchResult(pool=[hit], final=[hit], retrieve_ms=12.0, rerank_ms=30.0)
        return AnswerResult("A garantia corresponde a R$ 47.460,00. [art-13]", found, 100.0)


def test_query_returns_contexts_and_latency_parts():
    app.dependency_overrides[get_pipeline] = lambda: FakePipeline()
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/query",
                json={"question": "Qual é o valor da garantia?", "mode": "hybrid_rerank"},
            )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == RetrievalMode.hybrid_rerank.value
    assert body["contexts"][0]["article_id"] == "art-13"
    assert body["latency_ms"] == {
        "retrieve_ms": 12.0,
        "rerank_ms": 30.0,
        "generate_ms": 100.0,
        "total_ms": 142.0,
    }


def test_inverted_cut_is_rejected_before_answering():
    app.dependency_overrides[get_pipeline] = lambda: FakePipeline()
    try:
        with TestClient(app) as client:
            response = client.post(
                "/v1/query",
                json={
                    "question": "Qual é o valor da garantia?",
                    "candidate_k": 4,
                    "rerank_k": 12,
                    "answer_k": 8,
                },
            )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 422


def test_health_degrades_without_exposing_the_database_url(monkeypatch):
    def unreachable():
        raise OSError("connection refused")

    monkeypatch.setattr("app.db.connect", unreachable)
    with TestClient(app) as client:
        response = client.get("/v1/health")
    assert response.status_code == 503
    assert response.json()["database"] == "unavailable"
    assert "postgresql" not in response.text
    assert "rag:rag" not in response.text
