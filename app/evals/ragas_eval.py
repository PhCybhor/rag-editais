import asyncio
import json
from pathlib import Path

from app.evals.dataset import GoldenItem, load_edital, load_golden, validate_dataset
from app.evals.offline import abstention_ok, mentions_ok
from app.pipeline import RagPipeline
from app.prompts import ABSTENTION_ANSWER


async def evaluate_ragas(pipeline: RagPipeline, mode, items: list[GoldenItem] | None = None) -> dict:
    """Mede faithfulness e answer relevancy com Ragas, separados do recall.

    Faithfulness olha se a resposta decorre dos trechos. Answer relevancy olha
    se a resposta trata da pergunta, mesmo quando o fato está errado. As
    armadilhas ficam de fora da média de faithfulness: a frase de abstenção é
    uma afirmação sobre o conjunto recuperado, e o juiz costuma marcá-la como
    não sustentada pelo texto. A acurácia de abstenção cobre esse caso.
    """
    if not pipeline.settings.xai_api_key:
        raise RuntimeError(
            "XAI_API_KEY não está definido. O juiz do Ragas usa a API da xAI; a geração usa o Bonsai local."
        )
    if items is None:
        edital = load_edital()
        items = load_golden()
        validate_dataset(edital, items)

    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    class LocalRagasEmbedding(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs) -> list[float]:
            return pipeline.embedder.embed_query(text)

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return pipeline.embedder.embed_query(text)

    client = AsyncOpenAI(
        api_key=pipeline.settings.xai_api_key,
        base_url=pipeline.settings.xai_base_url,
    )
    judge = llm_factory(pipeline.settings.xai_model, provider="openai", client=client)
    faithfulness = Faithfulness(llm=judge)
    relevancy = AnswerRelevancy(llm=judge, embeddings=LocalRagasEmbedding())

    rows = []
    consecutive_failures = 0
    for item in items:
        result = pipeline.answer(item.question, mode)
        contexts = [hit.content for hit in result.search.final]
        row = {
            "id": item.id,
            "expects_abstention": item.expects_abstention,
            "answer": result.answer,
            "retrieve_ms": result.search.retrieve_ms,
            "rerank_ms": result.search.rerank_ms,
            "generate_ms": result.generate_ms,
            "offline_mention": None if item.expects_abstention else mentions_ok(result.answer, item.must_mention),
            "offline_abstention": abstention_ok(result.answer) if item.expects_abstention else None,
        }
        try:
            faith = await faithfulness.ascore(response=result.answer, retrieved_contexts=contexts)
            answer_relevancy = await relevancy.ascore(user_input=item.question, response=result.answer)
            row["faithfulness"] = float(faith.value)
            row["answer_relevancy"] = float(answer_relevancy.value)
            consecutive_failures = 0
        except Exception as exc:
            consecutive_failures += 1
            row["error"] = type(exc).__name__
            if consecutive_failures >= 3:
                raise RuntimeError("Três julgamentos seguidos falharam. A avaliação foi interrompida.") from exc
        rows.append(row)

    return {
        "mode": mode.value,
        "model": pipeline.settings.xai_model,
        "abstention_answer": ABSTENTION_ANSWER,
        "summary": _summary(rows),
        "items": rows,
    }


def run_ragas(pipeline: RagPipeline, mode, items: list[GoldenItem] | None = None) -> dict:
    return asyncio.run(evaluate_ragas(pipeline, mode, items))


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _summary(rows: list[dict]) -> dict:
    grounded = [row for row in rows if not row["expects_abstention"] and "faithfulness" in row]
    traps = [row for row in rows if row["expects_abstention"]]
    return {
        "faithfulness_grounded_mean": _mean([row["faithfulness"] for row in grounded]),
        "answer_relevancy_grounded_mean": _mean([row["answer_relevancy"] for row in grounded]),
        "mention_rate_grounded": _mean(
            [1.0 if row["offline_mention"] else 0.0 for row in rows if row["offline_mention"] is not None]
        ),
        "abstention_accuracy": _mean(
            [1.0 if row["offline_abstention"] else 0.0 for row in traps if row["offline_abstention"] is not None]
        ),
        "faithfulness_abstention_mean": _mean(
            [row["faithfulness"] for row in traps if "faithfulness" in row]
        ),
        "judge_errors": sum(1 for row in rows if "error" in row),
    }


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)
