import json
from pathlib import Path

from app.evals.dataset import GoldenItem, load_edital, load_golden, validate_dataset
from app.evals.offline import article_recall, complete_hit, joined_context, phrase_recall
from app.models import RetrievalMode, SearchResult
from app.stats import percentile

MODES = (
    RetrievalMode.vector,
    RetrievalMode.keyword,
    RetrievalMode.hybrid,
    RetrievalMode.hybrid_rerank,
)


def evaluate_retrieval(search_by_mode, items: list[GoldenItem] | None = None) -> dict:
    """Compara os quatro modos no mesmo corte de trechos enviados ao modelo.

    search_by_mode(mode, question) devolve SearchResult. O pool é o conjunto
    antes do corte final (ou antes do rerank). A diferença entre o recall do
    pool e o do final mostra o que o corte — e o rerank — ganham ou perdem.
    """
    if items is None:
        edital = load_edital()
        items = load_golden()
        validate_dataset(edital, items)
    grounded = [item for item in items if not item.expects_abstention]
    rows = []
    for mode in MODES:
        latencies: list[float] = []
        phrase_final: list[float] = []
        phrase_pool: list[float] = []
        article_final: list[float] = []
        complete = 0
        retrieve_ms: list[float] = []
        rerank_ms: list[float] = []
        for item in grounded:
            found: SearchResult = search_by_mode(mode, item.question)
            final_text = joined_context(found.final)
            pool_text = joined_context(found.pool)
            phrase_final.append(phrase_recall(item.must_mention, final_text))
            phrase_pool.append(phrase_recall(item.must_mention, pool_text))
            article_final.append(article_recall(item.gold_articles, found.final))
            complete += int(complete_hit(item.must_mention, item.gold_articles, found.final))
            retrieve_ms.append(found.retrieve_ms)
            rerank_ms.append(found.rerank_ms)
            latencies.append(found.retrieve_ms + found.rerank_ms)
        count = len(grounded)
        rows.append(
            {
                "mode": mode.value,
                "questions": count,
                "phrase_recall_before_final_cut": _mean(phrase_pool),
                "phrase_recall_at_final": _mean(phrase_final),
                "article_recall_at_final": _mean(article_final),
                "complete_hit_rate": complete / count if count else 0.0,
                "retrieve_ms_mean": _mean(retrieve_ms),
                "rerank_ms_mean": _mean(rerank_ms),
                "latency_ms_p50": percentile(latencies, 50) if latencies else 0.0,
                "latency_ms_p95": percentile(latencies, 95) if latencies else 0.0,
            }
        )
    return {
        "definitions": {
            "final": "Trechos que entrariam no prompt, já no answer_k.",
            "before_final_cut": "Pool do modo: top candidate_k na perna única, ou top rerank_k depois do RRF.",
            "phrase_recall": "Fração média das frases obrigatórias presente no texto recuperado.",
            "article_recall": "Fração média dos artigos de ouro presente nos trechos.",
            "complete_hit_rate": "Perguntas em que todas as frases e todos os artigos de ouro estão no corte final.",
            "abstention_items_excluded": "Perguntas-armadilha não entram no recall porque não há trecho correto.",
        },
        "abstention_questions": sum(1 for item in items if item.expects_abstention),
        "modes": rows,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "| modo | frase no pool | frase no final | artigo no final | hit completo | p50 ms | p95 ms | rerank médio ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["modes"]:
        lines.append(
            "| {mode} | {pool:.3f} | {final:.3f} | {article:.3f} | {hit:.3f} | {p50:.1f} | {p95:.1f} | {rerank:.1f} |".format(
                mode=row["mode"],
                pool=row["phrase_recall_before_final_cut"],
                final=row["phrase_recall_at_final"],
                article=row["article_recall_at_final"],
                hit=row["complete_hit_rate"],
                p50=row["latency_ms_p50"],
                p95=row["latency_ms_p95"],
                rerank=row["rerank_ms_mean"],
            )
        )
    return "\n".join(lines)


def write_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)
