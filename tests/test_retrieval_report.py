from app.evals.dataset import GoldenItem
from app.evals.retrieval_eval import evaluate_retrieval
from app.models import Hit, RetrievalMode, SearchResult


def _hit(article: str, content: str) -> Hit:
    return Hit(article, article, article, content, 1.0)


def test_report_shows_rerank_moving_the_phrase_into_the_final_cut():
    item = GoldenItem(
        id="q01",
        question="qual o valor?",
        ground_truth="R$ 10,00",
        gold_articles=("art-5",),
        must_mention=("R$ 10,00",),
        expects_abstention=False,
        forbidden_in_corpus=(),
    )
    trap = GoldenItem(
        id="q02",
        question="qual o estacionamento?",
        ground_truth="Não consta no edital recuperado.",
        gold_articles=(),
        must_mention=(),
        expects_abstention=True,
        forbidden_in_corpus=("estacionamento",),
    )
    wrong = _hit("art-1", "texto sem o valor")
    right = _hit("art-5", "O valor é R$ 10,00.")

    def search_by_mode(mode, question):
        if mode is RetrievalMode.hybrid_rerank:
            return SearchResult(pool=[wrong, right], final=[right], retrieve_ms=10, rerank_ms=40)
        return SearchResult(pool=[wrong, right], final=[wrong], retrieve_ms=10, rerank_ms=0)

    report = evaluate_retrieval(search_by_mode, [item, trap])
    by_mode = {row["mode"]: row for row in report["modes"]}
    assert by_mode["hybrid"]["phrase_recall_at_final"] == 0.0
    assert by_mode["hybrid_rerank"]["phrase_recall_at_final"] == 1.0
    assert by_mode["hybrid_rerank"]["phrase_recall_before_final_cut"] == 1.0
    assert by_mode["hybrid_rerank"]["rerank_ms_mean"] == 40
    assert report["abstention_questions"] == 1
