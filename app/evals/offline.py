from app.models import Hit
from app.prompts import ABSTENTION_ANSWER


def joined_context(hits: list[Hit]) -> str:
    return "\n".join(hit.content for hit in hits)


def phrase_recall(phrases: tuple[str, ...] | list[str], text: str) -> float:
    if not phrases:
        return 1.0
    found = sum(1 for phrase in phrases if phrase in text)
    return found / len(phrases)


def article_recall(articles: tuple[str, ...] | list[str], hits: list[Hit]) -> float:
    if not articles:
        return 1.0
    present = {hit.article_id for hit in hits}
    found = sum(1 for article in articles if article in present)
    return found / len(articles)


def complete_hit(phrases: tuple[str, ...] | list[str], articles: tuple[str, ...] | list[str], hits: list[Hit]) -> bool:
    text = joined_context(hits)
    phrases_ok = all(phrase in text for phrase in phrases)
    present = {hit.article_id for hit in hits}
    articles_ok = all(article in present for article in articles)
    return phrases_ok and articles_ok


def mentions_ok(answer: str, phrases: tuple[str, ...] | list[str]) -> bool:
    return all(phrase in answer for phrase in phrases)


def abstention_ok(answer: str) -> bool:
    # Igualdade estrita: "não consta" seguido de um percentual inventado não conta.
    return " ".join(answer.split()) == ABSTENTION_ANSWER
