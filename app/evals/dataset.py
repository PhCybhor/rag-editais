import json
import re
from dataclasses import dataclass
from pathlib import Path

from app.prompts import ABSTENTION_ANSWER

ROOT = Path(__file__).resolve().parents[2]
EDITAL_PATH = ROOT / "data" / "edital_pregao_042_2026.md"
GOLDEN_PATH = ROOT / "data" / "eval" / "golden.json"
_ARTICLE = re.compile(r"\{#(art-\d+)\}")
_SHORT_TERM = re.compile(r"^[A-Za-z0-9]{2,5}$")


@dataclass(frozen=True)
class GoldenItem:
    id: str
    question: str
    ground_truth: str
    gold_articles: tuple[str, ...]
    must_mention: tuple[str, ...]
    expects_abstention: bool
    forbidden_in_corpus: tuple[str, ...]


def load_edital(path: Path = EDITAL_PATH) -> str:
    return path.read_text(encoding="utf-8")


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        GoldenItem(
            id=item["id"],
            question=item["question"],
            ground_truth=item["ground_truth"],
            gold_articles=tuple(item["gold_articles"]),
            must_mention=tuple(item["must_mention"]),
            expects_abstention=bool(item["expects_abstention"]),
            forbidden_in_corpus=tuple(item.get("forbidden_in_corpus", [])),
        )
        for item in raw
    ]


def article_ids(edital: str) -> set[str]:
    return set(_ARTICLE.findall(edital))


def validate_dataset(edital: str, items: list[GoldenItem]) -> None:
    """O gabarito só entra na avaliação se cada fato existir, literalmente, no edital.

    Sem isso, faithfulness baixo pode ser erro do dataset e não alucinação do modelo.
    """
    if not 30 <= len(items) <= 50:
        raise ValueError(f"O dataset precisa ter de 30 a 50 perguntas, não {len(items)}.")
    ids = [item.id for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Há ids repetidos no dataset.")
    known = article_ids(edital)
    for item in items:
        if item.expects_abstention:
            _validate_abstention(item, edital)
            continue
        if not item.gold_articles or not item.must_mention:
            raise ValueError(f"{item.id} factual precisa de artigo e frase obrigatória.")
        missing = [article for article in item.gold_articles if article not in known]
        if missing:
            raise ValueError(f"{item.id} cita artigo ausente: {missing}")
        for phrase in item.must_mention:
            if phrase not in edital:
                raise ValueError(f"{item.id} exige frase que não está no edital: {phrase}")
            if phrase not in item.ground_truth:
                raise ValueError(f"{item.id} não repete a frase obrigatória no gabarito: {phrase}")


def corpus_contains(corpus: str, term: str) -> bool:
    if _SHORT_TERM.fullmatch(term):
        return re.search(rf"\b{re.escape(term)}\b", corpus, flags=re.IGNORECASE) is not None
    return term.casefold() in corpus.casefold()


def _validate_abstention(item: GoldenItem, edital: str) -> None:
    if item.gold_articles or item.must_mention:
        raise ValueError(f"{item.id} de abstenção não pode ter artigo ou frase obrigatória.")
    if item.ground_truth != ABSTENTION_ANSWER:
        raise ValueError(f"{item.id} deve usar a frase padrão de abstenção.")
    if not item.forbidden_in_corpus:
        raise ValueError(f"{item.id} precisa declarar o termo que o edital não contém.")
    for term in item.forbidden_in_corpus:
        if corpus_contains(edital, term):
            raise ValueError(f"{item.id} marca como ausente um termo que está no edital: {term}")
