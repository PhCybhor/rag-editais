import time
from collections.abc import Callable

from app.models import Hit
from app.prompts import ABSTENTION_ANSWER


def compose_answer(contexts: list[Hit], generate: Callable[[list[Hit]], str]) -> tuple[str, float]:
    """Não chama o modelo quando a recuperação volta vazia.

    Qualquer fato gerado sem trecho seria alucinação. A abstenção determinística
    também deixa o faithfulness medindo o caso em que havia contexto.
    """
    if not contexts:
        return ABSTENTION_ANSWER, 0.0
    started = time.perf_counter()
    answer = generate(contexts)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return answer.strip(), elapsed_ms
