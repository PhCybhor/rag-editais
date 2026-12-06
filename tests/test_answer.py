from app.answer import compose_answer
from app.config import validate_limits
from app.evals.offline import abstention_ok, mentions_ok
from app.generate import render_user_input
from app.models import Hit
from app.prompts import ABSTENTION_ANSWER


def test_empty_retrieval_does_not_call_the_model():
    def explode(contexts):
        raise AssertionError("o modelo não deveria ser chamado")

    answer, elapsed = compose_answer([], explode)
    assert answer == ABSTENTION_ANSWER
    assert elapsed == 0.0


def test_prompt_demands_the_same_abstention_sentence_the_metric_checks():
    hit = Hit("1", "art-13", "Art. 13", "A garantia corresponde a R$ 47.460,00.", 0.2)
    prompt = render_user_input("Qual é a garantia?", [hit])
    assert ABSTENTION_ANSWER in prompt
    assert "[art-13]" in prompt
    assert "R$ 47.460,00" in prompt


def test_offline_scores_are_strict():
    assert mentions_ok("O valor é R$ 79.100,00.", ["R$ 79.100,00"])
    assert not mentions_ok("O valor é R$ 79100,00.", ["R$ 79.100,00"])
    assert abstention_ok(ABSTENTION_ANSWER)
    assert not abstention_ok(f"{ABSTENTION_ANSWER} O ISS é 5%.")


def test_retrieval_limits_stay_ordered():
    validate_limits(20, 12, 4)
    try:
        validate_limits(4, 12, 20)
    except ValueError as exc:
        assert "candidate_k" in str(exc)
    else:
        raise AssertionError("limites invertidos deveriam falhar")
