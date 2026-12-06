from app.evals.dataset import load_edital, load_golden, validate_dataset
from app.prompts import ABSTENTION_ANSWER


def test_golden_set_matches_the_edital_literally():
    edital = load_edital()
    items = load_golden()
    validate_dataset(edital, items)
    assert len(items) == 40
    assert [item.id for item in items] == [f"q{index:02d}" for index in range(1, 41)]
    traps = [item for item in items if item.expects_abstention]
    assert len(traps) == 6
    assert all(item.ground_truth == ABSTENTION_ANSWER for item in traps)
    multi = [item for item in items if len(item.gold_articles) > 1]
    assert len(multi) >= 2
