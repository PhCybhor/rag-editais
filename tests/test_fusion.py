from app.fusion import reciprocal_rank_fusion


def test_document_in_both_lists_beats_a_single_first_place():
    fused = reciprocal_rank_fusion([["somente-vetor", "ambos"], ["ambos", "somente-palavra"]], k=60)
    scores = dict(fused)
    assert scores["ambos"] > scores["somente-vetor"]
    assert fused[0][0] == "ambos"


def test_rrf_uses_the_cormack_constant_and_ignores_duplicate_ids_in_one_list():
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]], k=60))
    assert fused["a"] == 1.0 / 61
    assert fused["b"] == 1.0 / 62


def test_tie_breaks_by_id_so_the_order_is_stable():
    fused = reciprocal_rank_fusion([["b"], ["a"]], k=60)
    assert [doc_id for doc_id, _score in fused] == ["a", "b"]
