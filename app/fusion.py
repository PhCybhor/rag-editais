def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
) -> list[tuple[str, float]]:
    """Combina listas pela Reciprocal Rank Fusion.

    k=60 é a constante do trabalho do Cormack, Clarke e Buettcher. Com ela,
    um primeiro lugar numa lista só não apaga um documento que aparece nas duas
    algumas posições abaixo — que é o caso em que a busca híbrida ajuda.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: dict[str, float] = {}
    for ranking in rankings:
        # Um id repetido na mesma lista não é um segundo voto e não pode
        # empurrar o posto de quem veio depois.
        unique: list[str] = []
        seen: set[str] = set()
        for doc_id in ranking:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            unique.append(doc_id)
        for rank, doc_id in enumerate(unique, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
