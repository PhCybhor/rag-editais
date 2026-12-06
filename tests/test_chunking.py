from app.chunking import chunk_markdown, pack_sentences, split_sentences


class OrthogonalEmbedder:
    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            if "BACKUP" in text:
                vectors.append([1.0, 0.0, 0.0])
            elif "DEPLOY" in text:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return vectors


def test_currency_and_article_citation_stay_in_one_sentence():
    sentences = split_sentences(
        "O valor estimado global é R$ 2.847.600,00 para 36 meses. "
        "Conforme o art. 164 da Lei, o prazo é de 3 dias."
    )
    assert sentences == [
        "O valor estimado global é R$ 2.847.600,00 para 36 meses.",
        "Conforme o art. 164 da Lei, o prazo é de 3 dias.",
    ]


def test_list_item_is_not_split():
    sentences = split_sentences("- Caução em dinheiro, seguro-garantia ou fiança. Sem corte.")
    assert sentences == ["- Caução em dinheiro, seguro-garantia ou fiança. Sem corte."]


def test_chunks_do_not_cross_articles():
    markdown = """
# Título

## Art. 1 — Garantia {#art-1}
A garantia contratual é de cinco por cento.

## Art. 2 — Backup {#art-2}
O backup diário fica retido por trinta e cinco dias.
"""
    chunks = chunk_markdown(markdown, embedder=None, max_chars=1200)
    assert [chunk.article_id for chunk in chunks if chunk.article_id] == ["art-1", "art-2"]
    by_article = {chunk.article_id: chunk.content for chunk in chunks if chunk.article_id}
    assert "backup" not in by_article["art-1"].lower()
    assert "garantia" not in by_article["art-2"].lower()


def test_semantic_break_separates_topics_and_keeps_each_together():
    sentences = [f"BACKUP sentença {index} do bloco." for index in range(5)]
    sentences += [f"DEPLOY sentença {index} do bloco." for index in range(5)]
    body = " ".join(sentences)
    markdown = f"## Art. 9 — Continuidade {{#art-9}}\n{body}\n"
    chunks = chunk_markdown(
        markdown,
        embedder=OrthogonalEmbedder(),
        max_chars=5000,
        break_percentile=90,
    )
    assert len(chunks) == 2
    assert "BACKUP" in chunks[0].content and "DEPLOY" not in chunks[0].content
    assert "DEPLOY" in chunks[1].content and "BACKUP" not in chunks[1].content
    assert all(chunk.article_id == "art-9" for chunk in chunks)


def test_size_split_overlaps_and_does_not_cut_a_long_sentence():
    sentences = [f"S{index} " + ("palavra " * 40) for index in range(6)]
    packed = pack_sentences(sentences, breaks=set(), max_chars=700, overlap_sentences=1)
    assert len(packed) > 1
    assert sum("S1" in piece for piece in packed) >= 2
    huge = "Z" * 2000
    assert pack_sentences([huge], breaks=set(), max_chars=100, overlap_sentences=1) == [huge]


def test_identical_embeddings_do_not_fragment_every_sentence():
    class Flat:
        def embed_passages(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    body = " ".join(f"Frase {index} permanece no mesmo assunto." for index in range(6))
    chunks = chunk_markdown(
        f"## Art. 3 — Um assunto {{#art-3}}\n{body}\n",
        embedder=Flat(),
        max_chars=5000,
    )
    assert len(chunks) == 1
