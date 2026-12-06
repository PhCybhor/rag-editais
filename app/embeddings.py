from app.config import Settings


class FastEmbedEmbedder:
    """Embeddings locais multilíngues.

    A busca vetorial roda em todo candidato. Um embedding remoto somaria
    latência de rede a cada pergunta e misturaria esse custo com o do rerank,
    que é o trade-off que a avaliação quer isolar.
    """

    def __init__(self, settings: Settings) -> None:
        from fastembed import TextEmbedding

        self._model_name = settings.embed_model
        self.dimension = settings.embed_dim
        self._model = TextEmbedding(model_name=settings.embed_model)

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = [list(map(float, vector)) for vector in self._model.embed(texts)]
        self._check(vectors)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        vector = self.embed_passages([text])[0]
        return vector

    def _check(self, vectors: list[list[float]]) -> None:
        width = len(vectors[0])
        if width != self.dimension:
            raise ValueError(
                f"O modelo {self._model_name} devolveu dimensão {width}, "
                f"e EMBED_DIM está em {self.dimension}."
            )
