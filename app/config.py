from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Mesma credencial do docker-compose local. Fora desta máquina, sobrescreva por env.
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embed_dim: int = 384

    rerank_provider: str = "bge"
    rerank_model: str = "BAAI/bge-reranker-base"
    cohere_api_key: str | None = None
    cohere_rerank_model: str = "rerank-multilingual-v3.0"

    llm_base_url: str = "http://127.0.0.1:11434"
    llm_model: str = "bonsai-2.5"

    xai_api_key: str | None = None
    xai_base_url: str = "https://api.x.ai/v1"
    xai_model: str = "grok-4.7"

    chunk_max_chars: int = 1200
    chunk_break_percentile: float = 90

    candidate_k: int = 20
    rerank_k: int = 12
    answer_k: int = 4

    @field_validator("cohere_api_key", "xai_api_key", mode="before")
    @classmethod
    def blank_is_missing(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @field_validator("rerank_provider")
    @classmethod
    def known_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"bge", "cohere"}:
            raise ValueError("RERANK_PROVIDER deve ser bge ou cohere")
        return normalized


def validate_limits(candidate_k: int, rerank_k: int, answer_k: int) -> None:
    """O rerank precisa ver pelo menos os trechos que podem ir ao modelo.

    candidate_k alimenta cada perna da busca, rerank_k é o que o cross-encoder
    relê, answer_k é o que entra no prompt. Inverter essa ordem tornaria a
    comparação de latência e recall ininterpretável.
    """
    if not (candidate_k >= rerank_k >= answer_k >= 1):
        raise ValueError(
            "É preciso candidate_k >= rerank_k >= answer_k >= 1 "
            f"(recebido {candidate_k}, {rerank_k}, {answer_k})."
        )


def get_settings() -> Settings:
    settings = Settings()
    validate_limits(settings.candidate_k, settings.rerank_k, settings.answer_k)
    return settings
