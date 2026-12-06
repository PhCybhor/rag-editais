import re
import uuid
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app.chunking import Chunk
from app.config import get_settings

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "sql" / "001_schema.sql"


def connect() -> psycopg.Connection:
    settings = get_settings()
    connection = psycopg.connect(settings.database_url, row_factory=dict_row)
    register_vector(connection)
    return connection


def init_db() -> None:
    settings = get_settings()
    script = SCHEMA_PATH.read_text(encoding="utf-8")
    match = re.search(r"vector\((\d+)\)", script)
    if match is None or int(match.group(1)) != settings.embed_dim:
        raise RuntimeError(
            "sql/001_schema.sql e EMBED_DIM divergem. "
            "O pgvector recusa vetor de dimensão diferente da coluna."
        )
    with connect() as connection:
        for statement in _statements(script):
            connection.execute(statement)


def replace_document(title: str, source_uri: str, chunks: list[Chunk], embeddings: list[list[float]]) -> str:
    if len(chunks) != len(embeddings):
        raise ValueError("Cada trecho precisa de exatamente um embedding.")
    settings = get_settings()
    for vector in embeddings:
        if len(vector) != settings.embed_dim:
            raise ValueError(
                f"Embedding tem dimensão {len(vector)}, a coluna espera {settings.embed_dim}."
            )
    document_id = str(uuid.uuid4())
    with connect() as connection:
        # Reingerir o mesmo arquivo substitui o documento. Sem isto, a avaliação
        # mediria duplicata e o recall inflaria.
        connection.execute("DELETE FROM documents WHERE source_uri = %s", (source_uri,))
        connection.execute(
            "INSERT INTO documents (id, title, source_uri) VALUES (%s, %s, %s)",
            (document_id, title, source_uri),
        )
        for chunk, vector in zip(chunks, embeddings):
            connection.execute(
                """
                INSERT INTO chunks (id, document_id, ordinal, section_path, article_id, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    str(uuid.uuid4()),
                    document_id,
                    chunk.ordinal,
                    chunk.section_path,
                    chunk.article_id,
                    chunk.content,
                    vector,
                ),
            )
    return document_id


def vector_search(query_embedding: list[float], limit: int) -> list[dict]:
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT id::text AS chunk_id, article_id, section_path, content,
                   1 - (embedding <=> %s) AS score
            FROM chunks
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_embedding, query_embedding, limit),
        ).fetchall()
    return list(rows)


def keyword_search(question: str, limit: int) -> list[dict]:
    with connect() as connection:
        rendered = connection.execute(
            "SELECT websearch_to_tsquery('portuguese', %s)::text AS query",
            (question,),
        ).fetchone()
        # Consulta só de stopwords vira tsquery vazio e o operador @@ falha.
        if rendered is None or not rendered["query"]:
            return []
        rows = connection.execute(
            """
            SELECT id::text AS chunk_id, article_id, section_path, content,
                   ts_rank_cd(tsv, q) AS score
            FROM chunks, websearch_to_tsquery('portuguese', %s) q
            WHERE tsv @@ q
            ORDER BY score DESC
            LIMIT %s
            """,
            (question, limit),
        ).fetchall()
    return list(rows)


def _statements(script: str) -> list[str]:
    statements: list[str] = []
    buffer: list[str] = []
    for line in script.splitlines():
        if line.strip().startswith("--"):
            continue
        buffer.append(line)
        if line.rstrip().endswith(";"):
            statement = "\n".join(buffer).strip()
            if statement:
                statements.append(statement)
            buffer = []
    trailing = "\n".join(buffer).strip()
    if trailing:
        statements.append(trailing)
    return statements
