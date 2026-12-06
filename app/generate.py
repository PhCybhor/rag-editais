import httpx

from app.models import Hit
from app.prompts import SYSTEM_INSTRUCTIONS


class GenerationError(RuntimeError):
    pass


def render_user_input(question: str, contexts: list[Hit]) -> str:
    blocks = []
    for hit in contexts:
        label = hit.article_id or "sem-artigo"
        blocks.append(f"[{label}] {hit.section_path}\n{hit.content}")
    context = "\n\n".join(blocks) if blocks else "(nenhum trecho recuperado)"
    return f"{SYSTEM_INSTRUCTIONS}\n\nTrechos:\n{context}\n\nPergunta:\n{question}"


def generate_answer(question: str, contexts: list[Hit], *, base_url: str, model: str) -> str:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": render_user_input(question, contexts)}],
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0,
            "num_ctx": 2048,
        },
    }
    try:
        response = httpx.post(url, json=payload, timeout=300.0)
        response.raise_for_status()
        body = response.json()
    except Exception as exc:
        raise GenerationError("Falha ao gerar a resposta no Bonsai local.") from exc
    message = body.get("message") if isinstance(body, dict) else None
    text = message.get("content") if isinstance(message, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise GenerationError("O modelo não devolveu texto.")
    return text.strip()
