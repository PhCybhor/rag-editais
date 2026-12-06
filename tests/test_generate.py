from app.generate import generate_answer
from app.models import Hit


def test_generate_posts_local_chat_without_thinking(monkeypatch):
    hit = Hit("c1", "art-13", "Art. 13", "A garantia corresponde a R$ 47.460,00.", 0.9)
    calls = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "  A garantia corresponde a R$ 47.460,00.  "}}

    def fake_post(url, json, timeout):
        calls["url"] = url
        calls["json"] = json
        calls["timeout"] = timeout
        return Response()

    monkeypatch.setattr("app.generate.httpx.post", fake_post)
    text = generate_answer("Qual é a garantia?", [hit], base_url="http://bonsai:11434/", model="bonsai-2.5")

    assert text == "A garantia corresponde a R$ 47.460,00."
    assert calls["url"] == "http://bonsai:11434/api/chat"
    assert calls["json"]["model"] == "bonsai-2.5"
    assert calls["json"]["think"] is False
    assert calls["json"]["options"]["num_ctx"] == 2048
    assert calls["timeout"] == 300.0
