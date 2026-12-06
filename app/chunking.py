import re
from dataclasses import dataclass
from typing import Protocol

from app.stats import percentile

# Abreviaturas seguidas de número. Sem isto, "art. 164" vira duas sentenças
# e o artigo citado se separa do prazo.
_PROTECT = (
    ("Art.", "Art·"),
    ("art.", "art·"),
    ("inc.", "inc·"),
    ("al.", "al·"),
    ("fls.", "fls·"),
    ("pág.", "pág·"),
)
_SENTENCE = re.compile(r"(?<=[\.\!\?])\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ0-9])")
_HEADING = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_ANCHOR = re.compile(r"\{#(art-\d+)\}\s*$")
_MIN_SENTENCES_FOR_BREAK = 4


class PassageEmbedder(Protocol):
    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class Section:
    title: str
    article_id: str | None
    body: str


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    section_path: str
    article_id: str | None
    content: str


def parse_sections(markdown: str) -> list[Section]:
    matches = list(_HEADING.finditer(markdown))
    if not matches:
        body = markdown.strip()
        return [Section("Preâmbulo", None, body)] if body else []

    sections: list[Section] = []
    preamble = markdown[: matches[0].start()].strip()
    if preamble:
        sections.append(Section("Preâmbulo", None, preamble))

    for index, match in enumerate(matches):
        title, article_id = _split_anchor(match.group(1).strip())
        end = matches[index + 1].start() if index + 1 < len(matches) else len(markdown)
        body = markdown[match.end() : end].strip()
        sections.append(Section(title, article_id, body))
    return sections


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Item de lista é uma obrigação citável. Cortá-lo no meio mistura requisitos.
        if line.startswith("- "):
            sentences.append(line)
            continue
        sentences.extend(_split_prose(line))
    return sentences


def chunk_markdown(
    markdown: str,
    *,
    embedder: PassageEmbedder | None,
    max_chars: int = 1200,
    break_percentile: float = 90,
    overlap_sentences: int = 1,
) -> list[Chunk]:
    """Corta o edital por artigo e, dentro do artigo, por mudança de assunto.

    Artigo é a unidade de citação. Juntar dois artigos no mesmo trecho faz o
    modelo atribuir um prazo ao dispositivo errado, e o recall por artigo deixa
    de ser interpretável. O corte semântico só age dentro do artigo.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    chunks: list[Chunk] = []
    for section in parse_sections(markdown):
        sentences = split_sentences(section.body)
        if not sentences:
            continue
        breaks = _semantic_breaks(sentences, embedder, break_percentile)
        pieces = pack_sentences(sentences, breaks, max_chars, overlap_sentences)
        for piece in pieces:
            content = f"{section.title}\n{piece}" if section.title else piece
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    section_path=section.title,
                    article_id=section.article_id,
                    content=content,
                )
            )
    return chunks


def pack_sentences(
    sentences: list[str],
    breaks: set[int],
    max_chars: int,
    overlap_sentences: int,
) -> list[str]:
    """Empacota sentenças. Sobreposição só no corte por tamanho.

    No corte de assunto a sobreposição colaria de volta os dois tópicos que
    o embedder acabou de separar. No corte por tamanho ela preserva a sentença
    da fronteira, que o limite de caracteres cortou sem motivo semântico.
    Uma sentença maior que o limite segue inteira: cortar uma cláusula no meio
    produz um trecho que o modelo cita como se fosse a regra completa.
    """
    chunks: list[str] = []
    current: list[str] = []

    def emit(parts: list[str]) -> None:
        text = " ".join(parts).strip()
        if text:
            chunks.append(text)

    for index, sentence in enumerate(sentences):
        if not current:
            current = [sentence]
            continue
        split_for_topic = index in breaks
        split_for_size = len(" ".join(current + [sentence])) > max_chars
        if not split_for_topic and not split_for_size:
            current.append(sentence)
            continue
        emit(current)
        if split_for_size and not split_for_topic and overlap_sentences > 0:
            carry = current[-overlap_sentences:]
            current = carry if len(" ".join(carry + [sentence])) <= max_chars else []
        else:
            current = []
        current.append(sentence)
    emit(current)
    return chunks


def _semantic_breaks(
    sentences: list[str],
    embedder: PassageEmbedder | None,
    break_percentile: float,
) -> set[int]:
    if len(sentences) < _MIN_SENTENCES_FOR_BREAK:
        return set()
    if embedder is None:
        raise ValueError(
            "A seção tem sentenças suficientes para corte semântico, "
            "mas nenhum embedder foi informado."
        )
    vectors = embedder.embed_passages(sentences)
    if len(vectors) != len(sentences):
        raise ValueError("O embedder devolveu um número de vetores diferente das sentenças.")
    distances = [
        1.0 - _cosine(vectors[index], vectors[index + 1])
        for index in range(len(vectors) - 1)
    ]
    threshold = percentile(distances, break_percentile)
    # Desigualdade estrita: se todas as distâncias são iguais, o percentil
    # coincide com elas e não há mudança de assunto para cortar.
    return {index + 1 for index, distance in enumerate(distances) if distance > threshold}


def _split_anchor(title: str) -> tuple[str, str | None]:
    match = _ANCHOR.search(title)
    if not match:
        return title, None
    return title[: match.start()].strip(), match.group(1)


def _split_prose(line: str) -> list[str]:
    protected = line
    for source, token in _PROTECT:
        protected = protected.replace(source, token)
    parts = _SENTENCE.split(protected)
    sentences = []
    for part in parts:
        for source, token in _PROTECT:
            part = part.replace(token, source)
        part = part.strip()
        if part:
            sentences.append(part)
    return sentences


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = sum(a * a for a in left) ** 0.5
    norm_right = sum(b * b for b in right) ** 0.5
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)
