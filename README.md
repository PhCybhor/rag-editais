# RAG de editais: busca híbrida, rerank e avaliação

Sistema de perguntas e respostas sobre um edital denso. A recuperação junta vetor e palavra-chave no PostgreSQL, um cross-encoder reordena os trechos, e um avaliador mede se a resposta ficou fiel ao que foi recuperado.

O corpus em `data/edital_pregao_042_2026.md` é fictício (município, UASG, nomes e valores). As citações à Lei nº 14.133/2021, à LC nº 123/2006, à LGPD e ao CTN apontam para regras reais. Há 40 perguntas em `data/eval/golden.json`: 34 com fato literal no edital e 6 armadilhas cujo assunto não aparece no texto.

## Casos de uso

Três atores usam o mesmo serviço. O operador coloca o edital no índice. O consultor pergunta e recebe a resposta com o artigo citado. O avaliador mede se a busca e a resposta bateram com o gabarito.

```mermaid
flowchart LR
  operador((Operador))
  consultor((Consultor))
  avaliador((Avaliador))

  subgraph sistema [RAG de editais]
    saude([Consultar saúde])
    ingerir([Ingerir ou substituir edital])
    perguntar([Perguntar e citar o artigo])
    recall([Medir recall da busca])
    fidelidade([Julgar fidelidade da resposta])
  end

  operador --- saude
  operador --- ingerir
  consultor --- saude
  consultor --- perguntar
  avaliador --- recall
  avaliador --- fidelidade
```

Perguntar exige um edital já ingerido. Recuperação vazia devolve `Não consta no edital recuperado.` e não chama o modelo. Medir recall não gera texto. Julgar fidelidade responde as 40 perguntas e só então chama o juiz do Ragas.

## Arquitetura

```mermaid
flowchart LR
  edital[Edital em Markdown] --> corte[Corte por artigo e por assunto]
  corte --> pg[(PostgreSQL: pgvector + tsvector)]
  pergunta[Pergunta] --> pernas[Perna vetorial e perna lexical]
  pernas --> rrf[RRF k=60]
  rrf --> rerank[BGE local ou Cohere]
  rerank --> bonsai[Bonsai 2.5 local]
  grok --> resposta[Resposta com artigo citado]
  resposta --> juiz[Ragas: faithfulness e answer relevancy]
```

O corte não atravessa artigo. Artigo é a unidade de citação: misturar dois dispositivos no mesmo trecho faz o modelo atribuir um prazo à regra errada. Dentro do artigo, sentenças vizinhas são comparadas por cosseno e o corte cai onde a distância passa do percentil 90 da própria seção. Uma sentença maior que o limite permanece inteira.

A perna vetorial usa similaridade de cosseno (`pgvector`, HNSW). A perna lexical usa `to_tsvector('portuguese')` e `websearch_to_tsquery`. A Reciprocal Rank Fusion soma `1/(60+posto)` de cada lista, então um documento que aparece nas duas sobe sem que o primeiro lugar de uma lista apague o resto.

O rerank padrão é o cross-encoder local `BAAI/bge-reranker-base` (fastembed, cerca de 1 GB). Para português, `BAAI/bge-reranker-v2-m3` ou `RERANK_PROVIDER=cohere` com `rerank-multilingual-v3.0` costumam discriminar melhor, à custa de download ou de uma chamada de rede. A geração usa o Ternary Bonsai 2.5 27B (`Q2_0`) no serviço `bonsai` do compose, via Ollama, com contexto de 2048 tokens. O juiz do Ragas continua na API compatível com OpenAI em `https://api.x.ai/v1`, modelo `grok-4.7`. Embeddings ficam locais de propósito: a latência medida no relatório é a da busca e do rerank, não a de um terceiro serviço de vetor.

## O que cada número mede

| Medida | Pergunta que responde |
| --- | --- |
| Recall de frase no pool e no corte final | O fato obrigatório estava entre os candidatos e sobreviveu aos 4 trechos do prompt? |
| Recall de artigo e hit completo | Os artigos de ouro (dois, nas perguntas que cruzam dispositivos) chegaram juntos? |
| p50 e p95 da recuperação | Quanto o rerank acrescenta antes de o modelo gerar |
| Taxa de menção | A resposta repetiu o número ou a frase do edital, sem arredondar |
| Abstenção | Nas 6 armadilhas, a resposta foi exatamente `Não consta no edital recuperado.` |
| Faithfulness (Ragas) | Cada afirmação da resposta decorre dos trechos recuperados? |
| Answer relevancy (Ragas) | A resposta trata da pergunta, mesmo se o fato estiver errado? |

Faithfulness e answer relevancy não se substituem. Uma resposta pode ser pertinente e inventada, ou fiel e incompleta. As armadilhas ficam de fora da média de faithfulness: "não consta" é uma afirmação sobre o conjunto recuperado, e o juiz tende a marcá-la como não sustentada pelo texto. A acurácia de abstenção cobre esse caso. Recall de artigo também não basta quando o artigo foi partido: o trecho errado do mesmo artigo passa no recall e falha na menção.

O trade-off está na tabela dos quatro modos (`vector`, `keyword`, `hybrid`, `hybrid_rerank`), todos cortados no mesmo `answer_k`. O híbrido com rerank gasta o tempo do cross-encoder para trocar quais 4 trechos entram no prompt. Se o recall de frase cai do pool para o final, o corte de 12 para 4 jogou fora um fato. Se o final do rerank supera o final do híbrido sem rerank, o cross-encoder pagou a latência com precisão. Subir `answer_k` recupera recall e aumenta o prompt, a latência da geração e a chance de o modelo misturar dispositivos.

## Subir

Requisitos: Docker Desktop aberto. A primeira subida baixa o Bonsai 2.5 (cerca de 7,6 GB) para o volume `bonsai_models`. Sem `XAI_API_KEY` a busca e a geração local rodam; o Ragas não.

```powershell
copy .env.example .env
docker compose up --build
```

Esse comando sobe o Postgres, aplica o schema, ingere o edital e escuta em `http://127.0.0.1:8000`. A primeira subida baixa o modelo de embedding.

Para desenvolver a API no Python do host (3.11+; no Windows, se `python` abrir a Microsoft Store, use `%LOCALAPPDATA%\Programs\Python\Python312\python.exe`), suba só o banco e rode o app fora do container:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-ml.txt
copy .env.example .env
docker compose up -d postgres
python -m app init-db
python -m app ingest data/edital_pregao_042_2026.md
python -m app serve
```

A primeira pergunta baixa o modelo de embedding e, no modo com rerank, o cross-encoder.

```powershell
curl http://127.0.0.1:8000/v1/health
curl -X POST http://127.0.0.1:8000/v1/query -H "Content-Type: application/json" -d "{\"question\":\"Qual é o valor da garantia contratual?\",\"mode\":\"hybrid_rerank\"}"
```

A resposta traz os trechos usados e `latency_ms` separado em recuperação, rerank e geração.

## Avaliação

```powershell
python -m pytest
python -m app eval retrieval
python -m app eval ragas --mode hybrid_rerank
```

`eval retrieval` não chama o modelo de geração. Escreve `reports/retrieval-latest.json` e imprime a tabela de recall contra latência. `eval ragas` responde as 40 perguntas e julga faithfulness e answer relevancy. O relatório sai em `reports/ragas-latest.json`, com as médias das perguntas factuais separadas da acurácia de abstenção.

Os testes de unidade não precisam de Postgres nem de modelo. Eles travam o corte semântico, a fórmula do RRF, a frase exata de abstenção e a consistência literal do gabarito com o edital: toda frase obrigatória tem de existir no markdown. Se o número no gabarito divergir do edital, o teste quebra antes de qualquer modelo ser culpado.

## API

- `GET /v1/health` — Postgres, modelo de embedding e se a chave de geração existe. 503 se o banco não responde.
- `POST /v1/documents` — corpo `title`, `source_uri`, `text`. Reingerir o mesmo `source_uri` substitui o documento.
- `POST /v1/query` — `question` e `mode` (`vector`, `keyword`, `hybrid`, `hybrid_rerank`). Opcionais: `candidate_k`, `rerank_k`, `answer_k`, com `candidate_k >= rerank_k >= answer_k`.

Padrão: 20 candidatos por perna, 12 vão ao rerank, 4 vão ao prompt. Recuperação vazia não chama o modelo: a resposta é a abstenção fixa.

## Variáveis

| Variável | Papel |
| --- | --- |
| `DATABASE_URL` | Postgres. O padrão é o usuário local do `docker-compose`, só nesta máquina. |
| `EMBED_MODEL` / `EMBED_DIM` | `EMBED_DIM` tem de ser 384, a dimensão fixada em `sql/001_schema.sql`. |
| `RERANK_PROVIDER` | `bge` ou `cohere`. |
| `RERANK_MODEL` | Nome do cross-encoder no fastembed. |
| `COHERE_API_KEY` | Obrigatória só com `RERANK_PROVIDER=cohere`. |
| `LLM_BASE_URL` / `LLM_MODEL` | Ollama do Bonsai 2.5. No compose a API aponta para `http://bonsai:11434`. |
| `XAI_API_KEY` | Só o juiz do Ragas. Não vai para o cliente. |
| `XAI_MODEL` | Padrão `grok-4.7`, só no Ragas. |
| `CHUNK_MAX_CHARS` / `CHUNK_BREAK_PERCENTILE` | Tamanho do trecho e sensibilidade do corte semântico. |

A credencial `rag`/`rag` do compose é de desenvolvimento local. Em qualquer ambiente compartilhado, troque a senha e o `DATABASE_URL`.
