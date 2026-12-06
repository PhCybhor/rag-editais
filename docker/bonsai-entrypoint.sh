#!/bin/sh
# num_ctx 2048 cobre o prompt do RAG. O contexto de treino (262k) estoura a RAM.
set -e
ollama serve &
pid=$!
trap 'kill "$pid"' TERM INT
i=0
until ollama list >/dev/null 2>&1; do
  i=$((i + 1))
  if [ "$i" -ge 60 ]; then
    echo "ollama nao respondeu" >&2
    exit 1
  fi
  sleep 1
done
src="hf.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF:Ternary-Bonsai-2.5-27B-Q2_0.gguf"
if ! ollama show bonsai-2.5 >/dev/null 2>&1; then
  ollama pull "$src"
  cat > /tmp/Modelfile <<EOF
FROM $src
PARAMETER num_ctx 2048
PARAMETER temperature 0.7
PARAMETER top_k 20
PARAMETER top_p 0.8
PARAMETER min_p 0
EOF
  ollama create bonsai-2.5 -f /tmp/Modelfile
fi
wait "$pid"
