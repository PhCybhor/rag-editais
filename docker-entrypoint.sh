#!/bin/sh
# pg_isready fica verde um instante antes da primeira conexão funcionar.
set -e
i=0
until python -m app init-db; do
  i=$((i + 1))
  if [ "$i" -ge 30 ]; then
    echo "schema não aplicou" >&2
    exit 1
  fi
  sleep 2
done
python -m app ingest data/edital_pregao_042_2026.md
exec python -m app serve --host 0.0.0.0 --port 8000
